"""Training of one model. The two runs differ only in the waypoint generator."""
import copy
import csv
import math
import time
import urllib.request
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from loader import build_loaders
from models import MetricFlowNav


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(config):
    on = config["train"]["amp"] and torch.cuda.is_available()
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=on)


def folder(config, generator):
    here = Path(__file__).resolve().parent
    return here / Path(config["train"]["output"]).expanduser() / config["train"]["run"] / generator


def depth_weights(config):
    """Depth Anything V2 small (99 MB), downloaded once."""
    target = Path(__file__).resolve().parent / Path(config["root"]).expanduser() / "weights" / "depth_anything_v2_vits.pth"
    if not target.exists():
        print(f"{config['model']['depth_weights_url']}\n  -> {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")
        urllib.request.urlretrieve(config["model"]["depth_weights_url"], part)
        part.rename(target)
    return target


def spread(dataset, count):
    """At most `count` items, evenly spread over the dataset."""
    if len(dataset) <= count:
        return dataset
    return Subset(dataset, torch.linspace(0, len(dataset) - 1, count).long().tolist())


def to_device(batch, dev):
    return [value.to(dev, non_blocking=True) for value in batch]


@torch.no_grad()
def validate(model, loaders, config, dev):
    """Mean waypoint error in metres of one sampled path, per dataset."""
    model.eval()
    generator, errors = torch.Generator(dev).manual_seed(0), {}
    for name, loader in loaders.items():
        scale = config["datasets"][name]["metric_waypoint_spacing"] * config["labels"]["waypoint_spacing"]
        total, count = 0.0, 0
        for batch in loader:
            images, goal, path, _ = to_device(batch, dev)
            noise = torch.randn(len(path), 1, *path.shape[1:], device=dev, generator=generator)
            with autocast(config):
                out = model.sample(images, goal, noise=noise)[:, 0]
            total += float((out - path).norm(dim=-1).mean(dim=1).sum()) * scale
            count += len(path)
        errors[name] = total / count
    return errors


def comparable(config):
    """The settings that must not change within a run, nor between the two models."""
    return {"model": config["model"], "labels": config["labels"], "loader": {
        k: v for k, v in config["loader"].items() if k not in ("num_workers",)},
        "train": {k: v for k, v in config["train"].items() if k not in ("output", "run")},
        "datasets": {name: config["datasets"][name] for name in config["loader"]["datasets"]}}


def save(value, path):
    part = path.with_suffix(".part")                       # a job killed while saving must not destroy the old file
    torch.save(value, part)
    part.rename(path)


def train(config, generator):
    cfg, dev, out = config["train"], device(), folder(config, generator)
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    torch.set_float32_matmul_precision("high")

    torch.manual_seed(cfg["seed"])
    model = MetricFlowNav(generator, config)
    model.load_depth_weights(depth_weights(config))
    model.to(dev)
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=cfg["lr"])
    average = copy.deepcopy(model).eval().requires_grad_(False)            # moving average of the weights: the result
    averaged = [a for a, p in zip(average.parameters(), model.parameters()) if p.requires_grad]

    order = torch.Generator()                                              # both models see the same batches
    train_loader, test_loaders = build_loaders(config, generator=order)
    test_loaders = {name: DataLoader(spread(loader.dataset, cfg["validation_samples"]), loader.batch_size,
                                     num_workers=min(2, config["loader"]["num_workers"]))
                    for name, loader in test_loaders.items()}
    per_epoch = len(train_loader)
    if not per_epoch:
        raise SystemExit("fewer training frames than batch_size")
    warmup, total = cfg["warmup_epochs"] * per_epoch, cfg["epochs"] * per_epoch
    print(f"{generator}: {sum(p.numel() for p in trained) / 1e6:.1f} M trained weights, {len(train_loader.dataset)} "
          f"frames, {per_epoch} batches per epoch, on {dev} -> {out}", flush=True)

    start, step = 0, 0
    if latest.exists():
        state = torch.load(latest, map_location=dev, weights_only=True)
        if state["config"] != comparable(config):
            raise SystemExit(f"{latest} was trained with other settings. Set another `run` name in the config, "
                             "or go back to those settings to continue it.")
        model.load_state_dict(state["model"])
        average.load_state_dict(state["average"])
        optimizer.load_state_dict(state["optimizer"])
        start, step = state["epoch"], state["step"]
        print(f"continuing after epoch {start} of {cfg['epochs']}")

    for epoch in range(start, cfg["epochs"]):
        order.manual_seed(cfg["seed"] + epoch)
        torch.manual_seed(cfg["seed"] + epoch)
        model.train()
        began, sums = time.time(), torch.zeros(2, device=dev)
        for batch in tqdm(train_loader, desc=f"{generator} epoch {epoch + 1}/{cfg['epochs']}", mininterval=5):
            factor = (step + 1) / warmup if step < warmup else 0.5 * (
                1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
            for group in optimizer.param_groups:
                group["lr"] = cfg["lr"] * factor
            images, goal, path, log_steps = to_device(batch, dev)
            masked = torch.rand(len(goal), device=dev) < cfg["goal_mask_prob"]
            with autocast(config):
                flow, distance = model.losses(images, goal, path, log_steps, masked)
                loss = (1 - cfg["distance_weight"]) * flow + cfg["distance_weight"] * distance
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            decay = 1 - step ** -cfg["ema_power"]
            with torch.no_grad():
                torch._foreach_lerp_(averaged, trained, 1 - decay)
            sums += torch.stack([flow.detach(), distance.detach()])
        flow, distance = (sums / per_epoch).tolist()
        if not math.isfinite(flow):
            raise SystemExit(f"the loss is {flow} in epoch {epoch + 1}; {latest} still holds the epoch before")
        errors = validate(average, test_loaders, config, dev)
        minutes = (time.time() - began) / 60
        print(f"epoch {epoch + 1}: flow loss {flow:.4f}, distance loss {distance:.3f}, waypoint error on test drives: "
              + ", ".join(f"{name} {value:.3f} m" for name, value in errors.items()) + f", {minutes:.1f} min", flush=True)

        save({"config": comparable(config), "model": model.state_dict(), "average": average.state_dict(),
              "optimizer": optimizer.state_dict(), "epoch": epoch + 1, "step": step}, latest)
        # All the robot needs: weights, and the settings to build the model
        save({"generator": generator, "config": comparable(config), "epoch": epoch + 1,
              "model": average.state_dict()}, out / "model.pt")
        row = {"epoch": epoch + 1, "flow_loss": flow, "distance_loss": distance,
               **{f"waypoint_error_m_{name}": value for name, value in errors.items()}, "minutes": minutes}
        with open(out / "log.csv", "a" if epoch else "w", newline="") as f:
            writer = csv.DictWriter(f, row)
            if not epoch:
                writer.writeheader()
            writer.writerow(row)
    print(f"finished: {out / 'model.pt'}")


def load_model(path, dev=None):
    """(model ready to `sample`, its checkpoint) from a model.pt."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = MetricFlowNav(state["generator"], state["config"])
    model.load_state_dict(state["model"])
    return model.to(dev or device()).eval(), state
