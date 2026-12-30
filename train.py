"""Training of one model. The two runs differ only in the waypoint generator."""
import copy
import csv
import math
import platform
import sys
import time
import urllib.request
from pathlib import Path
from uuid import uuid4

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from loader import build_loaders
from models import GENERATORS, MetricFlowNav


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(config):
    on = config["train"]["amp"] and torch.cuda.is_available()
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=on)


def folder(config, name, kind="output"):
    """kind: `output` for the weights, `results` for summaries, curves and the comparison."""
    here = Path(__file__).resolve().parent
    return here / Path(config["train"][kind]).expanduser() / config["train"]["run"] / name


def depth_weights(config):
    """Depth Anything V2 small (99 MB), downloaded once."""
    target = Path(__file__).resolve().parent / Path(config["root"]).expanduser() / "weights" / "depth_anything_v2_vits.pth"
    if not target.exists():
        print(f"{config['model']['depth_weights_url']}\n  -> {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(f".{uuid4().hex}.part")  # two jobs may start at once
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


def losses(model, batch, config):
    """(total, flow loss, distance loss); the goal is hidden in a random part of the batch."""
    images, goal, path, log_steps = batch
    masked = torch.rand(len(goal), device=goal.device) < config["train"]["goal_mask_prob"]
    weight = config["train"]["distance_weight"]
    with autocast(config):
        flow, distance = model.losses(images, goal, path, log_steps, masked)
        return (1 - weight) * flow + weight * distance, flow.detach(), distance.detach()


@torch.no_grad()
def validate(model, loaders, config, dev):
    """Per dataset: the flow loss, and the mean waypoint error in metres of one sampled path."""
    model.eval()
    torch.manual_seed(0)                                   # the same noise and hidden goals after every epoch
    generator, flows, errors = torch.Generator(dev).manual_seed(0), {}, {}
    for name, loader in loaders.items():
        scale = config["datasets"][name]["metric_waypoint_spacing"] * config["labels"]["waypoint_spacing"]
        flow, total, count = 0.0, 0.0, 0
        for batch in loader:
            batch = images, goal, path, _ = to_device(batch, dev)
            flow += float(losses(model, batch, config)[1]) * len(path)
            noise = torch.randn(len(path), 1, *path.shape[1:], device=dev, generator=generator)
            with autocast(config):
                out = model.sample(images, goal, noise=noise)[:, 0]
            total += float((out - path).norm(dim=-1).mean(dim=1).sum()) * scale
            count += len(path)
        flows[name], errors[name] = flow / count, total / count
    return flows, errors


def comparable(config):
    """The settings that must not change within a run, nor between the two models."""
    return {"model": config["model"], "labels": config["labels"], "loader": {
        k: v for k, v in config["loader"].items() if k not in ("num_workers",)},
        "train": {k: v for k, v in config["train"].items() if k not in ("output", "results", "run")},
        "datasets": {name: config["datasets"][name] for name in config["loader"]["datasets"]}}


def save(value, path):
    part = path.with_suffix(".part")                       # a job killed while saving must not destroy the old file
    torch.save(value, part)
    part.rename(path)


def write_results(config, generator, history, facts):
    """summary.csv, summary.md and the curves, all from the history kept in the checkpoint."""
    from figures import curves                             # here: a robot that only loads a model needs no matplotlib
    out = folder(config, generator, "results")
    out.mkdir(parents=True, exist_ok=True)
    cfg, keys = config["train"], list(history[0])
    part = out / "summary.csv.part"
    with open(part, "w", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(history)
    part.rename(out / "summary.csv")

    errors = [key for key in keys if key.startswith("error_m_")]
    lowest = {key: min(row[key] for row in history) for key in errors}
    minutes = sum(row["minutes"] for row in history)
    left = (cfg["epochs"] - len(history)) * minutes / len(history) / 60
    titles = {"epoch": "Epoch", "flow_loss_train": "Flow loss, training", "flow_loss_test": "Flow loss, test",
              "distance_loss_train": "Distance loss, training", "learning_rate": "Learning rate", "minutes": "Minutes",
              **{key: f"Error {key.removeprefix('error_m_')} (m)" for key in errors}}
    formats = {"epoch": "d", "flow_loss_train": ".4f", "flow_loss_test": ".4f", "distance_loss_train": ".3f",
               "learning_rate": ".1e", "minutes": ".1f"}

    def cell(row, key):
        text = format(row[key], formats.get(key, ".3f"))
        return f"**{text}**" if key in errors and row[key] == lowest[key] else text

    lines = [f"# {cfg['run']}: {generator}", "",
             f"Epoch {len(history)} of {cfg['epochs']}, {minutes / 60:.1f} h trained"
             + (f", about {left:.1f} h left" if left else ", finished") + ".", "",
             *(f"- {name}: {value}" for name, value in facts.items()), "",
             "| " + " | ".join(titles[key] for key in keys) + " |", "|" + "---:|" * len(keys),
             *("| " + " | ".join(cell(row, key) for key in keys) + " |" for row in history), "",
             "Error: mean distance between one sampled path and the driven waypoints on test drives. Bold: the lowest "
             "so far, only for information; `model.pt` is always the last epoch.", "",
             "![training curve](training_curve.png)"]
    part = out / "summary.md.part"
    part.write_text("\n".join(lines) + "\n")
    part.rename(out / "summary.md")

    curves(out / "training_curve.png", {generator: history})
    both = {}
    for name in GENERATORS:                                # the other model may be training in another job
        path = folder(config, name, "results") / "summary.csv"
        if path.exists():
            with open(path, newline="") as f:
                both[name] = [{key: int(value) if key == "epoch" else float(value) for key, value in row.items()}
                              for row in csv.DictReader(f)]
    if len(both) > 1:
        curves(out.parent / "training_curves.png", both)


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

    # The training loss is over all datasets together, so the test loss gets the same mix
    share = {part.ds.name: len(part) / len(train_loader.dataset) for part in train_loader.dataset.datasets}
    facts = {"frames": ", ".join(f"{part.ds.name} {len(part)}" for part in train_loader.dataset.datasets),
             "trained weights": f"{sum(p.numel() for p in trained) / 1e6:.1f} M",
             "batch size": config["loader"]["batch_size"], "highest learning rate": cfg["lr"], "seed": cfg["seed"],
             "GPU": torch.cuda.get_device_name() if dev.type == "cuda" else "none"}
    start, step, history = 0, 0, []
    if latest.exists():
        state = torch.load(latest, map_location=dev, weights_only=True)
        if state["config"] != comparable(config):
            raise SystemExit(f"{latest} was trained with other settings. Set another `run` name in the config, "
                             "or go back to those settings to continue it.")
        model.load_state_dict(state["model"])
        average.load_state_dict(state["average"])
        optimizer.load_state_dict(state["optimizer"])
        start, step, history = state["epoch"], state["step"], state["history"]
        write_results(config, generator, history, facts)   # in case it was stopped between saving and writing
        print(f"continuing after epoch {start} of {cfg['epochs']}")

    # One bar for the whole training. smoothing=0: the time left counts the tests after each epoch too
    bar = tqdm(total=total, initial=step, unit="batch", smoothing=0, mininterval=1 if sys.stderr.isatty() else 10)
    for epoch in range(start, cfg["epochs"]):
        order.manual_seed(cfg["seed"] + epoch)
        torch.manual_seed(cfg["seed"] + epoch)
        model.train()
        began, sums = time.time(), torch.zeros(2, device=dev)
        bar.set_description(f"{generator} epoch {epoch + 1}/{cfg['epochs']}")
        for batch in train_loader:
            factor = (step + 1) / warmup if step < warmup else 0.5 * (
                1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
            for group in optimizer.param_groups:
                group["lr"] = cfg["lr"] * factor
            loss, flow, distance = losses(model, to_device(batch, dev), config)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            decay = 1 - step ** -cfg["ema_power"]
            with torch.no_grad():
                torch._foreach_lerp_(averaged, trained, 1 - decay)
            sums += torch.stack([flow, distance])
            bar.update()
        flow, distance = (sums / per_epoch).tolist()
        if not math.isfinite(flow):
            raise SystemExit(f"the loss is {flow} in epoch {epoch + 1}; {latest} still holds the epoch before")
        flows, errors = validate(average, test_loaders, config, dev)
        test_flow = sum(share[name] * value for name, value in flows.items())
        minutes = (time.time() - began) / 60
        bar.clear()
        print(f"epoch {epoch + 1}: flow loss {flow:.4f} (test {test_flow:.4f}), distance loss {distance:.3f}, "
              "waypoint error on test drives: " + ", ".join(f"{name} {value:.3f} m" for name, value in errors.items()) + f", {minutes:.1f} min", flush=True)

        history.append({"epoch": epoch + 1, "flow_loss_train": flow, "flow_loss_test": test_flow,
                        "distance_loss_train": distance, **{f"error_m_{name}": value for name, value in errors.items()},
                        "learning_rate": cfg["lr"] * factor, "minutes": minutes})
        save({"config": comparable(config), "model": model.state_dict(), "average": average.state_dict(),
              "optimizer": optimizer.state_dict(), "epoch": epoch + 1, "step": step, "history": history}, latest)
        # All the robot needs: weights, and the settings to build the model
        save({"generator": generator, "config": comparable(config), "epoch": epoch + 1,
              "model": average.state_dict()}, out / "model.pt")
        write_results(config, generator, history, facts)
    bar.close()
    print(f"finished: {out / 'model.pt'}, summary and curves in {folder(config, generator, 'results')}")


def check(config, which, steps=20):
    """Can this machine train? Needs no data: random images at the real batch size."""
    print(f"glibc {platform.libc_ver()[1]}, torch {torch.__version__} for CUDA {torch.version.cuda}")
    urls = {"depth weights": config["model"]["depth_weights_url"],
            **{name: config["datasets"][name]["url"] for name in config["loader"]["datasets"]
               if "url" in config["datasets"][name]},
            **{name: config["datasets"][name]["listing"].format(repo=repo) for name in config["loader"]["datasets"]
               if "repos" in config["datasets"][name] for repo in config["datasets"][name]["repos"][:1]}}
    for name, url in urls.items():
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                response.read(1)
            print(f"download {name}: OK")
        except OSError as error:
            print(f"download {name}: FAILED, {error}")
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU")
    dev, size = device(), config["loader"]["batch_size"]
    card = torch.cuda.get_device_properties(dev)
    print(f"{card.name}, {card.total_memory / 1e9:.0f} GB")
    torch.set_float32_matmul_precision("high")
    frames, (width, height) = config["labels"]["context_size"] + 1, config["loader"]["image_size"]
    for generator in GENERATORS if which == "all" else [which]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = MetricFlowNav(generator, config).to(dev).train()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config["train"]["lr"])
        path = torch.rand(size, config["labels"]["len_traj_pred"], 2, device=dev).cumsum(dim=1)
        batch = torch.rand(size, 3 * frames, height, width, device=dev), path[:, -1], path, torch.ones(size, device=dev)
        for step in range(steps + 5):
            if step == 5:                                  # the first steps are slower
                torch.cuda.synchronize()
                began = time.time()
            loss, *_ = losses(model, batch, config)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        rate, peak = steps * size / (time.time() - began), torch.cuda.max_memory_allocated() / 1e9
        if not torch.isfinite(loss):
            raise SystemExit(f"{generator}: the loss is {float(loss)}")
        print(f"{generator}: batch {size} trains, {peak:.1f} GB GPU memory at most, {rate:.0f} samples/s without loading")
        del model, optimizer, batch, path, loss


def load_model(path, dev=None):
    """(model ready to `sample`, its checkpoint) from a model.pt."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = MetricFlowNav(state["generator"], state["config"])
    model.load_state_dict(state["model"])
    return model.to(dev or device()).eval(), state
