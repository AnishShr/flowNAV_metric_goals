"""Offline (off-policy) comparison: every method answers for the same recorded test frames.

    error       mean distance between the predicted and the driven waypoints, averaged over the drawn paths
    best        the same for the best of the drawn paths: high `error` but low `best` = several different options
    end         distance at the last waypoint
    direction   angle between the predicted and the driven last waypoint
    follows     the goal is moved to 45 deg left, then 45 deg right: how far the predicted direction turns.
                90 = goes where it is told, 0 = ignores the goal
"""
import csv
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from figures import GOAL, INK, MODELS, PATH, _axes, _square
from loader import MetricGoalDataset, recording
from models import GENERATORS
from train import autocast, comparable, device, folder, load_model, spread, to_device

METRICS = ("error_m", "best_m", "end_m", "direction_deg", "follows_deg")


def straight_line(goal, horizon):
    """One step of the robot's usual length per waypoint towards the goal, then stay there."""
    distance = goal.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    steps = torch.arange(1, horizon + 1, device=goal.device)
    return (goal / distance)[:, None] * torch.minimum(steps[None], distance)[..., None]


def bearing(points):
    return torch.atan2(points[..., 1], points[..., 0])


def angle(a, b):
    return torch.rad2deg(torch.atan2(torch.sin(a - b), torch.cos(a - b)))


def measure(predict, images, goal, path, scale):
    """`predict(images, goal)` -> (B, paths, horizon, 2). One value per frame for every metric."""
    out = predict(images, goal)
    gap = (out - path[:, None]).norm(dim=-1) * scale
    moved = path[:, -1].norm(dim=-1) > 1                   # the direction of a robot that stands still means nothing
    direction = angle(bearing(out[:, :, -1]), bearing(path[:, None, -1])).abs().mean(dim=1)
    distance = goal.norm(dim=-1)
    ends = []
    for side in (1, -1):
        turned = torch.stack([distance, side * distance], dim=-1) / 2 ** 0.5
        ends.append(bearing(predict(images, turned)[:, :, -1]))
    return out, torch.stack([gap.mean(dim=(1, 2)), gap.mean(dim=2).min(dim=1).values, gap[:, :, -1].mean(dim=1),
                             torch.where(moved, direction, torch.nan), angle(*ends).mean(dim=1)], dim=1)


def interval(difference, groups, count, seed):
    """95 % interval of the mean difference. Whole recordings are redrawn: their frames are not independent."""
    _, owner = np.unique(groups, return_inverse=True)
    sums, sizes = np.bincount(owner, difference), np.bincount(owner)
    draw = np.random.default_rng(seed).integers(len(sums), size=(count, len(sums)))
    return np.percentile(sums[draw].sum(axis=1) / sizes[draw].sum(axis=1), [2.5, 97.5]), len(sums)


def latency(model, frames, size, paths, config, dev):
    images, goal = torch.rand(1, 3 * frames, size[1], size[0], device=dev), torch.tensor([[10.0, 0.0]], device=dev)
    times = []
    for _ in range(30):
        start = time.perf_counter()
        with autocast(config):
            model.sample(images, goal, paths=paths).cpu()
        times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times[10:]))


def draw(path, image, goal, driven, outputs, scale, title):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    left.imshow(image)
    left.axis("off")
    left.set_title(title, fontsize=9, color=INK)

    def up(points):
        points = np.atleast_2d(points) * scale
        return np.stack([-points[..., 1], points[..., 0]], axis=-1)

    seen = [np.zeros((1, 2)), up(driven)]
    for name, paths in outputs.items():
        for n, one in enumerate(paths):
            line = np.vstack([[[0, 0]], up(one)])
            right.plot(*line.T, color=MODELS[name], lw=1.6, alpha=0.7, label=name if n == 0 else None)
            seen.append(line)
    right.plot(*np.vstack([[[0, 0]], up(driven)]).T, "o-", color=INK, lw=2, ms=4, label="driven")
    direction = up(goal)[0]
    seen = np.vstack(seen)
    reach = 1.15 * np.linalg.norm(seen, axis=1).max()
    distance = np.linalg.norm(direction)
    if distance > reach:                                   # a far goal would shrink the paths to nothing
        direction = direction / distance * reach
        right.plot(*np.vstack([[0, 0], direction]).T, "--", color=GOAL, lw=1.5, label=f"to the goal, {distance:.1f} m")
    else:
        right.plot(*direction, "*", color=GOAL, ms=15, mec="white", label=f"goal, {distance:.1f} m")
    right.plot(0, 0, "^", color=PATH, ms=9, label="robot, facing up")
    _axes(right, "Left  ←  y (m)  →  right", "Forward x (m)")
    _square(right, np.vstack([seen, direction]), 1.15)
    right.xaxis.set_major_formatter(lambda value, _: f"{-value + 0.0:g}")
    right.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def evaluate(config, which):
    cfg, dev = config["evaluate"], device()
    names = config["loader"]["datasets"] if which == "all" else [which]
    models, settings = {}, {}
    for generator in GENERATORS:
        path = folder(config, generator) / "model.pt"
        if not path.exists():
            print(f"no {path}: {generator} is left out")
            continue
        models[generator], state = load_model(path, dev)
        settings[generator] = {**state["config"], "epochs trained": state["epoch"]}
        for part in ("model", "labels", "loader"):         # the test frames must be the ones it did not train on
            if state["config"][part] != comparable(config)[part]:
                raise SystemExit(f"{path} was trained with another `{part}` section than the config has now")
    if not models:
        raise SystemExit("train a model first")
    if len(models) == 2 and settings["unet"] != settings["decoder"]:
        different = [k for k in settings["unet"] if settings["unet"][k] != settings["decoder"][k]]
        print(f"WARNING: the two models differ in more than the generator: {', '.join(different)}")

    out = folder(config, "comparison", "results")
    out.mkdir(parents=True, exist_ok=True)
    horizon, spacing = config["labels"]["len_traj_pred"], config["labels"]["waypoint_spacing"]
    table = []
    for name in names:
        dataset = MetricGoalDataset(config, name, "test")
        subset = spread(dataset, cfg["samples"])
        indices = getattr(subset, "indices", range(len(dataset)))
        groups = np.array([recording(dataset.ds, dataset.names[dataset.owner[i]]) for i in indices])
        loader = DataLoader(subset, config["loader"]["batch_size"] // 2, num_workers=config["loader"]["num_workers"])
        values, turning = {m: [] for m in ("straight line", *models)}, []
        chosen, position = set(np.linspace(0, len(subset) - 1, min(cfg["figures"], len(subset))).astype(int)), 0
        torch.manual_seed(cfg["seed"])
        for batch in tqdm(loader, desc=f"evaluate {name}", unit="batch", mininterval=1):
            images, goal, path, _ = to_device(batch, dev)
            noise = torch.randn(len(goal), cfg["paths"], horizon, 2, device=dev)       # the same for both models
            predict = {"straight line": lambda images, goal: straight_line(goal, horizon)[:, None]}
            for key, model in models.items():
                predict[key] = lambda images, goal, model=model: model.sample(images, goal, paths=cfg["paths"], noise=noise)
            results = {}
            for key, function in predict.items():
                with autocast(config):
                    results[key], rows = measure(function, images, goal, path, dataset.scale)
                values[key].append(rows.cpu().numpy())
            off = angle(bearing(path[:, -1]), bearing(goal)).abs()
            turning.append(((off > cfg["turning_deg"]) & (path[:, -1].norm(dim=-1) > 1)).cpu().numpy())
            for i in sorted(chosen & set(range(position, position + len(goal)))):
                row, k = indices[i], i - position
                title = f"{name}: {dataset.names[dataset.owner[row]]}, frame {dataset.rows['t'][dataset.first[row]]}"
                draw(out / f"{name}_{i:05d}.png", images[k, -3:].permute(1, 2, 0).cpu().numpy(), goal[k].cpu().numpy(),
                     path[k].cpu().numpy(), {m: results[m][k].cpu().numpy() for m in models}, dataset.scale, title)
            position += len(goal)
        values, turning = {k: np.concatenate(v) for k, v in values.items()}, np.concatenate(turning)
        for part, keep in (("all", np.ones(len(turning), bool)), ("turning", turning)):
            if not keep.any():
                continue
            recordings = len(set(groups[keep]))
            print(f"\n{name}, {part}: {keep.sum()} frames from {recordings} recordings")
            print(f"  {'':15}{'error':>9}{'best':>9}{'end':>9}{'direction':>12}{'follows':>10}")
            for key, rows in values.items():
                known = rows[keep][:, 3]
                mean = rows[keep].mean(axis=0)
                mean[3] = known[~np.isnan(known)].mean() if (~np.isnan(known)).any() else np.nan
                print(f"  {key:15}{mean[0]:7.3f} m{mean[1]:7.3f} m{mean[2]:7.3f} m{mean[3]:8.1f} deg{mean[4]:6.0f} deg")
                table.append({"dataset": name, "frames": part, "method": key, "count": int(keep.sum()),
                              "recordings": recordings, **dict(zip(METRICS, map(float, mean)))})
            if len(models) == 2:
                difference = (values["decoder"] - values["unet"])[keep, 0]
                (low, high), count = interval(difference, groups[keep], cfg["bootstrap"], cfg["seed"])
                verdict = "decoder better" if high < 0 else "unet better" if low > 0 else "no clear difference"
                if count < 10:
                    verdict = "too few recordings to tell"
                print(f"  decoder - unet, error: {difference.mean():+.3f} m, 95 % interval {low:+.3f} to {high:+.3f}: {verdict}")
    print()
    for key, model in models.items():
        ms = latency(model, config["labels"]["context_size"] + 1, config["loader"]["image_size"], cfg["paths"], config, dev)
        print(f"{key}: {ms:.0f} ms for {cfg['paths']} paths on {dev}")
    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, table[0])
        writer.writeheader()
        writer.writerows(table)
    print(f"results.csv and figures in {out}")
