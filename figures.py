"""The before/after viewer, the audit figure and the training curves."""
from datetime import datetime
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from PIL import Image
from tqdm import tqdm

import labels as L

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
PATH, WAYPOINTS, GOAL = "#8a8984", "#2a78d6", "#eb6834"     # grey, blue, orange
MODELS = {"unet": "#257de0", "decoder": "#00b894"}


def _axes(ax, xlabel, ylabel):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def _limits(points, margin):
    """x and y limits of equal length, with every point inside."""
    low, high = points.min(axis=0), points.max(axis=0)
    centre, half = (low + high) / 2, max((high - low).max() / 2, 0.5) * margin
    return (centre[0] - half, centre[0] + half), (centre[1] - half, centre[1] + half)


def _square(ax, points, margin):
    """Equal scale, with every point inside."""
    xlim, ylim = _limits(points, margin)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")


def draw(fig, ds, config, traj, i):
    """One sample. Top row: what FlowNav is given now. Bottom row: the metric goal that replaces the image."""
    lab, (position, yaw) = ds.load_labels(traj), ds.poses(traj)
    t, goal_t, k = int(lab["t"][i]), int(lab["goal_t"][i]), int(lab["k"][i])
    goal, waypoints = lab["goal"][i], lab["waypoints"][i]
    distance, bearing = np.hypot(*goal), np.degrees(np.arctan2(goal[1], goal[0]))

    fig.clear()
    before, after = fig.subfigures(2, 1)
    before.suptitle("Before: goal image, poses in the world frame", x=0.02, ha="left", color=INK, weight="bold")
    low, high = lab["goal_range_m"]
    after.suptitle(f"After: metric goal in the robot frame (goals drawn from {low:g} to {high:g} m)", x=0.02, ha="left", color=INK, weight="bold")

    now, there = ds.images(traj, [t, goal_t])
    when, light = ds.recorded_at(traj), brightness(now)
    now, there = Image.open(now), Image.open(there)
    before.text(0.98, 0.97, (f"{when:%d %b %Y, %H:%M}   " if when else "") + f"image brightness {light:.0f} / 255",
             ha="right", va="top", fontsize=10, color=MUTED)

    now_ax, goal_ax, world = before.subplots(1, 3)
    for ax, picture, title in ((now_ax, now, f"Current image (frame {t})"),
                               (goal_ax, there, f"Goal image (frame {goal_t})")):
        ax.imshow(picture)
        ax.set_title(title, fontsize=10, color=INK)
        ax.axis("off")

    heading = np.array([np.cos(yaw[t]), np.sin(yaw[t])])
    world.plot(*position.T, color=PATH, lw=1.5, label="Recorded path")
    arrow = 0.15 * max(np.ptp(position, axis=0).max(), 1)
    world.annotate("", position[t] + arrow * heading, position[t], arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5))
    world.plot(*position[t], "o", color=INK, ms=8, label="Robot and its heading")
    world.plot(*position[goal_t], "*", color=GOAL, ms=15, mec="white", label="Goal")
    _axes(world, "World x (m)", "World y (m)")
    _square(world, np.vstack([position, position[t] + arrow * heading]), 1.1)
    world.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)

    image, text, local = after.subplots(1, 3)
    image.imshow(now)
    image.set_title(f"Current image (frame {t})", fontsize=10, color=INK)
    image.axis("off")

    scale = ds.cfg["metric_waypoint_spacing"] * config["labels"]["waypoint_spacing"]
    side = "left" if bearing >= 0 else "right"
    text.axis("off")
    text.text(0, 0.95, "\n".join([
        f"Goal x (forward)   {goal[0]:+7.2f} m",
        f"Goal y (left)      {goal[1]:+7.2f} m",
        f"Distance           {distance:7.2f} m",
        f"Bearing            {abs(bearing):7.1f}° {side}",
        f"Heading at goal    {np.degrees(lab['goal_yaw'][i]):+7.1f}°",
        f"Steps to goal      {k:7d}",
        "",
        f"Model input (÷ {scale:g} m)",
        f"  goal_pos = ({goal[0] / scale:+.2f}, {goal[1] / scale:+.2f})",
    ]), family="monospace", fontsize=10, va="top", color=INK, transform=text.transAxes)

    # Robot frame drawn as seen from above behind the robot: forward is up, left is left.
    def up(points):
        points = np.atleast_2d(points)
        return np.stack([-points[:, 1], points[:, 0]], axis=1)

    path = up(L.to_local(position[t:goal_t + 1], position[t], yaw[t]))
    dots, star = up(waypoints), up(goal)
    local.plot(*path.T, color=PATH, lw=1.5, label="Path to the goal")
    local.plot([0, star[0, 0]], [0, star[0, 1]], color=GOAL, lw=1.5, ls="--")
    local.plot(*star.T, "*", color=GOAL, ms=17, mec="white", zorder=3, label="Metric goal")
    local.plot(*dots.T, "o", color=WAYPOINTS, ms=6, mec="white", mew=0.8, zorder=4 if k > len(dots) else 2.5, label=f"{len(dots)} target waypoints")
    local.plot(0, 0, "^", color=INK, ms=10, label="Robot, facing up")
    _axes(local, "Left  ←  y (m)  →  right", "Forward x (m)")
    _square(local, np.vstack([path, dots, [[0, 0]]]), 1.2)
    local.xaxis.set_major_formatter(lambda value, _: f"{-value + 0.0:g}")       # show the real y, positive left
    local.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)

    for part in (before, after):
        part.subplots_adjust(left=0.03, right=0.84, bottom=0.16, top=0.84, wspace=0.25)


def brightness(file):
    """Mean grey level, 0-255."""
    image = Image.open(file)
    image.draft("L", (80, 60))                             # decode small: much faster
    return float(np.asarray(image.convert("L")).mean())


def varied_samples(ds, config):
    """Samples spread over day, hour, brightness, goal distance and goal bearing.

    Each pick is the candidate farthest from everything picked so far, so rare conditions are favoured.
    """
    cfg, names = config["view"]["varied"], ds.labeled()
    rng = np.random.default_rng(cfg["seed"])
    pool = rng.permutation(names)[:cfg["pool_trajectories"]]
    jobs, rows = [], []
    for traj in tqdm(pool, desc="looking for varied samples", mininterval=1):
        lab, when = ds.load_labels(traj), ds.recorded_at(traj)
        day, hour = (when.toordinal(), when.hour + when.minute / 60) if when else (0, 0)
        for i in rng.choice(len(lab["t"]), min(3, len(lab["t"])), replace=False):
            goal = lab["goal"][i]
            jobs.append((str(traj), int(i)))
            rows.append([day, hour, brightness(*ds.images(traj, [lab["t"][i]])),
                         np.log(np.hypot(*goal)), np.clip(np.arctan2(goal[1], goal[0]), -np.pi / 2, np.pi / 2)])
    x = np.array(rows, float)
    x = (x - x.min(axis=0)) / np.maximum(np.ptp(x, axis=0), 1e-9)
    owner = np.array([traj for traj, _ in jobs])
    picks, nearest = [], np.linalg.norm(x - x.mean(axis=0), axis=1)
    for _ in range(min(cfg["count"], len(set(owner)))):    # at most one sample per trajectory
        picks.append(int(np.argmax(nearest)))
        nearest = np.linalg.norm(x - x[picks[-1]], axis=1) if len(picks) == 1 else np.minimum(
            nearest, np.linalg.norm(x - x[picks[-1]], axis=1))
        nearest[np.isin(owner, owner[picks])] = -1
    return sorted((jobs[p] for p in picks), key=lambda job: (ds.recorded_at(job[0]) or datetime.min, job))


def view(ds, config, args):
    names = ds.labeled()
    if args.trajectory and args.trajectory not in names:
        raise SystemExit(f"{args.trajectory} has no labels in {ds.labels}")
    varied = varied_samples(ds, config) if args.varied else None

    def samples(traj):
        count = len(ds.load_labels(traj)["t"])
        spread = np.linspace(0, count - 1, config["view"]["samples_per_trajectory"])
        return [(traj, int(i)) for i in np.unique(spread.round().astype(int))]

    fig = plt.figure(figsize=(14, 8.5))
    if args.save:
        ds.figures.mkdir(parents=True, exist_ok=True)
        for old in ds.figures.glob("*_sample*.png"):       # figures of earlier labels
            old.unlink()
        if varied:
            jobs = varied
        elif args.trajectory:
            jobs = samples(args.trajectory)
        else:                                              # one sample from each of save_count trajectories
            spread = np.linspace(0, len(names) - 1, config["view"]["save_count"])
            groups = [samples(names[p]) for p in np.unique(spread.round().astype(int))]
            jobs = [group[n % len(group)] for n, group in enumerate(groups)]
        for traj, i in jobs:
            draw(fig, ds, config, traj, i)
            fig.savefig(ds.figures / f"{traj}_sample{i:04d}.png", dpi=110)
        print(f"{len(jobs)} figures in {ds.figures}")
        return

    state = {"traj": names.index(args.trajectory) if args.trajectory else 0, "sample": 0}

    def show():
        jobs = varied or samples(names[state["traj"]])
        state["sample"] = int(np.clip(state["sample"], 0, len(jobs) - 1))
        traj, i = jobs[state["sample"]]
        draw(fig, ds, config, traj, i)
        where = "varied" if varied else f"{state['traj'] + 1}/{len(names)}"
        fig.canvas.manager.set_window_title(f"{ds.name} {where}: {traj}, sample {state['sample'] + 1}/{len(jobs)}")
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key in ("left", "right"):
            state["sample"] += 1 if event.key == "right" else -1
        elif event.key in ("up", "down") and not varied:
            state["traj"] = (state["traj"] + (1 if event.key == "down" else -1)) % len(names)
            state["sample"] = 0
        else:
            return
        show()

    for keys in ("keymap.back", "keymap.forward"):         # the arrows are matplotlib's zoom history
        plt.rcParams[keys] = []
    fig.canvas.mpl_connect("key_press_event", on_key)
    print("left/right: sample    " + ("" if varied else "up/down: trajectory    ") + "s: save    q: quit")
    show()
    plt.show()


def audit(ds, config, args):
    cfg, names = ds.label_cfg, ds.trajectories()
    steps, errors, jumps = [], [], {}
    for traj in names:
        position, yaw = ds.poses(traj)
        steps.append(L.step_lengths(position))
        errors.append(L.heading_error(position, yaw))
        found = L.find_jumps(position, cfg["jump_factor"])
        if len(found):
            jumps[traj] = found
    steps, errors = np.concatenate(steps), np.degrees(np.concatenate(errors))
    moving = steps[steps > 0.02]
    forward = errors[np.abs(errors) < 90]
    lab = [ds.load_labels(traj) for traj in ds.labeled()]
    goals, k = np.concatenate([x["goal"] for x in lab]), np.concatenate([x["k"] for x in lab])
    distance, bearing = np.hypot(*goals.T), np.degrees(np.arctan2(goals[:, 1], goals[:, 0]))

    print(f"{ds.name}: {len(names)} trajectories, {len(goals)} samples")
    print(f"  step while moving    median {np.median(moving):.3f} m, config spacing {ds.cfg['metric_waypoint_spacing']} m")
    print(f"  standing still       {100 * np.mean(steps <= 0.02):.1f} % of steps")
    print(f"  motion minus yaw     median {np.median(forward):+.1f} deg forward (should be ~0), "
          f"middle 80 % {np.percentile(forward, 10):+.1f} to {np.percentile(forward, 90):+.1f} deg")
    print(f"  reversing            {100 * np.mean(np.abs(errors) >= 90):.1f} % of moving steps")
    print(f"  pose jumps           {sum(map(len, jumps.values()))} in {len(jumps)} trajectories")
    for traj, found in list(jumps.items())[:10]:
        print(f"    {traj}: after frame {', '.join(map(str, found[:8]))}")
    print(f"  goal distance        median {np.median(distance):.1f} m, min {distance.min():.1f} m, max {distance.max():.1f} m")
    print(f"  goal bearing         {100 * np.mean(np.abs(bearing) < 30):.0f} % within 30 deg of straight ahead, "
          f"{100 * np.mean(np.abs(bearing) > 90):.0f} % behind the robot")
    print(f"  goal within horizon  {100 * np.mean(k < cfg['len_traj_pred']):.0f} % of samples (waypoints stop at the goal)")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    spacing = ds.cfg["metric_waypoint_spacing"]
    for ax, values, bins, title, xlabel, line in (
            (axes[0, 0], moving, np.linspace(0, max(np.percentile(moving, 99.5), 1.2 * spacing), 50),
             "Step length while moving", "Metres per frame", (spacing, "config spacing")),
            (axes[0, 1], errors, np.linspace(-180, 180, 73),
             "Direction of motion minus yaw", "Degrees (0 = driving forward)", None),
            (axes[1, 0], distance, np.geomspace(cfg["min_goal_m"], max(distance.max(), 1), 30),
             "Goal distance", "Metres (log scale)", None),
            (axes[1, 1], bearing, np.linspace(-180, 180, 73),
             "Goal bearing", "Degrees (0 = ahead, positive = left)", None)):
        ax.hist(values, bins, color=WAYPOINTS, ec="white", lw=0.8)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        _axes(ax, xlabel, "Count")
        if line:
            ax.axvline(line[0], color=INK, lw=1.2, ls="--")
            ax.annotate(line[1], (line[0], 0.95), xycoords=("data", "axes fraction"), xytext=(5, 0),
                        textcoords="offset points", fontsize=9, color=INK)
    axes[1, 0].set_xscale("log")
    axes[1, 0].xaxis.set_major_formatter(lambda value, _: f"{value:g}")
    axes[0, 1].set_xticks(range(-180, 181, 60))
    axes[1, 1].set_xticks(range(-180, 181, 60))
    fig.suptitle(f"{ds.name}: poses (top) and metric-goal labels (bottom)", x=0.02, ha="left", weight="bold", color=INK)
    fig.tight_layout()
    ds.figures.mkdir(parents=True, exist_ok=True)
    out = ds.figures / "audit.png"
    fig.savefig(out, dpi=110)
    print(f"  figure               {out}")
    if not args.save:
        plt.show()


def curves(path, histories):
    """Training curves. `histories`: {model: [one dict per epoch]}, all drawn into the same panels."""
    errors = list(dict.fromkeys(key for rows in histories.values() for key in rows[0] if key.startswith("error_m_")))
    columns = max(3, len(errors))
    fig = Figure(figsize=(4 * columns, 7), layout="constrained")
    top, bottom = fig.subplots(2, columns)
    panels = [(top[0], "Flow loss", "Loss", [("flow_loss_train", "-"), ("flow_loss_test", "--")]),
              (top[1], "Distance loss (training)", "Loss", [("distance_loss_train", "-")]),
              (top[2], "Learning rate", "Learning rate", [("learning_rate", "-")])]
    panels += [(ax, f"Waypoint error on test drives: {key.removeprefix('error_m_')}", "Metres", [(key, "-")])
               for ax, key in zip(bottom, errors)]
    for ax in {*top, *bottom} - {panel[0] for panel in panels}:
        ax.axis("off")
    for ax, title, ylabel, lines in panels:
        same = lines[0][0] == "learning_rate"               # one line is enough for what both models share
        for model, rows in ([max(histories.items(), key=lambda item: len(item[1]))] if same else histories.items()):
            for key, style in lines:
                points = [(row["epoch"], row[key]) for row in rows if key in row]
                if points:
                    ax.plot(*zip(*points), style, color=MUTED if same else MODELS[model], lw=2, marker="o", ms=4,
                            mfc="white" if style == "--" else None)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        _axes(ax, "Epoch", ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    top[0].legend([Line2D([], [], color=MUTED, lw=2, ls=ls, marker="o", ms=4, mfc=fill)
                   for ls, fill in (("-", MUTED), ("--", "white"))], ["training", "test drives"],
                  fontsize=9, frameon=False, handlelength=4)
    fig.legend([Line2D([], [], color=MODELS[model], lw=2, marker="o", ms=4) for model in histories], list(histories),
               loc="outside upper right", ncols=len(histories), frameon=False)
    part = path.with_name(f".{uuid4().hex}.png")           # both trainings may draw the same file at once
    fig.savefig(part, dpi=110)
    part.rename(path)
