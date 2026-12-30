"""`jackal.py replay <bag>`: both models on a recorded drive, as if the robot drove it with them.

The odometry gives the route, a sub-goal every subgoal_spacing_m, and where the robot is at each camera frame. The
goal is one sub-goal, kept until the robot is within reach_m of it, then the next one, as it would be on the robot.
At each frame the paths are compared with the path really driven next. Writes to <output>/<bag name>/:
    video.mp4    the camera, both models' 8 paths next to the driven path (the one ending closest to the goal
                 marked), and the whole route
    frames.csv   per frame: pose, goal, and per model: time per call; ATE and direction against the driven path, as
                 the mean of its paths; its path ending closest to the goal (number 1-8, how close, its ATE and
                 direction); closest: the model with the path ending closest of all
    paths.npz    the paths themselves, in metres in the robot's frame (x forward, y left), per frame: time_s (N,),
                 subgoal (N,), goal_m (N, 2), driven_m (N, 8, 2; NaN after the bag's end), <model> (N, paths, 8, 2)
    summary.md   runtime, times, ATE and direction per model, and the settings
"""
import csv
import io
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from figures import GOAL, INK, MODELS, MUTED, PATH, _axes  # noqa: E402
from labels import to_local  # noqa: E402
from policy import prepare  # noqa: E402

OTHER = "#8a5cd6"                                          # a model that is neither unet nor decoder


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def yaw_of(q):
    return float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2)))


def to_image(msg, msgtype):
    if msgtype.endswith("CompressedImage"):
        return Image.open(io.BytesIO(bytes(msg.data))).convert("RGB")
    h, w = msg.height, msg.width
    data = np.frombuffer(bytes(msg.data), np.uint8).reshape(h, msg.step)
    if msg.encoding in ("rgb8", "bgr8"):
        pixels = data[:, :3 * w].reshape(h, w, 3)
        return Image.fromarray(np.ascontiguousarray(pixels[..., ::-1]) if msg.encoding == "bgr8" else pixels)
    if msg.encoding == "mono8":
        return Image.fromarray(data[:, :w]).convert("RGB")
    raise SystemExit(f"image encoding {msg.encoding}: only rgb8, bgr8, mono8 and compressed images are read")


def read(bag, cfg, size, frame_rate):
    """Odometry (t, xy, yaw) and the camera frames at frame_rate: [(t, model input, JPEG for the video)]."""
    from rosbags.highlevel import AnyReader
    with AnyReader([bag]) as reader:
        wanted = {cfg["image_topic"]: "image", cfg["odometry_topic"]: "odometry"}
        connections = [c for c in reader.connections if c.topic in wanted]
        missing = set(wanted) - {c.topic for c in connections}
        if missing:
            have = "\n  ".join(f"{c.topic} ({c.msgtype})" for c in sorted(reader.connections, key=lambda c: c.topic)
                               if c.msgtype.split("/")[-1] in ("Image", "CompressedImage", "Odometry"))
            raise SystemExit(f"{bag.name} has no {', '.join(sorted(missing))}. Its images and odometry:\n  {have}")
        start = reader.start_time + int(cfg["start_s"] * 1e9)
        stop = reader.end_time + 1 if cfg["duration_s"] < 0 else start + int(cfg["duration_s"] * 1e9)
        odometry, frames, tick, period = [], [], None, 1 / frame_rate
        messages = reader.messages(connections=connections, start=start, stop=stop)
        for connection, _, raw in tqdm(messages, total=sum(c.msgcount for c in connections), desc="read bag",
                                       unit=" messages", mininterval=1):
            msg = reader.deserialize(raw, connection.msgtype)
            t = stamp(msg)
            if wanted[connection.topic] == "odometry":
                pose = msg.pose.pose
                odometry.append((t, pose.position.x, pose.position.y, yaw_of(pose.orientation)))
            elif tick is None or t >= tick:                # the first image at or after each tick, as a timer would
                image = to_image(msg, connection.msgtype)
                jpeg = io.BytesIO()
                image.save(jpeg, "JPEG", quality=85)
                frames.append((t, prepare(image, size), jpeg.getvalue()))
                tick = t + period if tick is None else tick + period
                while tick <= t:                           # after a gap in the images
                    tick += period
    if len(odometry) < 2 or not frames:
        raise SystemExit(f"{bag.name}: {len(odometry)} odometry messages and {len(frames)} images in that time")
    odometry = np.array(sorted(odometry))
    return (odometry[:, 0], odometry[:, 1:3], np.unwrap(odometry[:, 3])), frames


def route_points(xy, spacing):
    """A point every `spacing` metres along the driven path, and the distance along it of each."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    keep = np.diff(s, prepend=-1.0) > 0                    # standing still adds no length
    s, xy = s[keep], xy[keep]
    at = np.append(np.arange(0, s[-1], spacing), s[-1])
    return np.stack([np.interp(at, s, xy[:, 0]), np.interp(at, s, xy[:, 1])], axis=1), at


def bearing(points):
    return np.degrees(np.arctan2(points[..., 1], points[..., 0]))


def angle(a, b):
    return np.abs((a - b + 180) % 360 - 180)


class Video:
    """Camera | close-up in the robot's frame (forward up) | the whole route."""

    def __init__(self, path, fps, nodes, xy, close_up_m, colours, title):
        self.fig, self.axes = plt.subplots(1, 3, figsize=(16, 5.4), width_ratios=[1.25, 1, 1], layout="constrained")
        self.inset = self.axes[0].inset_axes([0.005, 0.01, 0.24, 0.32])
        self.nodes, self.xy, self.close, self.colours, self.title = nodes, xy, close_up_m, colours, title
        low, high = np.vstack([nodes, xy]).min(axis=0), np.vstack([nodes, xy]).max(axis=0)
        centre, half = (low + high) / 2, max((high - low).max() / 2, 2.0) * 1.08
        self.world = (centre[0] - half, centre[0] + half), (centre[1] - half, centre[1] + half)
        self.writer = FFMpegWriter(fps=fps, codec="h264")         # yuv420p: plays everywhere
        self.writer.setup(self.fig, str(path), dpi=100)
        self.camera = self.seen = None                     # drawn once, then only their pixels change

    def frame(self, t, jpeg, model_input, position, heading, goal_m, subgoal, driven, results, driven_so_far):
        cam, close, world = self.axes
        picture, small = np.asarray(Image.open(io.BytesIO(jpeg))), model_input.transpose(1, 2, 0)
        if self.camera is None:                            # clearing this axes would also remove the inset
            self.camera, self.seen = cam.imshow(picture), self.inset.imshow(small)
            cam.axis("off")
            self.inset.set_xticks([])
            self.inset.set_yticks([])
            self.inset.set_title("model input", fontsize=7, color=INK, pad=2)
        else:
            self.camera.set_data(picture)
            self.seen.set_data(small)
        cam.set_title(f"{self.title}   t = {t:.1f} s", fontsize=10, color=INK)
        close.cla()
        world.cla()

        def up(points):                                    # robot frame -> plot: forward up, left on the left
            points = np.atleast_2d(points)
            return np.stack([-points[..., 1], points[..., 0]], axis=-1)

        x_half = (self.close + 0.6) / 2
        local_nodes = up(to_local(self.nodes, position, heading))
        close.plot(*local_nodes.T, "o", color=PATH, ms=4, zorder=1, label="sub-goals")
        for name, (paths, ms, k, near) in results.items():
            for n, path in enumerate(paths):
                close.plot(*up(np.vstack([[0, 0], path])).T, color=self.colours[name], lw=1.3, alpha=0.75, zorder=2,
                           label=f"{name}: {len(paths)} paths, {ms:.0f} ms" if n == 0 else None)
        near, name, k = min((near, name, k) for name, (_, _, k, near) in results.items())
        line = up(np.vstack([[0, 0], results[name][0][k]]))         # the one path, of all models, ending nearest the goal
        close.plot(*line.T, color=self.colours[name], lw=2.6, zorder=3, marker="o", markevery=[-1], ms=7, mfc="white",
                   mew=1.8, label=f"closest to goal: {name} path {k + 1} ({near:.2f} m)")
        if len(driven):
            close.plot(*up(np.vstack([[0, 0], driven])).T, "o-", color=INK, lw=1.8, ms=3.5, zorder=4,
                       label="driven next")
        close.plot(0, 0, "^", color=INK, ms=10, zorder=5)
        star, distance = up(goal_m)[0], float(np.hypot(*goal_m))
        inside = abs(star[0]) <= x_half and -0.6 <= star[1] <= self.close
        if inside:
            close.plot(*star, "*", color=GOAL, ms=16, mec="white", zorder=6, label=f"goal, {distance:.1f} m")
        else:
            edge = star * min(x_half / max(abs(star[0]), 1e-9), self.close / max(abs(star[1]), 1e-9)) * 0.97
            close.plot(*np.vstack([[0, 0], edge]).T, "--", color=GOAL, lw=1.6, zorder=6,
                       label=f"to the goal, {distance:.1f} m")
        close.set_xlim(-x_half, x_half)
        close.set_ylim(-0.6, self.close)
        close.set_aspect("equal")
        _axes(close, "Left  ←  y (m)  →  right", "Forward x (m)")
        close.xaxis.set_major_formatter(lambda value, _: f"{-value + 0.0:g}")
        close.set_title(f"sub-goal {subgoal}: {distance:.1f} m away, {bearing(goal_m):+.0f}° (left +)", fontsize=10,
                        color=INK)
        close.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False)   # below:
        # inside, it would cover the robot and the start of the paths

        world.plot(*self.xy.T, color=PATH, lw=1.2, zorder=1, label="recorded route")
        world.plot(*self.nodes.T, "o", color=PATH, ms=4, zorder=1, label="sub-goals")
        world.plot(*driven_so_far.T, color=INK, lw=1.6, zorder=2, label="driven so far")
        world.plot(*self.nodes[subgoal], "*", color=GOAL, ms=15, mec="white", zorder=4, label="goal")
        world.plot(*position, marker=(3, 0, np.degrees(heading) - 90), color=INK, ms=11, ls="none", zorder=5)
        world.set_xlim(*self.world[0])
        world.set_ylim(*self.world[1])
        world.set_aspect("equal")
        _axes(world, "x (m)", "y (m)")
        world.set_title(f"sub-goal {subgoal} of {len(self.nodes) - 1}", fontsize=10, color=INK)
        world.legend(fontsize=7, loc="best", framealpha=0.92, edgecolor="none")
        self.writer.grab_frame()

    def finish(self):
        self.writer.finish()
        plt.close(self.fig)


def replay(config, bag, models, output):
    cfg, policy, route = config["replay"], config["policy"], config["route"]
    rate, spacing = policy["frame_rate_hz"], policy["metric_waypoint_spacing"]
    first = next(iter(models.values()))
    for model in models.values():
        if (model.frames, model.size, model.horizon, model.paths) != (first.frames, first.size, first.horizon, first.paths):
            raise SystemExit(f"{model.name} and {first.name} differ in frames, image size, horizon or paths")
    if not matplotlib.animation.writers.is_available("ffmpeg"):
        raise SystemExit("no ffmpeg for the video: use the deploy env (deploy/environment.yml), it has one")
    bag = Path(bag).expanduser()
    (odo_t, odo_xy, odo_yaw), frames = read(bag, cfg, first.size, rate)

    def pose(t):
        t = np.asarray(t)
        return np.stack([np.interp(t, odo_t, odo_xy[:, 0]), np.interp(t, odo_t, odo_xy[:, 1])], axis=-1), \
            np.interp(t, odo_t, odo_yaw)

    nodes, node_s = route_points(odo_xy, route["subgoal_spacing_m"])
    usable = [i for i in range(first.frames - 1, len(frames)) if odo_t[0] <= frames[i][0] <= odo_t[-1]]
    if not usable:
        raise SystemExit(f"no camera frame has {first.frames - 1} frames before it and odometry at its time")
    print(f"{bag.name}: {len(frames)} frames at {rate} Hz, odometry over {odo_t[-1] - odo_t[0]:.0f} s, route "
          f"{node_s[-1]:.0f} m, {len(nodes) - 1} sub-goals {route['subgoal_spacing_m']:g} m apart; "
          f"{len(usable)} frames for the models", flush=True)
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(odo_xy, axis=0), axis=1))])
    start = np.interp(frames[usable[0]][0], odo_t, along)       # how far along the route the robot starts
    subgoal = min(int(np.searchsorted(node_s, start, side="right")), len(nodes) - 1)   # the first one ahead

    name = bag.stem if bag.is_file() else bag.name
    out = Path(output) / name
    out.mkdir(parents=True, exist_ok=True)
    colours = {m: MODELS.get(m, OTHER) for m in models}
    video = Video(out / "video.mp4", rate * cfg["video_speed"], nodes, odo_xy, cfg["close_up_m"], colours, name)
    random = np.random.default_rng(policy["seed"])
    shape = (1, first.paths, first.horizon, 2)
    fixed = random.standard_normal(shape).astype(np.float32)
    rows, t0 = [], frames[usable[0]][0]
    kept = {"time_s": [], "subgoal": [], "goal_m": [], "driven_m": [], **{m: [] for m in models}}
    for i in tqdm(usable, desc="replay", unit=" frames", mininterval=1):
        t, model_input, jpeg = frames[i]
        position, heading = pose(t)
        while subgoal < len(nodes) - 1 and np.linalg.norm(nodes[subgoal] - position) <= route["reach_m"]:
            subgoal += 1                                   # reached: the next one (the last one stays)
        goal_m = to_local(nodes[subgoal], position, heading)
        images = np.concatenate([frames[j][1] for j in range(i - first.frames + 1, i + 1)])[None]
        noise = fixed if policy["noise"] == "fixed" else random.standard_normal(shape).astype(np.float32)
        later = t + np.arange(1, first.horizon + 1) / rate
        driven = to_local(pose(later[later <= odo_t[-1]])[0], position, heading)
        row = {"time_s": round(t - t0, 3), "x_m": position[0], "y_m": position[1],
               "yaw_deg": float(np.degrees(heading)), "subgoal": subgoal,
               "goal_forward_m": goal_m[0], "goal_left_m": goal_m[1], "goal_m": float(np.hypot(*goal_m))}
        full = len(driven) == first.horizon
        moved = full and np.hypot(*driven[-1]) > spacing       # the direction of a robot standing still means nothing
        results = {}
        for model_name, model in models.items():
            started = time.perf_counter()
            paths = model(images, (goal_m / spacing)[None].astype(np.float32), np.zeros(1, bool), noise) * spacing
            ms = (time.perf_counter() - started) * 1e3
            ends = np.linalg.norm(paths[:, -1] - goal_m, axis=1)          # how far each path ends from the goal
            k = int(ends.argmin())
            ate = np.linalg.norm(paths - driven, axis=-1).mean(axis=1) if full else None   # per path
            direction = angle(bearing(paths[:, -1]), bearing(driven[-1])) if moved else None
            row.update({f"{model_name}_ms": ms,
                        f"{model_name}_ate_m": float(ate.mean()) if full else "",
                        f"{model_name}_direction_deg": float(direction.mean()) if moved else "",
                        f"{model_name}_closest_path": k + 1,
                        f"{model_name}_closest_end_m": float(ends[k]),
                        f"{model_name}_closest_ate_m": float(ate[k]) if full else "",
                        f"{model_name}_closest_direction_deg": float(direction[k]) if moved else ""})
            results[model_name] = (paths, ms, k, float(ends[k]))
            kept[model_name].append(paths)
        row["closest"] = min(models, key=lambda m: row[f"{m}_closest_end_m"])
        rows.append(row)
        kept["time_s"].append(t - t0)
        kept["subgoal"].append(subgoal)
        kept["goal_m"].append(goal_m)
        kept["driven_m"].append(np.vstack([driven, np.full((first.horizon - len(driven), 2), np.nan)]))
        video.frame(t - t0, jpeg, model_input, position, heading, goal_m, subgoal, driven, results,
                    odo_xy[odo_t <= t])
    video.finish()

    with open(out / "frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()} for row in rows)
    np.savez_compressed(out / "paths.npz", **{key: np.asarray(value, np.int32 if key == "subgoal" else np.float32)
                                                 for key, value in kept.items()})
    summary(out, bag, config, models, rows, node_s[-1])
    print(f"-> {out}/video.mp4, frames.csv, paths.npz, summary.md")


def summary(out, bag, config, models, rows, length):
    def mean(key):
        values = [r[key] for r in rows if r[key] != ""]
        return f"{np.mean(values):.3f}" if values else "-"

    closest = [r["closest"] for r in rows]
    lines = [f"# Replay of {bag.name}", "",
             f"{len(rows)} frames at {config['policy']['frame_rate_hz']} Hz, route {length:.0f} m. ATE: the mean "
             "distance between a path's waypoints and the robot's positions in the next 8 frames, matched in time, "
             "so driving faster than the training data (~0.25 m per frame) adds to it. Direction: between the ends.", "",
             "| Model | Runs on | Where its nodes ran | ms per call, median | 95% under | ATE, mean of its paths (m) "
             "| direction, mean of its paths (deg) | ATE, its path closest to the goal (m) | direction, that path (deg) "
             "| has the path closest to the goal (frames) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, model in models.items():
        ms = np.array([r[f"{name}_ms"] for r in rows])
        lines.append(f"| {name} | {model.providers[0]} | {model.placement} | {np.median(ms):.1f} | "
                     f"{np.percentile(ms, 95):.1f} | {mean(f'{name}_ate_m')} | {mean(f'{name}_direction_deg')} | "
                     f"{mean(f'{name}_closest_ate_m')} | {mean(f'{name}_closest_direction_deg')} | "
                     f"{100 * closest.count(name) / len(closest):.0f} % |")
    settings = {key: config[key] for key in ("models", "runtime", "policy", "route", "replay")}
    lines += ["", "## Settings", "", "```yaml", yaml.safe_dump(settings, sort_keys=False).strip(), "```", ""]
    text = "\n".join(lines)
    (out / "summary.md").write_text(text)
    print("\n".join(lines[4:4 + len(models) + 2]))
