#!/usr/bin/env python3
"""FlowNav with metric goals: get the data, relabel it, train two models and compare them.

  metric_goals.py prepare all       fetch, process, relabel and audit --save, for every dataset in loader.datasets

  metric_goals.py fetch   recon     stream the first trajectories of the archive into raw/ (tartan_drive: see
                                    tartan_drive.py)
  metric_goals.py process recon     raw/ -> processed/<trajectory>/images.zip + traj_data.pkl
  metric_goals.py relabel recon     processed/ -> labels/<trajectory>.npz (the originals are never changed)
  metric_goals.py audit   recon     pose and label checks, printed and saved as a figure
  metric_goals.py view    recon     before/after window (--save: PNG files instead)
  metric_goals.py view    recon --varied     samples from different days, light and goals

  metric_goals.py check    all      GPU, internet, and speed and memory of training on random images
  metric_goals.py loader   all      build the training loaders and time a few batches
  metric_goals.py train    unet     metric goal + FlowNav's U-Net; run it again to continue a stopped training
  metric_goals.py train    decoder  metric goal + LiMo-style waypoint decoder
  metric_goals.py evaluate all      straight line, unet and decoder on the same test frames
  metric_goals.py export   all      model.pt -> model.onnx for the robot (deploy/), checked against PyTorch

  --config config.yaml slurm/rocket.yaml     the values in later files replace those in earlier ones
"""
import argparse
import html
import io
import pickle
import re
import shutil
import tarfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import yaml
from tqdm import tqdm

import labels as L


class PoseUnpickler(pickle.Unpickler):
    """Loads arrays only: a downloaded pickle could otherwise run any code."""

    def find_class(self, module, name):
        if re.fullmatch(r"numpy(\._?core\.(multiarray|numeric))?", module) and name in (
                "_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"{module}.{name} is not allowed in traj_data.pkl")


class Dataset:
    def __init__(self, name, config):
        if name not in config["datasets"]:
            raise SystemExit(f"{name} is not in the config; known: {', '.join(config['datasets'])}")
        root = Path(__file__).resolve().parent / Path(config["root"]).expanduser()
        self.name, self.cfg = name, config["datasets"][name]
        unit = self.cfg["metric_waypoint_spacing"] * config["labels"]["waypoint_spacing"]   # metres per waypoint
        low, high = config["labels"]["goal_waypoints"]     # the same range for every dataset, as the model sees it
        self.label_cfg = {**config["labels"], "min_goal_m": round(low * unit, 6), "max_goal_m": round(high * unit, 6),
                          "end_slack": self.cfg["end_slack"]}
        self.raw, self.processed, self.labels, self.figures = (
            root / kind / name for kind in ("raw", "processed", "labels", "figures"))

    def trajectories(self):
        names = sorted(p.parent.name for p in self.processed.glob("*/traj_data.pkl"))
        if not names:
            raise SystemExit(f"no trajectories in {self.processed}/<trajectory>/traj_data.pkl")
        return names

    def poses(self, traj):
        with open(self.processed / traj / "traj_data.pkl", "rb") as f:
            data = PoseUnpickler(f).load()
        return np.asarray(data["position"], float)[:, :2], np.asarray(data["yaw"], float).reshape(-1)

    def images(self, traj, frames):
        """The JPEG files of these frames, from images.zip or, as in NoMaD's layout, from <frame>.jpg."""
        folder = self.processed / traj
        try:
            with zipfile.ZipFile(folder / "images.zip") as z:
                return [io.BytesIO(z.read(f"{t}.jpg")) for t in frames]
        except FileNotFoundError:
            return [io.BytesIO((folder / f"{t}.jpg").read_bytes()) for t in frames]

    def recorded_at(self, traj):
        """Local date and time: from a RECON-style name or the recorded stamps, else None."""
        if found := re.search(r"(\d{4})-(\d\d)-(\d\d)-(\d\d)-(\d\d)-(\d\d)", traj):
            return datetime(*map(int, found.groups()))
        if "timezone" in self.cfg:
            with open(self.processed / traj / "traj_data.pkl", "rb") as f:
                stamp = float(PoseUnpickler(f).load()["time"][0])
            return datetime.fromtimestamp(stamp, ZoneInfo(self.cfg["timezone"])).replace(tzinfo=None)
        return None

    def labeled(self):
        names = sorted(p.stem for p in self.labels.glob("*.npz"))
        if not names:
            raise SystemExit(f"no labels in {self.labels}: run `relabel {self.name}` first")
        return names

    def load_labels(self, traj):
        with np.load(self.labels / f"{traj}.npz") as f:
            return dict(f)


def write_trajectory(out, images, data):
    """One zip instead of a file per image: a cluster limits the number of files. JPEGs are stored as they are."""
    out.mkdir(parents=True, exist_ok=True)
    part = out / "images.part"
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        for i, jpeg in enumerate(images):
            z.writestr(f"{i}.jpg", jpeg)
    part.rename(out / "images.zip")
    part = out / "traj_data.part"
    with open(part, "wb") as f:
        pickle.dump(data, f)
    part.rename(out / "traj_data.pkl")                     # last: its presence marks a complete trajectory


def unsupported(ds, command):
    raise SystemExit(f"`{command}` does not know {ds.name}. Put {ds.name} in {ds.processed} with NoMaD's scripts, "
                     "then start at `relabel`.")


class ResumingDownload:
    """A URL read from start to end. What has arrived is kept in `folder`, so after a lost connection, or in a later
    job, the download continues at the same byte."""

    def __init__(self, url, folder, retries=20, wait=15):
        self.url, self.retries, self.wait = url, retries, wait
        self.position, self.response = 0, None
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as head:
            self.size, self.etag = int(head.headers["Content-Length"]), head.headers["ETag"]
        self.file = folder / f"archive-{re.sub(r'[^0-9A-Za-z]', '', self.etag)}.part"    # another file, another name
        self.writer = open(self.file, "ab", buffering=0)
        self.reader = open(self.file, "rb")
        self.saved = self.file.stat().st_size

    def read(self, size):
        if self.position == self.saved < self.size:
            self.receive()
        data = self.reader.read(min(size, self.saved - self.position))
        self.position += len(data)
        return data

    def receive(self):
        failures = 0
        while True:
            try:
                if self.response is None:
                    # If-Range: a changed file comes back whole (200) and is refused below
                    headers = {"Range": f"bytes={self.saved}-", "If-Range": self.etag}
                    self.response = urllib.request.urlopen(
                        urllib.request.Request(self.url, headers=headers), timeout=60)
                    if self.response.status != 206:
                        raise SystemExit("the server did not resume the download; run fetch again")
                data = self.response.read(1 << 18)
                if not data:
                    raise ConnectionError("connection closed early")
                break
            except OSError as error:
                self.response, failures = None, failures + 1
                if failures > self.retries:
                    raise
                print(f"  {error}; reconnecting at {self.saved / 1e9:.2f} GB", flush=True)
                time.sleep(self.wait)
        if self.file.stat().st_size != self.saved:
            raise SystemExit(f"another fetch is writing {self.file}")
        self.writer.write(data)
        self.saved += len(data)

    def close(self):
        self.reader.close()
        self.writer.close()


def fetch(ds, config, args):
    if ds.cfg["format"] == "processed_zip":
        return fetch_zip(ds, args)
    if ds.cfg["format"] == "sacson_bags":
        return fetch_sacson(ds, args)
    if ds.cfg["format"] == "tartan_drive_bags":
        import tartan_drive
        return tartan_drive.fetch(ds, args)
    if ds.cfg["format"] != "recon_hdf5":
        unsupported(ds, "fetch")
    wanted = ds.cfg["num_trajectories"]
    print(f"{ds.cfg['url']}\n  -> {ds.raw}, {'all' if wanted < 0 else wanted} trajectories")
    if args.dry_run:
        return
    complete = ds.raw / "complete"                         # holds the number of files in the whole archive
    if complete.exists() and len(list(ds.raw.glob("*.hdf5"))) >= int(complete.read_text()):
        print("already complete")
        return
    ds.raw.mkdir(parents=True, exist_ok=True)
    count, all_read = 0, False
    download = ResumingDownload(ds.cfg["url"], ds.raw)
    if download.saved:
        print(f"{download.saved / 1e9:.2f} of {download.size / 1e9:.2f} GB are here already", flush=True)
    with (tarfile.open(fileobj=download, mode="r|gz") as tar,
          tqdm(total=download.size, unit="B", unit_scale=True, desc="fetch", mininterval=1) as bar):
        for member in tar:
            bar.update(download.position - bar.n)
            if count == wanted:
                break
            if not (member.isfile() and member.name.endswith(".hdf5")):
                continue
            count += 1
            target = ds.raw / Path(member.name).name
            if target.exists() and target.stat().st_size == member.size:
                continue
            part = target.with_suffix(".part")
            with open(part, "wb") as out:
                shutil.copyfileobj(tar.extractfile(member), out)
            part.rename(target)
        else:
            all_read = True
    download.close()
    if all_read:                                           # everything is unpacked: the archive is not needed any more
        complete.write_text(str(count))
        download.file.unlink()
    print(f"{count} trajectories in {ds.raw}")


def fetch_zip(ds, args):
    target = ds.raw / f"{ds.name}.zip"
    print(f"{ds.cfg['url']}\n  -> {target}")
    if args.dry_run or target.exists():
        return
    ds.raw.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    with urllib.request.urlopen(ds.cfg["url"], timeout=60) as response, open(part, "wb") as out:
        size = int(response.headers["Content-Length"] or 0)
        with tqdm(total=size, unit="B", unit_scale=True, desc="fetch", mininterval=1) as bar:
            while data := response.read(1 << 20):
                out.write(data)
                bar.update(len(data))
    if not zipfile.is_zipfile(part):
        raise SystemExit(f"the server did not send the whole zip: see {part}")
    part.rename(target)


def process_zip(ds):
    archive = ds.raw / f"{ds.name}.zip"
    if not archive.exists():
        raise SystemExit(f"no {archive}: run `fetch {ds.name}` first")
    with zipfile.ZipFile(archive) as z:
        trajectories = {}
        for name in z.namelist():                          # <top>/<trajectory>/<file>, nothing else
            if found := re.fullmatch(r"[^/]+/([\w-]+)/(\d+\.jpg|traj_data\.pkl)", name):
                trajectories.setdefault(found[1], {})[found[2]] = name
        done = 0
        for traj, files in tqdm(trajectories.items(), desc="process", mininterval=1):
            out = ds.processed / traj
            if (out / "traj_data.pkl").exists():
                done += 1
                continue
            if "traj_data.pkl" not in files:
                tqdm.write(f"  skipped {traj}: no traj_data.pkl")
                continue
            with z.open(files["traj_data.pkl"]) as f:
                data = PoseUnpickler(f).load()
            # some values are 1-element arrays
            position = np.array([[np.ravel(v)[0] for v in row] for row in data["position"]], float)
            yaw = np.array([np.ravel(v)[0] for v in data["yaw"]], float)
            if (len(yaw) != len(position) or not (np.isfinite(position).all() and np.isfinite(yaw).all())
                    or any(f"{i}.jpg" not in files for i in range(len(position)))):
                tqdm.write(f"  skipped {traj}: missing images or poses")
                continue
            if ds.cfg["fix_right_turns"]:
                position = L.fix_right_turns(position, yaw)
            write_trajectory(out, (z.read(files[f"{i}.jpg"]) for i in range(len(position))),
                             {"position": position, "yaw": yaw})
            done += 1
    print(f"{done} of {len(trajectories)} trajectories in {ds.processed}")


def fetch_sacson(ds, args):
    def listing(url, pattern):
        with urllib.request.urlopen(url, timeout=60) as response:
            links = re.findall(r'href="([^"]+)"', response.read().decode(errors="replace"))
        return sorted(link for link in map(html.unescape, links) if re.fullmatch(pattern, link))

    def download(job):
        url, target = job
        if target.exists():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as out:
                    shutil.copyfileobj(response, out, 1 << 20)
                    size = int(response.headers["Content-Length"])
                if part.stat().st_size != size:
                    raise ConnectionError("connection closed early")
                part.rename(target)
                return
            except OSError as error:
                tqdm.write(f"  {url}: {error}, attempt {attempt + 1} of 5")
                time.sleep(5)
        raise SystemExit(f"could not download {url}; run fetch again, finished bags are kept")

    base, count = ds.cfg["url"], ds.cfg["bags_per_folder"]
    jobs = []
    for folder in listing(base, r"\w{3}-\d\d-\d{4}-[\w-]+/"):
        bags = listing(base + folder, r"\d+\.bag")
        jobs += [(base + folder + bag, ds.raw / folder / bag) for bag in (bags if count < 0 else bags[:count])]
    print(f"{base}\n  -> {ds.raw}, {len(jobs)} bags, {sum(target.exists() for _, target in jobs)} already there")
    if args.dry_run:
        return
    with ThreadPoolExecutor(ds.cfg["parallel"]) as pool:
        list(tqdm(pool.map(download, jobs), total=len(jobs), desc="fetch", unit="bag", mininterval=1))


def process_sacson_bag(job):
    """One bag -> its forward trajectories. Returns (kept frames, all frames, trajectories, problem or None)."""
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore
    ds, path = job
    store = get_typestore(Stores.ROS1_NOETIC)
    images, poses = [], []                                 # each row starts with its time on the bag clock
    try:
        with Reader(path) as bag:
            topics = ds.cfg["image_topic"], ds.cfg["odom_topic"]
            for connection, t, raw in bag.messages([c for c in bag.connections if c.topic in topics]):
                msg = store.deserialize_ros1(raw, connection.msgtype)
                if connection.topic == topics[0]:
                    images.append((t, msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9, msg.data.tobytes()))
                else:
                    p, q = msg.pose.pose.position, msg.pose.pose.orientation
                    poses.append((t, p.x, p.y, np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))))
    except Exception as error:                             # a damaged bag must not stop the others
        return 0, 0, 0, f"{path}: {error}"
    if len(images) < 2 or len(poses) < 2:
        return 0, 0, 0, f"{path}: no images or no odometry"
    images = images[::ds.cfg["frame_step"]]
    # Image and odometry are written together, about 2 ms apart, so the nearest pose is the matching one.
    pose_t, image_t = np.array([p[0] for p in poses]), np.array([i[0] for i in images])
    after = np.searchsorted(pose_t, image_t).clip(1, len(pose_t) - 1)
    nearest = np.where(image_t - pose_t[after - 1] < pose_t[after] - image_t, after - 1, after)
    if np.abs(pose_t[nearest] - image_t).max() > 5e7:      # 50 ms
        return 0, 0, 0, f"{path}: images without odometry"
    pose = np.array([p[1:] for p in poses])[nearest]
    position, yaw, stamp = pose[:, :2], pose[:, 2], np.array([i[1] for i in images])
    if not np.isfinite(pose).all():
        return 0, 0, 0, f"{path}: missing poses"
    segments, kept = L.forward_segments(position, yaw), 0
    for n, (a, b) in enumerate(segments):
        out = ds.processed / f"{path.parent.name}_{path.stem}_{n}"          # NoMaD's names
        write_trajectory(out, (image[2] for image in images[a:b]),
                         {"position": position[a:b], "yaw": yaw[a:b], "time": stamp[a:b]})
        kept += b - a
    return kept, len(images), len(segments), None


def process_sacson(ds):
    bags = sorted(ds.raw.glob("*/*.bag"))
    if not bags:
        raise SystemExit(f"no bags in {ds.raw}: run `fetch {ds.name}` first")
    with Pool(6) as pool:
        results = list(tqdm(pool.imap(process_sacson_bag, [(ds, b) for b in bags]), total=len(bags),
                            desc="process", unit="bag", mininterval=1))
    for *_, problem in results:
        if problem:
            print(f"  skipped {problem}")
    kept, frames, count = (sum(r[i] for r in results) for i in range(3))
    print(f"{len(bags)} bags: {count} forward trajectories, {kept} of {frames} frames -> {ds.processed}")


def process(ds, config, args):
    if ds.cfg["format"] == "processed_zip":
        return process_zip(ds)
    if ds.cfg["format"] == "sacson_bags":
        return process_sacson(ds)
    if ds.cfg["format"] == "tartan_drive_bags":
        import tartan_drive
        return tartan_drive.process(ds)
    if ds.cfg["format"] != "recon_hdf5":
        unsupported(ds, "process")
    import h5py
    files = sorted(ds.raw.glob("*.hdf5"))
    if not files:
        raise SystemExit(f"no .hdf5 files in {ds.raw}: run `fetch {ds.name}` first")
    done = 0
    for path in tqdm(files, desc="process", mininterval=1):
        out = ds.processed / path.stem
        if (out / "traj_data.pkl").exists():
            done += 1
            continue
        try:
            with h5py.File(path, "r") as f:
                position, yaw = f["jackal/position"][:, :2], f["jackal/yaw"][()]
                images = f["images/rgb_left"][:]
        except (OSError, KeyError) as error:
            tqdm.write(f"  skipped {path.name}: {error}")
            continue
        if len(images) != len(position) or not (np.isfinite(position).all() and np.isfinite(yaw).all()):
            tqdm.write(f"  skipped {path.name}: missing images or poses")
            continue
        write_trajectory(out, map(bytes, images), {"position": position, "yaw": yaw})
        done += 1
    print(f"{done} of {len(files)} trajectories in {ds.processed}")


def relabel(ds, config, args):
    ds.labels.mkdir(parents=True, exist_ok=True)
    for old in ds.labels.glob("*.npz"):                    # labels of an earlier config
        old.unlink()
    samples, frames, empty = 0, 0, []
    goal_range = [ds.label_cfg["min_goal_m"], ds.label_cfg["max_goal_m"]]
    names = ds.trajectories()
    for traj in tqdm(names, desc="relabel", mininterval=1):
        position, yaw = ds.poses(traj)
        frames += len(position)
        result = L.relabel(traj, position, yaw, ds.label_cfg)
        if result is None:
            empty.append(traj)
            continue
        np.savez(ds.labels / f"{traj}.npz", **result, goal_range_m=goal_range)
        samples += len(result["t"])
    print(f"{samples} samples from {frames} frames, {len(names) - len(empty)} trajectories, "
          f"goals {goal_range[0]:g}-{goal_range[1]:g} m -> {ds.labels}")
    if empty:
        print(f"{len(empty)} trajectories gave none (too short, or the robot moves less than min_goal_m)")


def load_config(paths):
    """The first file has every setting; each later one replaces single values."""
    def replace(old, new, where):
        for key, value in new.items():
            if key not in old:
                raise SystemExit(f"{where}: there is no setting `{key}` to replace")
            if isinstance(old[key], dict) and isinstance(value, dict):
                replace(old[key], value, f"{where}: {key}")
            else:
                old[key] = value

    config = yaml.safe_load(paths[0].read_text())
    for path in paths[1:]:
        replace(config, yaml.safe_load(path.read_text()) or {}, path)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "fetch", "process", "relabel", "audit", "view", "check",
                                            "loader", "train", "evaluate", "export"])
    parser.add_argument("target", help="a dataset of the config, or all: those in loader.datasets. "
                                       "For train: unet or decoder; for check and export: those or all")
    parser.add_argument("--config", type=Path, nargs="+", default=[Path(__file__).with_name("config.yaml")],
                        help="one or more files; values in later ones replace earlier ones")
    parser.add_argument("--dry-run", action="store_true", help="fetch: only print what would be downloaded")
    parser.add_argument("--save", action="store_true", help="view, audit: write PNG files, open no window")
    parser.add_argument("--varied", action="store_true", help="view: samples that differ as much as possible")
    parser.add_argument("--trajectory", help="view: start at this trajectory")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "loader":
        import loader
        return loader.check(config, args.target)
    if args.command in ("train", "check"):
        import models
        import train
        if args.target not in models.GENERATORS and (args.command, args.target) != ("check", "all"):
            raise SystemExit(f"{args.command} one of: {', '.join(models.GENERATORS)}")
        return getattr(train, args.command)(config, args.target)
    if args.command == "evaluate":
        import evaluate
        return evaluate.evaluate(config, args.target)
    if args.command == "export":
        import export
        if args.target not in (*export.GENERATORS, "all"):
            raise SystemExit(f"export one of: {', '.join(export.GENERATORS)}, all")
        return export.export(config, args.target)
    names = config["loader"]["datasets"] if args.target == "all" else [args.target]
    steps = ["fetch", "process", "relabel", "audit"] if args.command == "prepare" else [args.command]
    if args.command == "prepare":
        args.save = True
    if args.dry_run:
        steps = steps[:1]
    if {"audit", "view"} & set(steps):
        import matplotlib
        if args.save:
            matplotlib.use("Agg")
        import figures
    for name in names:
        ds = Dataset(name, config)
        for step in steps:
            print(f"== {step} {name}", flush=True)
            if step in ("audit", "view"):
                getattr(figures, step)(ds, config, args)
            else:
                {"fetch": fetch, "process": process, "relabel": relabel}[step](ds, config, args)
    if "fetch" in steps and not args.dry_run:              # training needs them, perhaps where there is no internet
        import train
        train.depth_weights(config)


if __name__ == "__main__":
    main()
