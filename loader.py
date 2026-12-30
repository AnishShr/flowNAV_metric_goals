"""PyTorch datasets and loaders over the metric-goal labels.

    from loader import build_loaders
    train_loader, test_loaders = build_loaders(config)       # config: the parsed config.yaml

Each item has 4 fields:

    images     (3 * (context_size + 1), H, W)  past and current images, oldest first, 0-1
    goal       (2,)  the metric goal, robot frame (forward, left), divided by the waypoint spacing
    path       (len_traj_pred, 2)  target waypoints, same frame and unit
    log_steps  log(1 + steps to the goal): the steps themselves reach the hundreds and would swamp the loss
"""
import re
import time
import zlib

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset as TorchDataset

import labels as L
from metric_goals import Dataset


def recording(ds, traj):
    """Trajectories with the same name here were cut from one recording, or mirror each other."""
    found = re.match(ds.cfg["recording"], traj)
    if not found:
        raise SystemExit(f"{ds.name}: `recording` in the config does not match {traj}")
    return "_".join(found.groups())


def in_test(ds, traj, cfg):
    """Split by a hash of the recording's name: no split files, and adding data moves nothing between the sides."""
    key = f"{cfg['split_seed']} {ds.name} {recording(ds, traj)}"
    return zlib.crc32(key.encode()) / 2**32 < cfg["test_fraction"]


class MetricGoalDataset(TorchDataset):
    """One item per labeled frame. Training draws one of the frame's goals; testing always takes the first."""

    def __init__(self, config, name, split):
        self.ds, self.train = Dataset(name, config), split == "train"
        labels, self.image_size = self.ds.label_cfg, tuple(config["loader"]["image_size"])
        self.spacing = labels["waypoint_spacing"]
        self.context = labels["context_size"]
        self.scale = self.ds.cfg["metric_waypoint_spacing"] * self.spacing
        self.names = [traj for traj in self.ds.labeled()
                      if in_test(self.ds, traj, config["loader"]) == (split == "test")]
        rows = {key: [] for key in ("t", "goal_t", "k", "goal", "waypoints")}
        owner, first, count, total = [], [], [], 0
        for n, traj in enumerate(self.names):
            lab = self.ds.load_labels(traj)
            if (list(lab["goal_range_m"]) != [labels["min_goal_m"], labels["max_goal_m"]]
                    or lab["waypoints"].shape[1] != labels["len_traj_pred"]):
                raise SystemExit(f"{name}: the labels were made with another config; run `relabel {name}` again")
            for key in rows:
                rows[key].append(lab[key].astype(np.int32 if lab[key].dtype.kind == "i" else np.float32))
            _, start, repeats = np.unique(lab["t"], return_index=True, return_counts=True)
            owner.append(np.full(len(start), n, np.int32))
            first.append(start + total)
            count.append(repeats)
            total += len(lab["t"])
        if not total:
            raise SystemExit(f"{name}: no {split} trajectories")
        self.rows = {key: np.concatenate(value) for key, value in rows.items()}
        self.owner, self.first, self.count = map(np.concatenate, (owner, first, count))

    def __len__(self):
        return len(self.first)

    def image(self, file):
        with Image.open(file) as image:
            w, h = image.size
            # FlowNav's preprocessing: centre crop to 4:3, then resize
            size = (h, int(h * 4 / 3)) if w > h else (int(w * 3 / 4), w)
            return TF.to_tensor(TF.center_crop(image.convert("RGB"), size).resize(self.image_size))

    def route(self, i):
        """The recorded path from item i's frame to its test goal: robot frame, same unit as `path`."""
        row = int(self.first[i])
        t, goal_t = int(self.rows["t"][row]), int(self.rows["goal_t"][row])
        position, yaw = self.ds.poses(self.names[self.owner[i]])
        return L.to_local(position[t:goal_t + 1], position[t], yaw[t]) / self.scale

    def __getitem__(self, i):
        row = int(self.first[i])
        if self.train:
            row += int(torch.randint(int(self.count[i]), ()))      # torch's generator differs in every worker
        traj, t = self.names[self.owner[i]], int(self.rows["t"][row])
        past = range(t - self.context * self.spacing, t + 1, self.spacing)
        return (torch.cat([self.image(file) for file in self.ds.images(traj, past)]),
                torch.from_numpy(self.rows["goal"][row] / self.scale),
                torch.from_numpy(self.rows["waypoints"][row] / self.scale),
                torch.tensor(np.log1p(self.rows["k"][row]), dtype=torch.float32))


def build_loaders(config, names=None, generator=None):
    """(training loader over all datasets together, {dataset: test loader}). `generator` fixes the training order."""
    cfg = config["loader"]
    names = names or cfg["datasets"]
    options = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"], pin_memory=torch.cuda.is_available(),
                   persistent_workers=cfg["num_workers"] > 0)
    train = [MetricGoalDataset(config, name, "train") for name in names]
    test = {name: MetricGoalDataset(config, name, "test") for name in names}
    return (DataLoader(ConcatDataset(train), shuffle=True, drop_last=True, generator=generator, **options),
            {name: DataLoader(data, shuffle=False, **options) for name, data in test.items()})


def check(config, which, batches=10):
    names = config["loader"]["datasets"] if which == "all" else [which]
    train, test = build_loaders(config, names)
    print(f"{'dataset':14}{'train frames':>14}{'test frames':>14}{'trajectories':>14}")
    for part, (name, loader) in zip(train.dataset.datasets, test.items()):
        print(f"{name:14}{len(part):>14}{len(loader.dataset):>14}"
              f"{f'{len(part.names)} + {len(loader.dataset.names)}':>14}")
    if not len(train):
        raise SystemExit("fewer training frames than batch_size")
    start, seen = None, 0
    for n, batch in enumerate(train):
        if n == 0:                                                 # the first batch includes starting the workers
            for key, value in zip(("images", "goal", "path", "log_steps"), batch):
                print(f"  {key:14}{str(tuple(value.shape)):22}{float(value.min()):8.2f} to {float(value.max()):.2f}")
            start = time.time()
        else:
            seen += len(batch[0])
        if n == batches:
            break
    if seen:
        rate = seen / (time.time() - start)
        print(f"{rate:.0f} samples/s: one epoch of {len(train.dataset)} samples loads in "
              f"{len(train.dataset) / rate / 60:.1f} min")
