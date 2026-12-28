# FlowNav with metric goals

[FlowNav](https://github.com/utn-air/flownav) is told where to go with a goal image. This repository relabels its
training data with **metric goals** instead: a position in the robot's own frame, `x` forward and `y` left, in metres.
It downloads the data, writes the labels, shows them before and after, and serves them to PyTorch.

The goal of a frame is a place the robot really reached later in the same drive, from its recorded odometry, so no
manual labels are needed.

**Not included yet:** the change to FlowNav's model. Its encoder still reads the goal image, see
[Use in FlowNav](#use-in-flownav).

## 1. Install

Python 3.10 or newer; ROS is not needed.

    git clone https://github.com/AnishShr/flowNAV_metric_goals.git
    cd flowNAV_metric_goals
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt torch torchvision

Or install `requirements.txt` into the environment you train FlowNav in, and use its `python` below.

## 2. Choose how much data

In `config.yaml`:

| Setting | Try it out | Full training |
|---|---|---|
| `datasets: recon: num_trajectories` | `40` | `-1` (all, 53 GB download) |
| `datasets: sacson: bags_per_folder` | `1` (1.9 GB) | `-1` (all 576 bags, 40 GB) |
| `labels: goals_per_frame` | `1` | `5` (training draws one of the five each time) |
| `root` | `data` | a disk with about 150 GB free |

GoStanford is always complete (0.8 GB).

## 3. Download and relabel

    .venv/bin/python metric_goals.py prepare all

This runs four steps for each dataset. Each can also be run alone, for one dataset or for `all`:

    .venv/bin/python metric_goals.py fetch   recon    # download -> data/raw
    .venv/bin/python metric_goals.py process recon    # -> data/processed: 0.jpg ... + traj_data.pkl per trajectory
    .venv/bin/python metric_goals.py relabel recon    # -> data/labels: one .npz per trajectory
    .venv/bin/python metric_goals.py audit   recon    # checks poses and labels, saves data/figures/recon/audit.png

- Start long downloads inside `tmux`. `fetch` survives dropped connections. If it is stopped, run it again: finished
  files are kept, but RECON is one archive and is read from its start again.
- After changing anything under `labels` or a `min_goal_m`, only `relabel` is needed.
- `data/raw` can be deleted once `process` is done.
- In the audit, "motion minus yaw" must be close to 0: a wrong yaw rotates every goal.

## 4. Look at the labels

    .venv/bin/python metric_goals.py view recon --varied    # different days, light, goal distances and directions
    .venv/bin/python metric_goals.py view recon             # arrow keys: left/right sample, up/down trajectory

Add `--save` on a machine without a screen: PNG files go to `data/figures/recon`.

## 5. Check the training loader

    .venv/bin/python metric_goals.py loader all

It prints the size of the train and test sets, the fields of a batch, and how fast batches load. If loading is slower
than the GPU, raise `num_workers`.

In your own training code:

```python
import yaml
from loader import build_loaders

train_loader, test_loaders = build_loaders(yaml.safe_load(open("config.yaml")))
for obs_image, goal_image, actions, distance, goal_pos, dataset_index, action_mask in train_loader:
    ...   # goal_pos (B, 2) is the metric goal, actions (B, 8, 2) the target waypoints
```

`goal_pos` and `actions` are divided by the dataset's `metric_waypoint_spacing`, so one unit is about one step of that
robot. On your robot, divide the goal by its own metres per waypoint, and multiply the predicted waypoints by it.

## Use in FlowNav

The loader returns the same seven fields as FlowNav's `ViNT_Dataset`, so in its `train.py` the two loaders can be
replaced by `build_loaders(...)`. That alone still trains on goal images. For metric goals:

1. `flownav/models/nomad_vint.py`: replace the goal EfficientNet with a small MLP on `goal_pos`, for example on
   `[log(1 + distance), cos(bearing), sin(bearing)]`, giving the goal token.
2. `flownav/training/train.py` and `evaluate.py`: pass `goal_pos` to the model in place of `goal_img`.

`distance` is `log(1 + steps)` here, not steps: goals can be hundreds of steps away, which would swamp the loss.

## The datasets

| | Waypoint spacing | Goals | Notes |
|---|---|---|---|
| [RECON](https://sites.google.com/view/recon-robot/dataset) | 0.25 m | 1-20 m | outdoor, Jackal, fisheye camera |
| [GoStanford](https://github.com/robodhruv/visualnav-transformer#data-wrangling) (NoMaD's version) | 0.12 m | 0.5-20 m | indoor |
| [SACSoN / HuRoN](https://sites.google.com/view/sacson-review/huron-dataset) | 0.255 m | 1-20 m | indoor, among people |

FlowNav also trains on SCAND and TartanDrive, which are not supported here yet.

- **GoStanford's positions are corrected.** In right turns they bend the wrong way (by half the turn angle, to the
  wrong side). `process` repairs this, so do not use the zip's own `traj_data.pkl`. After the repair, 99.95 % of the
  mirrored copies (names with an `F`) are exact mirrors of their originals; before, 3 %.
- **SACSoN's bag clock is wrong.** In the bags checked it runs about 3.6 times too fast, so images are taken by count
  (every 3rd, about 1 s apart), not by that clock.
- **The last 3 frames** of RECON and SACSoN drives are never used, as in FlowNav: many drives end in a collision.
- **Train/test split:** by recording, so pieces of one recording, and GoStanford's mirrored copies, never end up on
  both sides. It is computed from the names: there are no split files.

## Files

| | |
|---|---|
| `config.yaml` | every parameter |
| `metric_goals.py` | the commands |
| `labels.py` | the relabeling itself |
| `figures.py` | the viewer and the audit figure |
| `loader.py` | PyTorch datasets, split and loaders |
