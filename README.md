# FlowNav with metric goals

[FlowNav](https://github.com/utn-air/flownav) is told where to go with a goal image. This repository relabels its
training data with **metric goals** instead: a position in the robot's own frame, `x` forward and `y` left, in metres.
It downloads the data, writes the labels, and shows them before and after.

The goal of a frame is a place the robot really reached later in the same drive, from its recorded odometry, so no
manual labels are needed.

**Not included yet:** the training loader and the change to FlowNav's model.

## 1. Install

Python 3.10 or newer; ROS is not needed.

    git clone https://github.com/AnishShr/flowNAV_metric_goals.git
    cd flowNAV_metric_goals
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

## 2. Choose how much data

In `config.yaml`:

| Setting | Try it out | Full training |
|---|---|---|
| `datasets: recon: num_trajectories` | `40` | `-1` (all, 53 GB download) |
| `datasets: sacson: bags_per_folder` | `1` (1.9 GB) | `-1` (all 576 bags, 40 GB) |
| `labels: goals_per_frame` | `1` | `5` (more goals for the same image) |
| `root` | `data` | a disk with about 150 GB free |

GoStanford is always complete (0.8 GB).

## 3. Download and relabel

    .venv/bin/python metric_goals.py prepare all

This runs four steps for each dataset. Each can also be run alone, for one dataset or for `all`:

    .venv/bin/python metric_goals.py fetch   recon    # download -> data/raw
    .venv/bin/python metric_goals.py process recon    # -> data/processed: 0.jpg ... + traj_data.pkl per trajectory
    .venv/bin/python metric_goals.py relabel recon    # -> data/labels: one .npz per trajectory
    .venv/bin/python metric_goals.py audit   recon --save   # checks poses and labels: data/figures/recon/audit.png

- Start long downloads inside `tmux`. `fetch` survives dropped connections. If it is stopped, run it again: finished
  files are kept, but RECON is one archive and is read from its start again.
- RECON's server can be slow at the beginning of the archive (0.1 MB/s seen) and fast later (12 MB/s): let it run.
- After changing anything under `labels` or a `min_goal_m`, only `relabel` is needed.
- `data/raw` can be deleted once `process` is done.
- In the audit, "motion minus yaw" must be close to 0: a wrong yaw rotates every goal.

## 4. Look at the labels

    .venv/bin/python metric_goals.py view recon --varied    # different days, light, goal distances and directions
    .venv/bin/python metric_goals.py view recon             # arrow keys: left/right sample, up/down trajectory

Add `--save` on a machine without a screen: PNG files go to `data/figures/recon`.

## The labels

`data/labels/<dataset>/<trajectory>.npz` has one row per sample, in metres and radians, in the robot frame at frame `t`:

| Field | Meaning |
|---|---|
| `t`, `goal_t`, `k` | current frame, goal frame, steps between them |
| `goal` | the metric goal (forward, left) |
| `goal_yaw` | heading at the goal, relative to now |
| `waypoints` | the next 8 positions; after a near goal is reached they stay on it |

For training, divide `goal` and `waypoints` by the dataset's `metric_waypoint_spacing`, as FlowNav does.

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
- **For a train/test split,** keep each GoStanford trajectory and its `F` copy on the same side.

## Files

| | |
|---|---|
| `config.yaml` | every parameter |
| `metric_goals.py` | the commands |
| `labels.py` | the relabeling itself |
| `figures.py` | the viewer and the audit figure |
