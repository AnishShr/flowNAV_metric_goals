# FlowNav with metric goals

[FlowNav](https://github.com/utn-air/flownav) is told where to go with a goal image. Here it is trained with **metric
goals** instead: a position in the robot's own frame, `x` forward and `y` left, in metres. This repository downloads the
data, writes the labels, shows them before and after, trains two models and compares them on held-out drives.

The goal of a frame is a place the robot really reached later in the same drive, from its recorded odometry, so no
manual labels are needed.

| Model | Goal | Waypoints made by |
|---|---|---|
| `unet` | metric | FlowNav's 1D U-Net |
| `decoder` | metric | a transformer whose waypoint queries look at the image patches and the goal, as in [LiMo](https://arxiv.org/abs/2601.17815) |

Everything else is the same in both: encoders, flow matching, data, batches and settings.

## 1. Install

ROS is not needed.

    git clone https://github.com/AnishShr/flowNAV_metric_goals.git
    cd flowNAV_metric_goals
    conda env create -f environment.yml
    conda activate flownav_metric

Check that it sees the GPU (on a cluster, inside a GPU job):

    python -c "import torch; print(torch.cuda.is_available())"

`False` usually means the NVIDIA driver is too old for CUDA 13. Then install the CUDA 12.6 build into the environment:

    pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126

The packages need Linux with glibc 2.28 or newer (`ldd --version`), such as RHEL/Rocky 8 or Ubuntu 20.04. The message
"xFormers not available" is harmless.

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

    python metric_goals.py prepare all

This runs four steps for each dataset. Each can also be run alone, for one dataset or for `all`:

    python metric_goals.py fetch   recon    # download -> data/raw
    python metric_goals.py process recon    # -> data/processed: 0.jpg ... + traj_data.pkl per trajectory
    python metric_goals.py relabel recon    # -> data/labels: one .npz per trajectory
    python metric_goals.py audit   recon    # checks poses and labels, saves data/figures/recon/audit.png

- Start long downloads inside `tmux`. `fetch` survives dropped connections. If it is stopped, run it again: finished
  files are kept, but RECON is one archive and is read from its start again.
- After changing anything under `labels` or a `min_goal_m`, only `relabel` is needed.
- `data/raw` can be deleted once `process` is done.
- In the audit, "motion minus yaw" must be close to 0: a wrong yaw rotates every goal.

## 4. Look at the labels

    python metric_goals.py view recon --varied    # different days, light, goal distances and directions
    python metric_goals.py view recon             # arrow keys: left/right sample, up/down trajectory

Add `--save` on a machine without a screen: PNG files go to `data/figures/recon`.

## 5. Train both models

    python metric_goals.py loader all       # optional: set sizes, and how fast batches load
    python metric_goals.py train unet
    python metric_goals.py train decoder

- Results go to `runs/<run>/<model>/`: `model.pt` (for use), `latest.pt` (to continue) and `log.csv`.
- **Stopped?** Run the same command again: it continues after the last finished epoch.
- **New experiment?** Change `train: run` in `config.yaml`. A run with other settings is never overwritten.
- **GPU memory:** `batch_size: 512` needs about 35 GB (extrapolated; 64 needs 4.4 GB). If you lower it, use the same
  value for both models. The Depth Anything V2 weights (99 MB) are downloaded at the first start.

### On a cluster

Do step 1 and `prepare all` where there is internet. Compute nodes often have none, so also get the depth weights there:

    python -c "import yaml, train; train.depth_weights(yaml.safe_load(open('config.yaml')))"

Then one job per model. For Slurm, saved as `train.sh` and started with `sbatch train.sh unet` and
`sbatch train.sh decoder` (partition, GPU name and time depend on your cluster):

```bash
#!/bin/bash
#SBATCH --job-name=flownav
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=9        # loader.num_workers + 1
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00        # if it runs out, submit again: training continues
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate flownav_metric
python metric_goals.py train "$1"
```

The data is a very large number of small JPEG files. If loading is slow on the shared file system, copy `data/processed` and
`data/labels` to the node's local disk first and point `root` there.

## 6. Compare them on test drives

    python metric_goals.py evaluate all

Both models and a straight line to the goal answer for the same held-out frames. It prints a table per dataset, for all
frames and for the *turning* ones, where the driver did not head straight for the goal, and saves `results.csv` and
figures in `runs/<run>/comparison/`.

| Column | Meaning |
|---|---|
| `error` | mean distance to the driven waypoints, over 8 drawn paths |
| `best` | the same for the best of the 8. High `error` with low `best`: it offers several different ways |
| `end` | distance at the last waypoint |
| `direction` | angle to the driven direction |
| `follows` | the goal is moved from 45° left to 45° right: how far the path turns. 90 = obeys, 0 = ignores the goal |

- The straight line does not look at the image. A model that does not beat it on turning frames has not learned to use it.
- `decoder - unet` comes with a 95 % interval over whole recordings. It does not cover the luck of one training: before
  trusting a small difference, train both again with another `seed` (and another `run`).
- The decoder also sees image patches the U-Net does not. If it wins, that can be the reason too.
- A recorded drive shows one good way, not the only one, and nothing here can collide. The final test is the robot.

## 7. Use a trained model

```python
from train import load_model

model, _ = load_model("runs/first/decoder/model.pt")
# images: (1, 12, 96, 96), 4 frames, oldest first, 0-1, cropped and resized as in loader.py
# goal:   (1, 2), metres forward and left, divided by your robot's metres per waypoint
paths = model.sample(images, goal, paths=8)[0]      # (8, 8, 2), in the same unit
```

The 4 frames must be about as far apart in distance as one waypoint. The goal has to be updated from odometry as the
robot moves.

## What differs from FlowNav

- An MLP on `[log(1 + distance), cos(bearing), sin(bearing)]` replaces the goal EfficientNet. Without a goal, a learned
  "no goal" token takes its place.
- The U-Net gets the goal token next to the averaged scene, not averaged into it: as one of six tokens it was weak.
- The learning rate warms up and falls to 0 once, step by step. FlowNav's code advances its schedule twice per epoch, so
  the rate climbs again in the second half.
- The auxiliary distance head predicts `log(1 + steps)`: goals can be hundreds of steps away.
- Mixed precision is on (`amp: false` turns it off).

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
| `models.py` | the shared encoder and the two waypoint generators |
| `train.py` | training |
| `evaluate.py` | the comparison |

`models.py` is adapted from FlowNav (MIT License, Copyright (c) 2025 UTN Artifical Intelligence and Robotics Lab, see `LICENSE-FlowNav`).
