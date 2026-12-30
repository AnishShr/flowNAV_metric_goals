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
    python metric_goals.py process recon    # -> data/processed: images.zip + traj_data.pkl per trajectory
    python metric_goals.py relabel recon    # -> data/labels: one .npz per trajectory
    python metric_goals.py audit   recon    # checks poses and labels, saves data/figures/recon/audit.png

- Start long downloads inside `tmux`. `fetch` survives dropped connections. If it is stopped, run it again: finished
  files are kept, but RECON is one archive and is read from its start again.
- After changing anything under `labels` or a `min_goal_m`, only `relabel` is needed.
- The images of a trajectory are in one zip, because clusters limit the number of files. Folders in NoMaD's layout
  (`0.jpg`, `1.jpg`, ...) work too.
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

- The weights go to `runs/<run>/<model>/`: `model.pt` (for use) and `latest.pt` (to continue).
- **Stopped?** Run the same command again: it continues after the last finished epoch.
- **New experiment?** Change `train: run` in `config.yaml`. A run with other settings is never overwritten.
- **GPU memory:** `batch_size: 512` needs about 35 GB (extrapolated; 64 needs 4.4 GB). If you lower it, use the same
  value for both models. The Depth Anything V2 weights (99 MB) are downloaded at the first start.

### Summary of every epoch, and training curves

Rewritten after every epoch, so you can watch them during training:

    results/<run>/
      unet/      summary.md  summary.csv  training_curve.png
      decoder/   summary.md  summary.csv  training_curve.png
      training_curves.png      both models in the same plots
      comparison/              written by step 6

- **Flow loss** is what is trained. If it keeps falling on the training drives but rises on the test drives, the model
  memorises. The test value can be the lower one at first: it uses the averaged weights after the epoch, without dropout.
- **Waypoint error** is the distance in metres to the driven waypoints, on `validation_samples` test frames per dataset.
- `model.pt` is always the last epoch. The lowest error in the table is marked only for information.

### On the Rocket cluster (University of Tartu)

The [HPC docs](https://docs.hpc.ut.ee/public/) require that all work goes through Slurm; the login node is only for the
queue and for moving data. `slurm/` has one job file per step. They use `config.yaml` with the few changes in
`slurm/rocket.yaml` (the full data, 14 loading processes, run name).

    ssh <username>@rocket.hpc.ut.ee                 # from the university network or its VPN
    git clone https://github.com/AnishShr/flowNAV_metric_goals.git
    cd flowNAV_metric_goals
    module load miniconda3/25.5.1
    conda env create -f environment.yml

    sbatch slurm/check.job                          # read its log before you go on
    sbatch slurm/prepare.job                        # one task per dataset; then look at data/figures/*/audit.png
    sbatch slurm/train.job                          # both models side by side
    sbatch --dependency=afterok:<id of the training job> slurm/evaluate.job

- **Watch:** `squeue -u $USER` lists your jobs. `tail -f slurm/logs/<log file>` shows the progress bar with the time left
  (`elapsed<left`); for training it covers all epochs. Ctrl+C stops only the watching, not the job.
- **Mail when a job ends:** `sbatch --mail-type=END,FAIL --mail-user=<address> slurm/train.job`
- **Time limit reached?** Submit the same job again. Training continues after its last finished epoch, the RECON download
  at the same byte, and the SACSoN download after the last finished bags. Their server can be slow: at 0.15 MB/s, RECON
  alone takes 4 days, so `prepare.job` may need that more than once. Never run it twice at the same time.
- **Get the results,** from your own computer:
  `rsync -av <username>@rocket.hpc.ut.ee:flowNAV_metric_goals/results/ results/`
- **Space:** check `myquota`. `data/raw` (about 94 GB, and up to 53 GB more until RECON is unpacked) can be deleted once the
  audits look right.

`check.job` prints the GPU and driver, tries every download, and trains both models for a few steps at the full batch
size. If something fails there:

| Problem | Do this |
|---|---|
| a download fails | the compute nodes have no internet: run `python metric_goals.py fetch all --config config.yaml slurm/rocket.yaml` on the login node inside `screen`, then `prepare.job` |
| `PyTorch sees no GPU` | the driver is too old for CUDA 13: install the CUDA 12.6 build, see step 1 |
| the job waits very long | another GPU: `sbatch --gres=gpu:h200-141g:1 slurm/train.job` (`squeue --start -u $USER` shows the expected start) |
| `conda env create` is killed | the login node has 6 GB of memory: run it in `srun -p main --mem=16G -c 4 -t 01:00:00 --pty bash` |

Rocket's V100 GPUs (`tesla`) do not work: too little memory, and this PyTorch build does not support them.

## 6. Compare them on test drives

    python metric_goals.py evaluate all

Both models and a straight line to the goal answer for the same held-out frames. It prints a table per dataset, for all
frames and for the *turning* ones, where the driver did not head straight for the goal, and saves `results.csv` and
figures in `results/<run>/comparison/`. Each figure shows the camera image, the 8 drawn paths of both models, the
expert's 8 target waypoints, and the expert's recorded path on to the goal. When that path leaves the close-up, a third
panel shows it whole: it tells why a far goal often points somewhere else than where the expert drove first.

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
| `figures.py` | the viewer, the audit figure and the training curves |
| `loader.py` | PyTorch datasets, split and loaders |
| `models.py` | the shared encoder and the two waypoint generators |
| `train.py` | training, its summaries, and `check` |
| `evaluate.py` | the comparison |
| `slurm/` | jobs and settings for the Rocket cluster |

`models.py` is adapted from FlowNav (MIT License, Copyright (c) 2025 UTN Artifical Intelligence and Robotics Lab, see `LICENSE-FlowNav`).
