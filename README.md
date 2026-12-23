# Lift-Splat-Shoot on nuScenes

Six surround cameras go in. A 200×200 bird's-eye grid comes out, with two
channels: vehicle and drivable area. The training metric is per-class IoU.
Phase 1 is the scaffold: configs, nuScenes loading, BEV targets, a model that
runs a real forward, and the Explorer job scripts. It does not download
nuScenes and it does not ship pretrained weights.

## How it works

### Geometry (`data/geometry.py`)

nuScenes cameras are OpenCV (x right, y down, z forward). Ego is x forward,
y left, z up. Global is that log's map frame, in meters. `compose_sensor_to_global`
is `global_from_ego @ ego_from_sensor`. Cameras are then mapped into the lidar
keyframe ego, which is the frame used for both the splat and the targets.

### Dataset and BEV targets (`data/dataset.py`, `data/bev.py`)

A keyframe loads all six cameras, resizes them, and scales the intrinsics to
match. Vehicle boxes whose category starts with `vehicle.` are drawn into
channel 0. Drivable area comes from map expansion polygons (exteriors filled,
holes punched) in channel 1.

The stored grid is ego-frame at the lidar keyframe. x is forward, y is left.
Row 0 is behind the vehicle (ego x = −50 m) and row 199 is forward (ego x just
below +50 m). Column 0 is ego-right (ego y = −50 m) and column 199 is ego-left
(ego y just below +50 m), because the column index grows with ego +y. A cell
`(row, col)` covers x in `[−50 + row·0.5, −50 + (row+1)·0.5)` and y in
`[−50 + col·0.5, −50 + (col+1)·0.5)`. The point 10 m forward and 5 m left
falls in row 120, column 110. Cells are 0.5 m over [−50 m, 50 m], so the grid is
200×200. The `.npz` files keep this layout. They are not flipped.

Every picture of that grid uses the same display flip, `utils.bev_vis.display_bev`:
flip up-down and left-right, so forward is up and ego left is on the left of
the image, matching the camera photo. That path is wandb (`prediction_panel`),
`tools/visualize.py`, and `tools/visualize_alignment.py`. Missing metadata or a
missing `maps/expansion/<location>.json` raises before any label is guessed.

### Model (`models/`)

The backbone is a small stride-2 CNN shared by every camera. It is randomly
initialized from the config seed. Lift predicts a depth distribution and a
context vector per feature pixel and multiplies them, which turns each pixel
into a ray. Splat unprojects that ray with the intrinsics, transforms it with
the ego extrinsic, and sums features into BEV cells. The head emits two logit
channels at the BEV resolution. `model(images)` runs on CPU with built-in
pinhole intrinsics and six surround extrinsics when calibration is omitted.

### Train and eval (`train.py`, `eval.py`)

Both read a YAML config, fix the seed, and log the resolved config. Training
uses AdamW, BCE-with-logits (a cell can be both vehicle and drivable), and
AMP when CUDA is on. Checkpoints land in `last.pt` and are loaded automatically
on the next start. `--dummy` runs the same step on synthetic batches so the
GPU path can be smoked before the dataset arrives. `eval.py` prints
`vehicle_iou` and `drivable_iou` on the full grid. For a front-camera run it
also prints the same IoU inside the ground wedge, out to 50 m. An empty class
(nothing predicted and nothing labeled) scores 1.

### Tools

`tools/check_layout.py` prints PRESENT or MISSING for the metadata tables,
camera folders, and map expansion. The process exits non-zero only when the
requested split's required tables are absent. `tools/visualize.py` writes a
six-camera contact sheet of the resized training images and a BEV target PNG.
The PNG uses the display flip above: forward is up, ego left is image left.
Red is vehicle, green is drivable.

### Cluster scripts

`scripts/smoke_cuda.sh` only prints `torch.cuda.is_available()` and the device
name. `scripts/debug_gpu_short.sbatch` is a 2-hour gpu-short job.
`scripts/eval_phase2.sbatch` is the Phase 2 val eval on that same gpu-short
partition, so evaluation is not run on a login node. The full trainval chain
is `bash scripts/run_phase2_full.sh` from the repo root on a login node; it
only submits jobs. `bash scripts/status_phase2.sh` shows the queue and the
current step. `scripts/train_gpu.sbatch`
is an 8-hour gpu job that resubmits itself with `sbatch --dependency=afterany`
so the walltime does not end the run. Stop that chain with `scancel` on the
printed `CHAIN_JOB`, or `touch` the `STOP` file named in the script. The
training and eval scripts refuse to start outside SLURM.

## Explorer

Explorer is SLURM on Rocky Linux. Do not run installs, training, or `nvidia-smi`
on a login node. The H200 (140 GB) is requested with `--gres=gpu:h200:1`.

| Partition | Walltime default / max | GPUs per job | Who can use it |
| --- | --- | --- | --- |
| `gpu-short` | 1 h / 2 h | 1 | everyone, higher priority, debug |
| `gpu-interactive` | 1 h / 2 h | 1 | Open OnDemand or `srun` |
| `gpu` | 4 h / 8 h | 1 | everyone |
| `multigpu` | 4 h / 24 h | up to 8 | separate access request (ServiceNow) |

Open OnDemand: pick the application, set the partition to `gpu-interactive`
(or `gpu-short` / `gpu`), and set the GPU type to `h200`. An interactive shell
from a login node:

```bash
srun --partition=gpu-interactive --nodes=1 --pty --gres=gpu:h200:1 --ntasks=1 --mem=16G --time=01:00:00 /bin/bash
```

### Environment

Confirm module names, then load the CUDA toolkit that matches `pytorch-cuda=12.1`
in `requirements/environment.yml`. Build the env on a CPU compute node. Conda
packages and the env itself go under `/scratch/$USER`, not `$HOME` (the home
quota is 75 GB). Do not `conda init` into `~/.bashrc`.

```bash
module avail cuda
module avail anaconda3
srun --partition=short --nodes=1 --cpus-per-task=4 --mem=16G --time=02:00:00 --pty /bin/bash
module load anaconda3/2024.06
module load cuda/12.1.1
export CONDA_PKGS_DIRS=/scratch/$USER/conda-pkgs
export PIP_CACHE_DIR=/scratch/$USER/pip-cache
cd /path/to/this/repo
conda env create --prefix /scratch/$USER/envs/lss -f requirements/environment.yml
source activate /scratch/$USER/envs/lss
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

On a GPU node the same `python -c` should print `True`. `scripts/smoke_cuda.sh`
prints `cuda_available` and the device name (expect `NVIDIA H200` on these nodes).

`module avail cuda` on the documented module list shows `cuda/12.1.1`,
`cuda/12.3.0`, and `cuda/12.8.0`. This environment file pins `pytorch-cuda=12.1`.
Load `cuda/12.1.1` with it. If you load a different CUDA module, change
`pytorch-cuda` to that version and recreate the env. The wheel carries its own
CUDA runtime; an older `libcudart` earlier on `LD_LIBRARY_PATH` makes
`torch.cuda.is_available()` false.

## nuScenes

Create an account at <https://www.nuscenes.org/nuscenes> and accept the terms.
Download **Mini** first and check the layout. Then download **Trainval**
(metadata and blobs) and **Map expansion v1.3** into the same directory.
This repo never downloads them for you.

Keep the tree on scratch or on project storage, never in `$HOME`. Scratch is
`/scratch/<username>` and is purged on the monthly scratch purge, so a copy
you must keep belongs in `/projects/<lab>` with `NUSCENES_ROOT` pointed at it.
Configs default to `/scratch/${USER}/nuscenes`. Override with `NUSCENES_ROOT`.
Checkpoints default to `/scratch/${USER}/lss-checkpoints` and override with
`CHECKPOINT_DIR`.

Transfer with rsync to the Explorer transfer node (do this from the machine
that already holds the extracted tree):

```bash
rsync -aP ./nuscenes/ <username>@xfer.discovery.neu.edu:/scratch/<username>/nuscenes/
```

Globus: sign in at <https://app.globus.org> with Northeastern University, open
the collection **Discovery Cluster** (the managed collection on
`dtn-03.rc.northeastern.edu`), and transfer into the dataroot. On that
collection, Explorer `/projects/<name>` is `/work/<name>`.

Expected layout:

```text
/scratch/<username>/nuscenes/
  maps/expansion/boston-seaport.json
  maps/expansion/singapore-hollandvillage.json
  maps/expansion/singapore-onenorth.json
  maps/expansion/singapore-queenstown.json
  samples/CAM_FRONT/              # also FRONT_LEFT, FRONT_RIGHT, BACK, BACK_LEFT, BACK_RIGHT
  samples/LIDAR_TOP/
  sweeps/CAM_FRONT/               # and the other sensors
  sweeps/LIDAR_TOP/
  v1.0-mini/
    attribute.json  calibrated_sensor.json  category.json  ego_pose.json
    instance.json   log.json                map.json       sample.json
    sample_annotation.json  sample_data.json  scene.json
    sensor.json     visibility.json
  v1.0-trainval/                # same tables, after the full trainval download
```

Switch `configs/default.yaml` `data.version` from `v1.0-mini` to `v1.0-trainval`
after the full tables are in place. Map expansion is required for drivable
targets on either split.

## Phase 2

Phase 2 is the front-camera baseline that later stages have to beat. The grid,
the label rules, and the commands live in `docs/phase2.md`. On Explorer, from
the repo root, `bash scripts/run_phase2_full.sh` submits the cache, both
training runs, val eval, and the results table.

## Phase 3

Phase 3 is the six-camera Lift-Splat-Shoot model. Commands and the eval-release
debug check live in `docs/phase3.md`. Run `bash scripts/run_phase3_debug.sh`
first, then `bash scripts/report_phase3_release.sh`. The full chain is
`bash scripts/run_phase3_full.sh`.

## Commands

```bash
pytest -q
python train.py --config configs/debug.yaml --dummy --steps 1
python eval.py --config configs/debug.yaml --dummy
python tools/check_layout.py --root /scratch/$USER/nuscenes --version v1.0-mini
bash scripts/smoke_cuda.sh
export NUSCENES_ROOT=/scratch/$USER/nuscenes
# open notebooks/sanity_check.ipynb on a GPU or CPU compute node
python tools/visualize.py --root "$NUSCENES_ROOT" --index 0 --output outputs/vis
```

Submit training only through SLURM, from the repo root:

```bash
mkdir -p outputs/slurm
sbatch --mail-user="${LSS_MAIL_USER:-${USER}@northeastern.edu}" scripts/debug_gpu_short.sbatch
LSS_DUMMY=1 sbatch --mail-user="${LSS_MAIL_USER:-${USER}@northeastern.edu}" scripts/debug_gpu_short.sbatch
sbatch --mail-user="${LSS_MAIL_USER:-${USER}@northeastern.edu}" scripts/train_gpu.sbatch
```

`LSS_DUMMY=1` is the pre-data CUDA smoke (five synthetic steps on gpu-short).
The training script chains a successor job before it starts learning.

## Verification checklist

`pytest -q` exits 0. The geometry tests check an identity chain and a known
translation (sensor +1 m in x, ego +2 m in y, origin lands at (1, 2, 0)).
The shape test checks logits `(B, 2, 200, 200)` on a dummy CPU batch.

`python train.py --config configs/debug.yaml --dummy --steps 1` logs the
resolved config, then a line `dummy step 0 loss <finite float>`, then
`saved checkpoint .../last.pt`. On a machine without `/scratch/$USER` the
checkpoint falls back to `outputs/checkpoints/last.pt` and the log says so.

`python eval.py --config configs/debug.yaml --dummy` prints:

```text
vehicle_iou 0.NNNNNN
drivable_iou 0.NNNNNN
```

`python tools/check_layout.py` before any download prints `MISSING` for
`v1.0-mini/*.json` and exits 1 with `required v1.0-mini metadata: ABSENT`.
After mini is extracted, those thirteen tables are `PRESENT` and the line is
`required v1.0-mini metadata: OK` (exit 0). Map files can still be `MISSING`;
training then fails with the path of the missing `maps/expansion/*.json`.

`bash scripts/smoke_cuda.sh` on CPU prints `cuda_available False` and
`device cpu`. On an H200 allocation it prints `cuda_available True` and
`device NVIDIA H200`.

The sanity notebook shows a 2×3 grid titled CAM_FRONT, CAM_FRONT_RIGHT,
CAM_FRONT_LEFT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT. LiDAR points sit on
cars, the road, and building faces, colored by depth. The sky is empty, and
points behind the camera are dropped. A cloud in the sky or a smear that
ignores object edges means the extrinsic chain or the intrinsic scale is wrong.

`tools/visualize.py` writes `cameras.png` (the six resized views) and
`bev_target.png` (forward up, red vehicle, green drivable).

## Common failures

**Coordinate frames.** A point that is correct in the camera frame is not in
ego until the OpenCV-to-ego rotation is applied, and it is not in the keyframe
until both the camera and the lidar have gone sensor → ego → global. Using the
static calibrated sensor and skipping the ego pose leaves LiDAR floating in
the sky. BEV row 0 is behind the vehicle (−x), not the front. The PNG flips
that so the front is at the top of the image. The network and the target use
the unflipped array.

**CUDA / driver mismatch.** `torch.cuda.is_available()` false, or
`CUDA driver version is insufficient`, means the loaded `cuda/*` module and
`pytorch-cuda` in the env disagree, or the node driver is older than the
wheel. Check `module list` and `nvidia-smi` (the CUDA Version line) on the
GPU node. Recreate the env rather than mixing two toolkits in one prefix.

**`$HOME` quota.** The home quota is 75 GB and is not increased. Conda
package caches, the env, nuScenes, checkpoints, and wandb runs will fill it.
`check-quota /home/$USER` from a `short` partition shell shows the usage.
`CONDA_PKGS_DIRS`, `PIP_CACHE_DIR`, `NUSCENES_ROOT`, and `CHECKPOINT_DIR`
should all sit under `/scratch/$USER` or `/projects/<lab>`. Scratch is purged
monthly; a purge deletes the dataset even if checkpoints were being resumed.

**DataLoader workers and `pin_memory`.** `pin_memory` is enabled only when
CUDA is visible. On a node with a small `/dev/shm`, workers die with a bus
error or the loader hangs after the first batches. Set `data.num_workers: 0`
in the config (the debug config already does). Do not raise workers above
`--cpus-per-task`.

## Module-name assumptions

These names are what the Explorer docs list. Run `module avail` before relying
on them, in case the module list has moved.

- `anaconda3/2024.06` is the Anaconda module on the published module list.
  Activation is `source activate /scratch/$USER/envs/lss`, not `conda activate`,
  because conda is not initialized in `~/.bashrc`.
- `cuda/12.1.1` is paired with `pytorch-cuda=12.1`. The same page also lists
  `cuda/12.3.0` and `cuda/12.8.0`. There is no `cuda/12.4` module.
- The conda pin `pytorch=2.5.1` plus `pytorch-cuda=12.1` is this repo's choice
  for that 12.1 module. The Explorer PyTorch guide's own example is
  `torch==2.4.1` from the cu121 pip index. If the conda solve fails, use that
  pip line inside the activated env after `module load cuda/12.1.1`.
- `--mem` and `--cpus-per-task` in the sbatch files are sized for this job.
  They are not cluster maximums. Partition names, the 2 h / 8 h caps, and
  `--gres=gpu:h200:1` match the H200 quick start and the GPU overview.
- Config paths use `/scratch/${USER}` because that is the documented scratch
  directory. The docs do not name a `$SCRATCH` variable. Set `NUSCENES_ROOT`
  if your directory is elsewhere.
- `xfer.discovery.neu.edu` is the documented Explorer transfer node. The rsync
  path `/scratch/<username>/nuscenes` on that host is assumed to be the same
  filesystem you see on a login node.
- The Globus collection name **Discovery Cluster** is documented, including
  the `/projects/<name>` → `/work/<name>` mapping. Whether `/scratch/<user>`
  is visible on that collection is not stated there. If it is not, use rsync.
