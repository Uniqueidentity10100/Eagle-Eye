# Phase 2 on a MacBook Air

This is the same front-camera IPM and view-transformer comparison as
`docs/phase2.md`, run on the laptop instead of Explorer. SLURM scripts stay
in the repo for later. The local launcher does not call `sbatch`.

The default data is **v1.0-mini**. Full trainval is about 300 GB and does not
fit on a typical MacBook Air disk. A trainval blob subset is supported when
the metadata and those blob archives are extracted; samples whose keyframe
files are missing are skipped. Eval uses the val split, or the first
`max_val_samples` present val frames.

Rows in `results/results.md` keep the same columns. A local row is marked
`[local <device> <subset>]` so it is not read as a full-dataset score.

## Setup

Apple Silicon, PyTorch with MPS, no CUDA build.

```bash
cd "/Users/arunachalamthyagarajan/Desktop/Eagle Eye/eagle-eye"
conda env create -f requirements/environment-mac.yml
conda activate lss-mac
python -c 'import torch; print(torch.__version__, torch.backends.mps.is_available())'
```

The last command should print a version and `True` on this Mac. If MPS is
`False`, the run falls back to CPU.

## Download only what you need

Create a nuScenes account at <https://www.nuscenes.org/nuscenes> and accept
the terms. Download from that site; this repo does not download the data.

**Mini (default, about 4 GB extracted).** You already have this if
`nuscenes-data/v1.0-mini` and `nuscenes-data/maps/expansion` exist.

```bash
# From the nuScenes download page, save into a folder outside the git repo:
#   v1.0-mini.tgz
#   nuScenes-map-expansion-v1.3.zip
mkdir -p "$HOME/nuscenes"
tar -xzf v1.0-mini.tgz -C "$HOME/nuscenes"
unzip nuScenes-map-expansion-v1.3.zip -d "$HOME/nuscenes/maps"
```

The tree must contain `v1.0-mini/*.json`, `samples/CAM_FRONT`,
`samples/LIDAR_TOP`, and `maps/expansion/<location>.json`. Sweeps are not
required for this keyframe trainer. The other five cameras are not required
for Phase 2.

If the extracted mini set is already at
`/Users/arunachalamthyagarajan/Desktop/Eagle Eye/nuscenes-data`, the launcher
finds that folder when `NUSCENES_ROOT` is unset and `$HOME/nuscenes` is
absent.

**Trainval subset (optional, large).** Each blob archive is about 26–39 GB
compressed. Blobs 1–2 need on the order of 60 GB of free disk for the
archives alone, and more while they extract. Do not download them onto a
disk with about 60 GB free. Use an external disk, extract, then delete the
`.tgz` files. After extract you can delete `sweeps/` and the unused camera
folders to reclaim space. Keep `samples/CAM_FRONT` and `samples/LIDAR_TOP`.

```bash
# Metadata plus the blobs you chose, and the map expansion:
#   v1.0-trainval_meta.tgz
#   v1.0-trainval01_blobs.tgz
#   v1.0-trainval02_blobs.tgz
#   nuScenes-map-expansion-v1.3.zip
tar -xzf v1.0-trainval_meta.tgz -C /path/to/nuscenes
tar -xzf v1.0-trainval01_blobs.tgz -C /path/to/nuscenes
tar -xzf v1.0-trainval02_blobs.tgz -C /path/to/nuscenes
unzip nuScenes-map-expansion-v1.3.zip -d /path/to/nuscenes/maps
```

Val scenes are spread across the ten blobs. With only blobs 1–2, eval uses
the val keyframes whose files are present. Cap that set with
`LSS_MAX_VAL_SAMPLES`.

## Run

From the repo root, with `lss-mac` active:

```bash
conda activate lss-mac
cd "/Users/arunachalamthyagarajan/Desktop/Eagle Eye/eagle-eye"
export NUSCENES_ROOT="/Users/arunachalamthyagarajan/Desktop/Eagle Eye/nuscenes-data"
bash scripts/run_phase2_local.sh
```

That one command checks free disk and memory, caches labels, trains IPM,
trains the view transformer, evaluates both, and writes `results/results.md`.
The two models run one after the other.

Trainval blobs 1–2, with a 200-frame val subset:

```bash
export NUSCENES_ROOT=/path/to/nuscenes
LSS_LOCAL_BLOBS=1-2 LSS_MAX_VAL_SAMPLES=200 bash scripts/run_phase2_local.sh
```

Defaults in `configs/phase2_local.yaml`: image `128×352`, batch 2, 0 workers,
4000 steps, checkpoint every 25 steps. After the first 50 training steps the
log prints seconds per step and the hours remaining.

Device order is CUDA, then MPS, then CPU. AMP is used only when that device
supports it. This Mac's MPS autocast path is probed at start; if bf16 is not
available the run uses fp16 when that works, otherwise fp32. IPM's
`grid_sample` backward currently runs on CPU through
`PYTORCH_ENABLE_MPS_FALLBACK=1`.

## Resume

`train.py` loads `last.pt` automatically. Checkpoints are written every 25
steps and on Ctrl+C. A closed lid sleeps the Mac; if the process is killed,
run the same command again. Finished stages with a `DONE` file are skipped.

```bash
bash scripts/run_phase2_local.sh
```

## Progress

```bash
bash scripts/status_phase2_local.sh
tail -f outputs/local/logs/ipm.log
tail -f outputs/local/logs/view.log
```

`progress.json` in `outputs/local/ipm` or `outputs/local/view` has the
current step, loss, and the ETA after step 50. `last.pt` should keep getting
newer while a run is alive.
