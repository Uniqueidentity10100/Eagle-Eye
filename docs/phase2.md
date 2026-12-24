# Phase 2: front-camera baseline

Phase 2 is the number Phase 3 has to beat. It sees only `CAM_FRONT`. The grid,
the labels, the loss metric, and the training budget stay fixed so a later
6-camera Lift-Splat-Shoot run is a fair comparison rather than a different task.

## How the ground truth is built

The grid is ego-frame at the lidar keyframe. x is forward, y is left, z is up.
Cells run from −50 m to +50 m at 0.5 m, which is 200×200. Row 0 is behind the
vehicle. Column 0 is ego-right (negative y), because the column index grows
with ego +y. The npz files keep that layout. PNG viewers flip both axes, so
in the picture forward is up and ego left is on the left, the same way the
camera photo is arranged. A left-right swap in that picture is a frame bug.
Flipping the stored labels to "fix" the picture would desynchronize them from
IPM and from the later 6-camera splat, which bin the same way.

Vehicle channel. Each box is transformed global → ego with the inverse of the
lidar ego pose, and the bottom face is filled. The classes are nuScenes
`vehicle.car`, `vehicle.truck`, `vehicle.bus` (rigid and bendy), `vehicle.trailer`,
and `vehicle.construction`. Bikes and emergency vehicles are left out.
`labels.min_visibility` defaults to 2. nuScenes levels are 1 (0–40% of the box
visible), 2 (40–60%), 3 (60–80%), and 4 (80–100%). Level 1 is dropped so a
fully hidden box is not a false negative for a camera. Set it to 1 to keep
every box. The token on the annotation is the level string itself.

Drivable channel. `NuScenesMap` polygons for the log's location are clipped
around the ego, then rotated into the ego frame with the same matrix as the
boxes. Exteriors are filled and holes are punched back out.

`tools/precompute_labels.py` writes `uint8` arrays to
`/scratch/$USER/lss-bev-cache/{version}/{split}/{token}.npz` plus a `meta.json`
of the bounds, categories, and visibility floor. A config that does not match
that file is refused. Training loads the npz and does not touch the map.

## How IPM works

The encoder (ResNet-18 or EfficientNet-B0, ImageNet weights, cut at stride 8)
emits a feature per coarse pixel. Backbone batch-norm stays in eval mode on
the ImageNet running statistics, and its scale and bias are not trained, so
a training step and `eval.py` see the same features. The BEV decoder uses
GroupNorm. The view transformer is a linear map with no batch-norm; it goes
through that same decoder. Phase 1's small backbone is GroupNorm already, so
this is the default for every phase.

The default projection is backward IPM (`model.ipm: backward`). Each BEV cell
center on z = 0 is transformed into the front camera with the stored
`ego_from_camera` and the intrinsic. Bilinear sampling reads the feature map
there. Cells that project outside the image, or behind the camera, are zero.
`model.ipm: forward` keeps the older ray splat: each feature-cell center is
cast onto z = 0 and averaged into the bin it hits. At stride 8 that splat
only fills about 187 cells, so the forward overfit could not paint most
vehicles. The rear half of the grid still has no front-camera evidence.

## How the view transformer works

The same encoder features are used, but geometry is not. Image width is flipped
so image-left (ego +y) lines up with high BEV columns. Each column is flattened
along height and channels, and a linear layer maps that vector to one full BEV
column. Bilinear resize takes the feature width to 200 columns. The decoder is
the same module IPM uses. This baseline is allowed to be wrong about metric
depth; it exists so Phase 3 has to beat both a calibrated projection and a
learned one.

Color jitter does not move pixels, so the intrinsic is unchanged. A random
crop shifts the principal point by the crop origin and scales the focal length
by the resize back to the network resolution. The extrinsic is not touched,
because the camera did not move.

## Commands

From the repo root, on a compute node, with the Phase 1 env. If that env was
created before Phase 2, install the matching torchvision once:

```bash
conda install -y -c pytorch torchvision=0.20.1
export TORCH_HOME=/scratch/$USER/torch
export NUSCENES_ROOT=/scratch/$USER/nuscenes
```

Precompute labels. Mini first, then trainval. Train and val are separate.
`data.max_samples` limits training only; the cache always covers the whole split.

```bash
python tools/precompute_labels.py --config configs/phase2_overfit.yaml --split train
python tools/precompute_labels.py --config configs/phase2_overfit.yaml --split val
python tools/precompute_labels.py --config configs/phase2_front.yaml --split train
python tools/precompute_labels.py --config configs/phase2_front.yaml --split val
```

Look at one frame before trusting the loss. The cyan wedge should open
forward over the road that is visible in the photo.

```bash
python tools/visualize_alignment.py --config configs/phase2_overfit.yaml --index 0 --output outputs/align
```

Overfit four mini samples. Loss should fall, and vehicle IoU should climb off
the floor of a random head. A 200-step run on v1.0-mini (loss about 1.44 → 0.57,
vehicle IoU about 0.01 → 0.31, drivable IoU about 0.11) is a healthy start:
vehicle IoU was still rising, and the predictions sat in front of the ego, on
the same side of the road as the photo. Drivable IoU stays lower here because
the label covers the whole square, including road behind the car, and IPM only
writes features where the front camera sees the ground. A prediction behind
the ego, or on the opposite side from the photo, is the bug. The config needs
`train.epochs` high enough that `--max-steps 200` is not cut off by the epoch
cap (four samples and batch size 2 is two steps per epoch). Augmentation is
off here on purpose.

```bash
python train.py --config configs/phase2_overfit.yaml --max-steps 200 --no-resume
```

Memorization check, both baselines, 2000 steps. Four samples and batch size 2
is two steps per epoch, and `train.epochs` is 1000 so the cap is not hit first.
Overfit configs set `save_epochs: false` so a 1000-epoch run keeps `last.pt`
instead of one checkpoint per epoch. IoU below is every one of the four
samples, threshold 0.5. Full-grid is the headline. Visible is the ground wedge.

```bash
python train.py --config configs/phase2_overfit.yaml --max-steps 2000 --no-resume
python train.py --config configs/phase2_overfit_view.yaml --max-steps 2000 --no-resume
```

Backward IPM (`model.ipm: backward`) and frozen backbone batch-norm, measured
at step 2000. The all-four row is the same in train mode and in `eval.py`
mode. The log row is the last two training steps, each one batch of two.

| | vehicle | drivable | vehicle visible | drivable visible |
| --- | ---: | ---: | ---: | ---: |
| backward IPM, all four | 0.7885 | 0.4416 | 0.9943 | 0.9884 |
| backward IPM, last log batches | 0.750–0.826 | 0.435–0.449 | 0.992–0.997 | 0.988 |
| view transformer, all four | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| view transformer, last log batches | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Visible-region vehicle IoU for backward IPM is 0.994. Full-grid drivable stays
near 0.44 because most of that label is outside the front camera.

The forward ray splat (`model.ipm: forward`), with batch-norm still updating
on batches of two, is the run before this change. Train mode and `eval.py`
disagreed. At step 2000, `model.eval()` scored the view transformer at vehicle
0.840 and drivable 0.939 on the full grid, and vehicle 0.820 and drivable
0.961 inside the wedge. The training log was higher, vehicle 0.997 and
drivable 0.998, visible vehicle 1.000 and visible drivable 1.000.

That forward splat does not clear 0.8, and more steps will not. From about
step 200 the loss stays near 0.56. That plateau starts while the learning rate
is still about 3e-4, and the all-four score is unchanged at step 2000. Train
mode sits on the decoder's footprint: vehicle 0.277, drivable 0.110, visible
vehicle 0.308, visible drivable 0.246. Stride-8 rays hit about 187 ground
cells. Two 3×3 layers reach a 5×5 around each hit, which covers 394 of 1417
vehicle cells (0.278) and 323 of 1045 vehicle cells inside the wedge (0.309).
`model.eval()` on that checkpoint drops vehicle IoU to 0.002, the batch-norm
gap above, on a fit that was already at the ceiling.

A front camera still cannot see the whole label. On these four frames, 1045 of
1417 vehicle cells and 11312 of 27902 drivable cells lie in the wedge. A
prediction that is perfect inside the wedge and empty outside therefore tops
out at full-grid vehicle IoU 0.737 and drivable IoU 0.405. Backward IPM lands
at 0.789 and 0.442 because it paints the visible region and a little past the
wedge. The view transformer writes every BEV cell, so it can memorize the
vehicles the photo does not contain, and its full-grid IoU is 1. The `.npz`
layout stays as it is.

A one-step smoke that does not download ImageNet weights:

```bash
python train.py --config configs/phase2_debug.yaml --dummy --steps 1 --no-resume
```

Full trainval is one command from the repo root on an Explorer login node.
It only submits jobs. It does not train, cache labels, or import nuScenes
on that node.

```bash
bash scripts/run_phase2_full.sh
```

The script checks that `v1.0-trainval` and the map expansion are under
`/scratch/$USER/nuscenes` (or `NUSCENES_ROOT`), that the conda env exists at
`/scratch/$USER/envs/lss`, that ImageNet weights are already in
`/scratch/$USER/torch`, and that `outputs/slurm` exists. GPU nodes have no
internet, so cache those weights on a CPU compute node first:

```bash
srun --partition=short --nodes=1 --cpus-per-task=2 --mem=8G --time=00:30:00 --pty /bin/bash
module load anaconda3/2024.06
export PYTHONNOUSERSITE=1
export TORCH_HOME=/scratch/$USER/torch
"${CONDA_PREFIX_LSS:-/scratch/$USER/envs/lss}/bin/python" tools/cache_weights.py
```

It then submits:

1. A 16-way CPU array on `short` that writes cached labels, unless
   `lss-bev-cache/v1.0-trainval/manifest.json` is already complete and matches
   this config. A finalize job writes that manifest after every shard succeeds.
2. IPM training (`configs/phase2_front.yaml` → `/scratch/$USER/lss-phase2-ipm`)
   and view-transformer training (`configs/phase2_view.yaml` →
   `/scratch/$USER/lss-phase2-view`) at the same time, after the cache.
3. Three 8-hour chunks per run, chained with `afterany`. A walltime signal
   or an external cancel saves `last.pt` and exits 2, and the next chunk
   resumes. A hard kill leaves the last `save_every` checkpoint, and the
   next chunk still resumes from `last.pt`. A real failure writes `STOP`
   and the later chunks exit instead of resubmitting.
4. A gpu-short val eval for each run. The launcher submits it `afterok` the
   last chunk as a fallback. When a chunk writes `DONE`, it retargets that
   eval onto itself and cancels the spare chunks, so eval does not wait for
   empty walltime slots. A `STOP` file still keeps eval from starting.
5. A final CPU job that rewrites `results/results.md` from the two eval JSON
   files. Each row includes the git commit and the seed stored in the checkpoint.

`bash scripts/status_phase2.sh` prints the queue, the current step, the latest
logged IoU, val IoU once eval has written it, the last log lines, and the age
of `last.pt`. It flags a NaN loss, a `STOP` file, or a chunk whose step never
moved.

A run that already has `DONE` is not trained again. A run that has `STOP`
blocks the launcher until that file is removed. If all three chunks hit the
8 hour wall, run the same command again. The manifest skips the cache, and
training resumes from `last.pt`.

The printed job ids look like this (the numbers come from `sbatch`):

```text
Phase 2 trainval
  batch 16, 35180 steps, lr 2e-4, 6 workers, one H200 per run
  Measured: about 0.2 s/step, about 2 h 07 min (IPM) and 2 h 10 min (view).
  Queuing 3 chained 8-hour jobs per run so a walltime can resume.
  This script only submits jobs. It does not train on this node.

Label cache is not complete. Submitting the cache array.

Submitted:
  cache      12345    array 0-15 on short (at most 8 at a time)
  finalize   12346    afterok:12345
  ipm        12347,12348,12349    configs/phase2_front.yaml -> /scratch/$USER/lss-phase2-ipm
  view       12350,12351,12352    configs/phase2_view.yaml -> /scratch/$USER/lss-phase2-view
  eval-ipm   12353    gpu-short, afterok the last IPM chunk until DONE retargets it
  eval-view  12354    gpu-short, afterok the last view chunk until DONE retargets it
  collect    12355    writes results/results.md after both evals

Monitor:
  bash scripts/status_phase2.sh
  squeue -u $USER
  tail -f outputs/slurm/lss-ipm-12347.out
  tail -f outputs/slurm/lss-view-12350.out
```

Scratch on Explorer is purged. The launcher prints the conda env, the label
cache, and both checkpoint directories, and says those paths are not
permanent. The collect job copies `last.pt`, `best.pt` when it exists, the
config, and the results into `$HOME/lss-results/<run-name>`. A checkpoint
over 512 MiB is skipped with a warning. Set `LSS_RESULTS_DIR` to change the
destination. If a compute node cannot reach `api.wandb.ai`, that job sets
`WANDB_MODE=offline`. Upload those runs from the login node with
`bash scripts/sync_wandb.sh`.

`wandb` is on for those two configs (project `lss-nuscenes`). Run `wandb login`
once on the cluster. The run logs loss, vehicle IoU, drivable IoU, the visible
wedge IoU, learning rate, and a panel of the camera, the ground truth, and
the prediction.

## Training budget

Both full configs use one H200, batch 16, AdamW at `2e-4` with a 500-step
warmup and then cosine decay to `1e-6` over 35,180 steps, weight decay
`0.01`, and 6 dataloader workers. The host
side of the training job is 8 CPUs and 64 GB, so two CPUs stay with the main
process. Workers are persistent, prefetch 2 batches, and pin memory when CUDA
is available. Labels are the cached npz files, so a step should not be waiting
on map rasterization.

The learning rate is not scaled up with the batch. The backbone batch-norm is
frozen, and this is a fine-tune of an ImageNet encoder.

nuScenes trainval has 28,130 train keyframes. At batch 16 that is 1,759 steps
per epoch, and 20 epochs is 35,180 steps (`train.steps`). The chain writes
`DONE` at that step, or when the epoch loop ends if the split is shorter.
On one H200 the full trainval runs measured about 0.2 seconds per step:
about 2 h 07 min for IPM and 2 h 10 min for the view transformer, both inside
one 8-hour job. The two spare chunks cover a slow loader and a walltime
resume. When a chunk writes `DONE`, it cancels those spare chunks and
retargets eval onto itself. Full configs save every 1000 steps. Val is 6,019
keyframes, about 376 steps, and should finish well inside the 2-hour
gpu-short eval job.

Eval uses threshold 0.5 on the full grid as the headline number, plus a sweep
for the best threshold, distance bands 0–20 m, 20–35 m, and 35–50 m, and
day/night/rain from the scene description. Day means the description does not
contain "night". Rain is not exclusive of day or night. Front-camera configs
also report IoU on cells between the left and right image-border rays, in
front of the camera, and within 50 m of the ego (`utils/visibility.py`). The
alignment figure draws those same two borders. That visible-region number is
not the headline. The eval job writes `eval.json` next to `last.pt` and
appends `results/results.md`. The collector then rewrites that table so the
two rows are the IPM run and the view-transformer run, with commit and seed.

Swap `model.backbone` to `efficientnet_b0` for the other ImageNet encoder.
`model.kind` is the only switch between IPM and the view transformer.

## First hour on wandb

Check this about an hour after the first training chunk leaves the queue.
Warmup is 500 steps, so the hour is past warmup either way.

- Loss is finite and the curve bends down. It should not sit flat and it should not be NaN.
- Learning rate warms up over 500 steps to `2e-4`, then cosine-decays to `1e-6` at step 35,180. In the first hour it is still near `2e-4`, because that decay is spread across the whole run.
- Vehicle IoU leaves 0. A few percent by the end of the hour is healthy. It will not be near the final 0.15–0.35 band yet.
- Drivable IoU climbs faster than vehicle IoU.
- Visible vehicle IoU is at least the full-grid vehicle IoU. The wedge is the part the camera can see.
- The prediction panel shows the response in front of the ego (up on the panel). Ego-left in the panel matches the left side of the photo.
- The step counter keeps increasing. A step is a fraction of a second, and the GPU stays busy.

Cancel the chain (`scancel` the job ids from the launcher, or `touch` the checkpoint dir's `STOP` file) if any of these show up:

- Loss is NaN or inf, or `scripts/status_phase2.sh` prints `FLAG`.
- The step does not move across a finished chunk.
- Loss climbs steadily after warmup.
- The panel is mirrored (left-side cars on ego-right) or the blob sits behind the ego while the photo shows the road ahead.
- The log says `Rasterizing on the fly` or `BEV cache miss`. The cache did not land, and the run will be map-bound.
- `STOP` appeared and you did not create it. That chunk failed; later chunks will exit on purpose.

## What a healthy run looks like

On full trainval, a single front camera usually lands roughly in these ranges
after the 20 epoch budget. They are a sanity band, not a target to tune against.

| | vehicle IoU @ 0.5 | drivable IoU @ 0.5 |
| --- | --- | --- |
| overall | about 0.15–0.35 | about 0.35–0.60 |
| 0–20 m | higher than the 35–50 m band | higher than the far band |
| night, rain | below the day number | below the day number |

The best-threshold IoU should be a bit above the 0.5 number, not double it.
0–20 m should beat 35–50 m. The far corners of the square grid are beyond 50 m
radially and are left out of every band.

## Red flags

A left-right mirror (cars from the left side of the photo show up on ego-right)
is an image-u versus ego-y sign error. IPM gets that from the extrinsic. The
view transformer gets it from the width flip. If both models mirror the same
way, the labels are in the wrong frame. If only IPM mirrors, the ray math is
wrong. If only the view transformer mirrors, the flip is wrong.

A 90° rotation, or a blob that sits behind the ego while the photo shows the
road ahead, is an x/y swap or a missed ego-from-global. Open
`outputs/align/alignment.png`. The cyan wedge has to point up the page, over
the green drivable area that matches the photo.

Vehicle IoU stuck near 0.28 on a four-sample overfit that uses
`model.ipm: forward` is the stride-8 ray footprint, not a mirrored grid.
Backward IPM on the same four samples reaches visible vehicle IoU about 0.99.
The view transformer clearing 0.8 is the check that the labels can be fit. Vehicle IoU stuck near 0
while the loss falls usually means the head is predicting the empty class
everywhere, or the cache was built with a different visibility floor than the
run. A NaN loss is a learning rate or `pos_weight`
problem; the default vehicle `pos_weight` is 5. Train IoU high and val IoU
exactly 0 is a split or cache mix-up, not a hard val set. Drivable IoU under
0.1 after a full run means the map polygons never landed in the ego frame.
