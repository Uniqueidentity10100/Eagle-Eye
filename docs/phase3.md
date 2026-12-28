# Phase 3: six-camera Lift-Splat-Shoot

Phase 3 is the full surround model. It sees all six cameras, writes the same
200×200 vehicle and drivable grid, and uses the same labels as Phase 2. The
number to beat is the Phase 2 IPM visible vehicle IoU of 0.288 and the
front-only full-grid scores in `results/results.md`.

## How it works

Each camera image goes through the same ResNet-18 encoder used by the Phase 2
baselines. Backbone batch-norm stays frozen on the ImageNet statistics. A lift
head predicts a depth distribution and a context vector at every stride-8
pixel, then multiplies them so each pixel becomes a ray. The splat unprojects
that ray with the camera intrinsics, maps it into the lidar-keyframe ego with
the extrinsic, and sums features into BEV cells. The GroupNorm decoder emits
the two logit channels.

Phase 1 configs still build the tiny untrained CNN when `model.backbone` is
absent. `configs/phase3_lss.yaml` sets `model.kind: lss` and
`model.backbone: resnet18`.

Full-grid IoU is the headline. Visible-region IoU is the union of the six
camera ground wedges, out to 50 m. A cell counts as visible when any surround
camera sees that ground point.

## Debug run: verify eval-release on real SLURM

The unit tests stub `scontrol`. This debug chain checks the same path on
Explorer. Chunk 1 trains 20 steps and writes `DONE`. Chunks 2 and 3 are spare
walltime slots. The finishing chunk must cancel those spares and point eval at
itself.

Cache ImageNet weights first if they are not already in `/scratch/$USER/torch`.
GPU nodes have no internet. Do this on a CPU compute node:

```bash
srun --partition=short --nodes=1 --cpus-per-task=2 --mem=8G --time=00:30:00 --pty /bin/bash
module load anaconda3/2024.06
export PYTHONNOUSERSITE=1
export TORCH_HOME=/scratch/$USER/torch
"${CONDA_PREFIX_LSS:-/scratch/$USER/envs/lss}/bin/python" tools/cache_weights.py
```

From the repo root on the login node:

```bash
git checkout phase-3
git rev-parse HEAD
bash scripts/run_phase3_debug.sh
```

The launcher prints three chunk ids and one eval id, and writes them to
`outputs/slurm/phase3-debug-jobs.txt`. Watch the first chunk:

```bash
tail -f outputs/slurm/lss-phase3-debug-<chunk1>.out
```

When that log says it reached the step count, print the real SLURM state:

```bash
bash scripts/report_phase3_release.sh
```

That command runs `sacct` for the spare chunks and prints the eval start time.
Expect:

- the chunk that wrote `DONE` is `COMPLETED`
- the later spare chunks are `CANCELLED`, not `COMPLETED` after an empty slot
- eval `Start` is shortly after that `DONE` chunk `End`
- eval is not left `PENDING` on the last spare

If a spare chunk is still `PENDING` or later `COMPLETED`, eval-release did not
fire. Do not start the full trainval chain until this check passes.

Clear the debug markers before a second debug submit:

```bash
rm -f /scratch/$USER/lss-phase3-debug/STOP /scratch/$USER/lss-phase3-debug/DONE
```

## Overfit

```bash
bash scripts/run_phase3_overfit.sh
```

The job prints frustum coverage for the 4 mini samples, trains 2000 steps, and
scores those samples. `configs/phase3_overfit.yaml` uses 128×352. On that
size the 4 samples cover 0.459 of vehicle cells and 0.469 of drivable cells.
The trained Phase 3 model uses `configs/phase3_lss.yaml` at 224×480. The same
4 samples then cover 0.537 and 0.558. The decoder can still fill neighboring
cells, which is why the overfit IoU is high.

The overfit config reads `v1.0-mini`. The Phase 2 cache is `v1.0-trainval`.
Those directories are separate, so a mini token can miss even when the same
token exists in the trainval cache. The warning names only the first miss and
repeats every epoch because the loader is rebuilt.

## Full trainval

```bash
bash scripts/run_phase3_full.sh
```

The launcher calls the bash-only `scripts/check_pretrained_weights.sh` before
any `sbatch`, then `tools/check_label_cache.py`. It reuses the Phase 2
trainval label cache. A complete manifest means every trainval sample hits
that cache. Training is five 8-hour chunks, then
gpu-short eval, then a collector that appends the Phase 3 row to
`results/results.md` and leaves the other rows in place. The finished
Phase 3 run used three chunks and needed all of them after two cancels.

The budget matches Phase 2: batch 16, 35,180 steps, 20 epochs, seed 42, one
H200. Each step encodes six cameras. The finished run took about 1.1 s/step, so
five 8-hour chunks cover the budget and leave room if the cluster cancels a job.

Resume reads step, epoch, batch, optimizer, schedule, and RNG from `last.pt`
only. `progress.json` is the per-step status file and can be ahead of the
checkpoint. `save_every` is 1000. At about 1 s/step that bounds a hard kill
to about 17 minutes of redo. Each save is about 9 MB.

An external cancel is a resume. The chunk script keeps the shell alive so
`train.py` can save `last.pt` and exit 2. A hard kill still leaves the last
`save_every` checkpoint, and the next `afterany` chunk resumes from that
file. Cancel does not write `STOP`. If an older chunk already wrote `STOP`
after a cancel, remove that file before the next chunk can train.
