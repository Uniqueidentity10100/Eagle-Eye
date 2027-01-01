# Phase 4: reference run, then ablations

Phase 3 scored vehicle IoU 0.2650 and drivable IoU 0.5258 on trainval val.
The paper reports 0.3207 and 0.7294. Labels and geometry both change in
Phase 4, so the first run is a reference run: the Phase 3 setup retrained
on cell-center labels with fp32 geometry. Every later ablation is compared
with that reference, not with 0.2650.

The reference finished on Explorer at `b49a1dc`: vehicle 0.2664, drivable
0.5228, visible 0.2742 / 0.5782. Drivable by distance: 0.7650 / 0.6102 /
0.4271 (0-20 / 20-35 / 35-50 m). vs Phase 3 rescored on the same labels
(0.2631 / 0.5208), the reference is +0.003 vehicle / +0.002 drivable,
within single-seed noise, so the label and fp32 fixes were correctness
fixes, not accuracy changes. Speed: Phase 3 trained at ~1.1 s/step
(~10.7 h); Phase 4 at ~0.24 s/step (~2.4 h), ~4.5x, by moving per-step
logging (CPU visibility mask, GPU-CPU syncs) off the training loop; the
model math is unchanged. The throughput job measured 3.37 -> 0.196 s/step
(17x), but its "before" doesn't match the real Phase 3 run, so quote ~4.5x
as the real-world number.

Phase 2/3 IoU is measured against labels with a half-cell rasterization offset, fixed from Phase 4.

At 1.1 s/step, 35,180 steps is 38,698 s, about 10.75 h, and needs five
8-hour slots. EfficientNet and a larger image can run slower; measure one
debug step before quoting a new rate. The cell-center cache is a 16-shard
CPU array, 8 shards at a time, 2 h per shard, then a 30 min finalize.
Val eval is one gpu-short job, 2 h cap. The loader profile is one gpu-short
job, 1 h cap. The training-step profile is one gpu-short job, 1 h cap.

## What the code says about the drivable gap

The paper drivable score is 0.7294. Phase 3 scored 0.5258, and visible
drivable is 0.5812. Label convention and bf16 geometry do not explain that
gap: on trainval, round versus cell-center drivable masks agree at IoU
0.950835, and the mini IoU move from either check was under 0.01.

Three facts in this repo do bear on drivable:

- Depth bins stop at 45 m while the grid goes to 50 m. On 81 mini val
  samples at 224×480, drivable cells beyond 45 m are covered at 0.184, and
  overall drivable coverage is 0.597. The paper uses the same 45 m far
  bound, so this shared cutoff does not by itself explain a 0.20 gap to
  the paper. It does cap how much of the far road the splat can write.
- `models/bev_head.py` is two 3×3 `conv_gn_relu` layers and a 1×1
  classifier. The receptive field is 5×5 cells, 2.5 m. Uncovered road
  farther than that from a splat hit stays a decoder guess.
- The camera encoder in `models/encoder.py` is stride 8. At 224×480 the
  feature map is 28×60. The paper backbone is EfficientNet-B0.

A 128×352 run matches the paper image size. On the 4 overfit mini samples
that size covers 0.459 of vehicle cells and 0.469 of drivable cells,
against 0.537 and 0.558 at 224×480. Dropping resolution is a paper-match
check. The coverage numbers say it is a weaker place to look for the
drivable gap.

## Order

1. Reference. `configs/phase4_lss.yaml`. Done. Seed 42, ResNet-18,
   224×480, depth 1–45 m (44 bins of 1 m), six cameras, cell-center
   labels, fp32 geometry.
2. Seed noise. `configs/phase4_lss_seed43.yaml` and
   `configs/phase4_lss_seed44.yaml`. Everything else matches the
   reference, including labels, fp32 geometry, batch 16, 8 workers, and
   `log_every` 50. Checkpoint dirs are `lss-phase4-seed43` and
   `lss-phase4-seed44`. Rows are `phase4-lss-resnet18 seed43` and
   `phase4-lss-resnet18 seed44`. After they finish:

```bash
"${CONDA_PREFIX_LSS:-/scratch/$USER/envs/lss}/bin/python" tools/summarize_phase4_seeds.py
```

   An ablation counts as real only if its vehicle and/or drivable IoU
   differs from the 3-seed mean by more than 2 times the seed standard
   deviation. Do not invent seed 43 or 44 scores before those runs finish.
3. EfficientNet-B0, `configs/phase4_efficientnet.yaml`. The encoder
   already builds `efficientnet_b0`. Pretrained weights are
   `$TORCH_HOME/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth`.
4. Depth 4–45 m, `configs/phase4_depth_4_45.yaml`. 41 bins of 1 m.
5. Depth 1–60 m, `configs/phase4_depth_1_60.yaml`. 59 bins of 1 m. The
   grid edge is 50 m and the corners are about 70 m.
6. Image 128×352, `configs/phase4_image_128x352.yaml`. The dataset
   resizes to `data.image_size`, and the frustum uses that batch height
   and width. Labels are BEV maps, so the existing cell-center cache is
   reused. No image-sized tensor is stored in that cache.
7. Cameras last. Dropping cameras measures dependence. It does not close
   the gap to a six-camera paper score.

This machine has no H200, so ablation memory and s/step are not measured
here. Parameter counts and frustum-point counts printed by the memory
tool are estimates. Peak allocated, peak reserved, s/step, and the fit
line come from the gpu-short job:

```bash
sbatch scripts/check_phase4_ablation_memory.sbatch
```

If the reference still trails the paper on drivable after labels and fp32
geometry, the next code-supported check is the 5-cell BEV head, then the
backbone. Camera drop stays last.

## Launch

The login-node launcher submits the cell-center cache array when the
manifest is incomplete, then the reference chain:

```bash
git checkout phase-4
bash scripts/run_phase4_full.sh
```

Seeds and ablations, any subset, independent chains:

```bash
bash scripts/run_phase4_ablations.sh all
bash scripts/run_phase4_ablations.sh seed43 seed44 a b c d
```

Default is 2 chunks per chain. A Phase 4 run is about 2.4 h, so two 8 h
slots are enough. `CHUNKS=5` or `--chunks 5` is still available for a long
run. Explorer QoS: gpu MaxSubmitPU 8 and MaxJobsPU 4; gpu-short
MaxSubmitPU 8 and MaxJobsPU 2; short MaxJobsPU 50 and no submit limit.
The launcher counts `squeue -h -u $USER -p gpu` and `-p gpu-short`. It
skips a run if gpu jobs + CHUNKS would exceed 8, or gpu-short jobs + 1
eval would exceed 8. Collect and cache stay on short and do not count.
A failed sbatch cancels that run's jobs from this invocation. The end of
the log lists submitted runs, skipped runs, and the resubmit command.

Do not overwrite `/scratch/$USER/lss-bev-cache`.

Phase 3 rescore, after that cache is complete:

```bash
bash scripts/run_phase3_rescore.sh
```

## Loader profile

The gpu-short loader job used an H200 node, 8 CPUs, `configs/phase3_lss.yaml`,
and batch 16:

- decode: full 0.1048 s/sample, reduced 0.0425 s/sample
- loader sec/batch: 1.986 (0 workers), 0.559 (2), 0.365 (4), 0.287 (6), 0.195 (8)
- host-to-device with 6 workers: pinned 0.2286 s/batch, unpinned 0.2175 s/batch

Phase 3 training ran at about 1.1 s/step with 6 workers. The loader at
0.287 s/batch is therefore not the main bottleneck: about 0.8 s/step is
spent in the training step itself. Pinned memory was slightly slower than
unpinned on that measurement, so `pin_memory` stays as it is: on when CUDA
is visible.

Phase 4 now defaults to 8 workers. `scripts/run_phase4_full.sh` submits
`scripts/train_phase3.sbatch` with `--cpus-per-task=16`, which overrides
the Phase 3 file's 8 CPUs. Phase 3 configs and launchers stay at 6 workers
and 8 CPUs.

Reduced JPEG decode stays off. On 2 mini val samples at 224×480, full
versus reduced decode differed by mean absolute pixel value 0.003688 in
`[0, 1]` and max 0.215686. Intrinsics matched (max abs 0), because the
scale still uses the original 900×1600 sensor size. Set
`data.jpeg_decode: reduced` only for a later ablation.

A local preview on this Mac, mini train, 32 cached samples, batch 8,
224×480, no CUDA: full decode 0.0453 s/sample, reduced JPEG decode
0.0374 s/sample; steady-state batch time 0.43 s at 0 workers, 0.29 s at
2, and 0.60 s at 4. Four workers were slower than two on that machine.

## Training-step profile

The loader is not the 0.8 s. The next measurement is one training step
with batches already on the host:

```bash
sbatch scripts/profile_train_step.sbatch
```

Explorer H200, `phase4_lss.yaml`, batch 16, preloaded: candidate step
times 49-56 ms (index_add 53.9, cache_frustum_grid 48.9, fused_lift 49.1,
channels_last 55.7), compile 27.9, cumsum 329, sort_scatter 196.
Training ran at about 1100 ms/step, so the GPU step is about 5% of it.
The bottleneck is per-step host work in `utils/visibility.py` and the
`float()` syncs in `train.py`, plus the loader (0.29 s/batch at 6
workers, 0.20 at 8). Cumsum and sort_scatter are dropped.

The job uses `configs/phase4_lss.yaml` when the cell-center cache is
complete, otherwise `configs/phase3_lss.yaml`, and prints which one.
It does not write checkpoints. Expect stage times for encoder, lift,
frustum, splat, BEV head, loss, backward, and optimizer; torch.profiler
tables; nvidia-smi utilization; and
`max_memory_allocated` / `max_memory_reserved`. A local CPU smoke is:

```bash
/opt/anaconda3/bin/python tools/profile_train_step.py --dummy --device cpu --tiny --batch-size 1 --image-size 32 64
```

The step profile found the host work, not the GPU kernels. After that
measurement the default loop keeps the loss on device, logs the interval
mean every `train.log_every` steps, and builds the visible mask on GPU.
A sticky device flag records a non-finite loss and is checked at log
time and before a checkpoint save. wandb image logging still copies a
camera, the target, and the logits to host every `log_images_every`
steps. Default splat stays `scatter_add`.

## Speedup candidates

These are estimates pending the GPU profile. None of them is on in
`configs/phase4_lss.yaml`. Each candidate is checked against the default
forward on a fixed batch.

1. Move visible-mask and IoU logging off the per-step critical path, or
   compute the mask on GPU. Expected gain: high if the mask is a large
   share of the 0.8 s. Risk: low for the training math; the logged
   visible IoU has to stay the same.
2. Cumsum splat, the Lift-Splat-Shoot prefix sum. Expected gain: medium
   if `scatter_add` shows up in the profile. Risk: medium; addition order
   changes, so the test uses a tolerance. On CPU the outputs matched
   scatter_add within 1e-4.
3. `index_add` or sort-then-`scatter_add`. Expected gain: low to medium.
   Risk: low. CPU outputs matched exactly or within 1e-4.
4. Cache the feature-pixel grid. Expected gain: small. Crop augmentation
   changes `fx`, `fy`, `cx`, `cy` every sample, and ego pose changes the
   extrinsics, so the unprojected frustum cannot be cached as a constant.
   Depth bins are already a buffer.
5. Fuse the two 1×1 lift convolutions. Expected gain: small. Risk: low.
   CPU max abs difference was about 2e-6.
6. `channels_last`. Expected gain: medium on Tensor Core convolutions.
   Risk: medium; CPU logits moved by about 2e-3 on a tiny net.
7. `torch.compile` on torch 2.5.1. Expected gain: unknown until the GPU
   profile. Risk: high. The first step includes compile time. Geometry
   turns autocast off, and `scatter_add` can graph-break. On this Mac the
   inductor backend failed to compile C++ (`algorithm` header not found).
   The unit test uses `backend="eager"`. Cluster compile still needs the
   gpu-short job.

The Phase 4 reference math stays scatter_add, a fresh pixel grid, and
eager convolutions. Host-side logging is cheaper: loss stays on device,
metrics run every `train.log_every` steps, and the visible mask is
vectorized on GPU. Those changes do not alter the loss or the optimizer.
Measure end-to-end s/step with:

```bash
sbatch scripts/throughput_phase4.sbatch
```
