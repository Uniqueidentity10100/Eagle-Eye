# Phase 4: reference run, then ablations

Phase 3 scored vehicle IoU 0.2650 and drivable IoU 0.5258 on trainval val.
The paper reports 0.3207 and 0.7294. Labels and geometry both change in
Phase 4, so the first run is a reference run: the Phase 3 setup retrained
on cell-center labels with fp32 geometry. Every later ablation is compared
with that reference, not with 0.2650.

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

1. Reference. `configs/phase4_lss.yaml`. ResNet-18, 224×480, depth 1–45 m,
   six cameras, cell-center labels, fp32 geometry. About 10.75 h, five
   8-hour slots. Cache first if the cell-center manifest is incomplete:
   16 shards, about 4 h wall if 8 run at a time, plus finalize.
2. After the cache exists, rescore the Phase 3 checkpoint on the new
   labels with `bash scripts/run_phase3_rescore.sh`. One gpu-short eval,
   2 h cap, then a CPU collect. This is not a training run. The row name
   is `phase3-lss-resnet18 rescored, cell-center labels`.
3. EfficientNet-B0, everything else equal to the reference. About 10.75 h
   at the Phase 3 step time, or longer if a debug step is slower. Five
   8-hour slots. The paper uses this backbone. This is the first
   architecture change against both the vehicle gap and the drivable gap.
4. Depth 4–45 m, the paper range, on the reference backbone. About 10.75 h.
   41 bins instead of 44. This removes the 1–4 m bins. It does not add
   coverage past 45 m.
5. Resolution. A 128×352 run tests the paper size. About 10.75 h at the
   Phase 3 rate; decode should be cheaper, so measure the step. A larger
   image is worth a run only if the loader profile shows the step is not
   already waiting on decode.
6. Cameras last. Dropping cameras measures dependence. It does not close
   the gap to a six-camera paper score. A front-only run should be shorter
   than 10.75 h.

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

The job uses `configs/phase4_lss.yaml` when the cell-center cache is
complete, otherwise `configs/phase3_lss.yaml`, and prints which one.
It does not write checkpoints. Expect stage times for encoder, lift,
frustum, splat, BEV head, loss, backward, and optimizer; torch.profiler
tables; nvidia-smi utilization; and
`max_memory_allocated` / `max_memory_reserved`. A local CPU smoke is:

```bash
/opt/anaconda3/bin/python tools/profile_train_step.py --dummy --device cpu --tiny --batch-size 1 --image-size 32 64
```

Static scan of the training path, before the GPU numbers:

- `train.py` calls `float(loss)` and `float(scores[...])` every step. Those
  are `.item()` syncs.
- `torch.isfinite(loss)` is a host bool and syncs.
- `utils/visibility.py` builds the visible-region mask on the CPU every
  step: `.cpu().numpy()`, a Python loop over cameras, and `numpy.linalg.inv`.
  For six cameras and batch 16 that is 96 host masks.
- wandb image logging copies a camera, the target, and the logits to host
  every `log_images_every` steps.
- Default splat uses `scatter_add` on device. The opt-in cumsum and
  sort-scatter paths `argsort` on the same device as the ranks.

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

Do not change the Phase 4 reference math until that profile is back.
