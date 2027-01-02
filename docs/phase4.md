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
- The reference encoder is truncated, not the full ImageNet trunk.
  `_resnet18_stride8` keeps conv1, bn1, relu, maxpool, layer1, and
  layer2. Per-stage parameter counts: conv1 9,408, bn1 128, layer1
  147,968, layer2 525,568. Body 683,072 plus projection 8,256 is
  691,328. Full ResNet-18 is 11,689,512. `_efficientnet_stride8` keeps
  `features[0]`–`features[3]`: 928, 1,448, 16,714, 46,640. Body 65,730
  plus projection 2,624 is 68,354. Full EfficientNet-B0 is 5,288,548.
  The cancelled truncated B0 LSS model had 149,488 parameters. The
  reference LSS model has 772,462. The paper runs EfficientNet-B0 to
  stride 32, then upsamples and concatenates with the stride-16 map.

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

   Seeds 43 and 44 finished at `8412303719f4`: vehicle 0.2637 / 0.2652,
   drivable 0.5185 / 0.5193. The 3-seed mean is vehicle 0.2651 (std
   0.0014, 2*std 0.0027) and drivable 0.5202 (std 0.0023, 2*std 0.0046).
   An ablation counts as real only if its vehicle and/or drivable IoU
   differs from that mean by more than 2 times the seed standard
   deviation. Full seed summary:

```
Phase 4 seed summary over seeds 42, 43, and 44
metric                     mean        std      2*std
vehicle@0.5              0.2651     0.0014     0.0027
drivable@0.5             0.5202     0.0023     0.0046
vehicle_visible          0.2728     0.0015     0.0029
drivable_visible         0.5758     0.0021     0.0041
vehicle_best             0.2717     0.0023     0.0046
drivable_best            0.5445     0.0016     0.0031
vehicle_0_20             0.4083     0.0051     0.0103
vehicle_20_35            0.2575     0.0015     0.0030
vehicle_35_50            0.1437     0.0025     0.0050
vehicle_day              0.2668     0.0015     0.0029
vehicle_night            0.2183     0.0017     0.0034
vehicle_rain             0.2598     0.0023     0.0047
drivable_day             0.5213     0.0024     0.0048
drivable_night           0.5002     0.0017     0.0034
drivable_rain            0.5133     0.0046     0.0093
An ablation counts as real only if its vehicle and/or drivable IoU differs from the 3-seed mean by more than 2 times the seed standard deviation.
vehicle IoU is real if |ablation - 0.2651| > 0.0027
drivable IoU is real if |ablation - 0.5202| > 0.0046
```
3. Deep encoders, one change each versus the reference. Ablation a, the
   truncated EfficientNet-B0 in `configs/phase4_efficientnet.yaml`, was
   cancelled: a truncated B0 versus a truncated ResNet-18 does not test
   the paper backbone.
   - a1, `configs/phase4_resnet18_deep.yaml`, backbone `resnet18_deep`.
     Full ResNet-18 through layer4. The neck upsamples layer4 to layer3
     and concatenates, fuses, upsamples that to layer2 and concatenates,
     fuses, and projects to 64 channels. Splat grid and depth bins stay
     the reference values. Checkpoint dir
     `/scratch/$USER/lss-phase4-resnet18-deep`.
   - a2, `configs/phase4_efficientnet_deep.yaml`, backbone
     `efficientnet_b0_deep`. Full EfficientNet-B0 through `features[8]`.
     Paper concat: upsample `features[8]` (1280 channels, stride 32) and
     concatenate with `features[5]` (112 channels, last stride-16 map).
     That concat is still coarser than stride 8, so the neck then
     upsamples and concatenates with `features[3]` (40 channels, stride
     8) and projects to 64. Checkpoint dir
     `/scratch/$USER/lss-phase4-efficientnet-b0-deep`.
   Both reuse the cached ImageNet files. Backbone BatchNorm on layer3,
   layer4, and the later EfficientNet stages is frozen by the same
   `_freeze_batchnorm` walk: eval mode, affine scale and bias not
   trained. The neck and the BEV decoder use GroupNorm.
   Local parameter counts from the built models: a1 LSS 13,478,510,
   a2 LSS 5,579,722. fp32 weight storage estimate: 53,914,040 bytes
   and 22,318,888 bytes. Those byte counts are not H200 peak memory.
4. Depth 4–45 m, `configs/phase4_depth_4_45.yaml`. 41 bins of 1 m.
5. Depth 1–60 m, `configs/phase4_depth_1_60.yaml`. 59 bins of 1 m. The
   grid edge is 50 m and the corners are about 70 m.
6. Image 128×352, `configs/phase4_image_128x352.yaml`. The dataset
   resizes to `data.image_size`, and the frustum uses that batch height
   and width. Labels are BEV maps, so the existing cell-center cache is
   reused. No image-sized tensor is stored in that cache.
7. Cameras last. Dropping cameras measures dependence. It does not close
   the gap to a six-camera paper score.
8. Combined runs, after the seed summary. a2 scored vehicle 0.3185 and
   drivable 0.6427. Depth 1-60 m scored 0.2665 and 0.5575. a1, b, and d
   are still running; do not invent those scores.
   - e, `configs/phase4_efficientnet_deep_depth_1_60.yaml`:
     `efficientnet_b0_deep` and depth 1-60 m together. Image size stays
     224×480. Checkpoint dir
     `lss-phase4-efficientnet-b0-deep-depth-1-60` under `LSS_RUNS_ROOT`.
   - f, `configs/phase4_efficientnet_deep_paper.yaml`: the paper
     comparison. It changes backbone, image size, and depth together on
     purpose: `efficientnet_b0_deep`, 128×352, depth 4-45 m. Checkpoint
     dir `lss-phase4-efficientnet-b0-deep-paper` under `LSS_RUNS_ROOT`.
     Label filters stay this repo's: categories car, truck, bus, trailer,
     construction, and `min_visibility` 2 (`data/targets.py`).

The truncated encoder was the main cause of the gap to the paper. a2
gains +0.053 vehicle and +0.123 drivable versus the 3-seed mean. The
paper's reported scores are 32.07 and 72.94. Depth 60 m gains +0.037
drivable and about +0.010 far-vehicle IoU, and +0.001 overall vehicle
IoU, which is noise. Remaining paper differences: 224×480 versus
128×352, depth 1-45 versus 4-45, and the label filters above.

H200 memory check, measured by the user, batch 16: peak allocated
reference 8.1 GB, a 12.1 GB, b 7.7 GB, c 10.1 GB, d 3.4 GB. GPU s/step
0.046 / 0.067 / 0.044 / 0.055 / 0.023, all far below the ~0.2 s loader
time. All five fitted. This machine has no H200, so a1 and a2 memory is
not measured here. Parameter counts printed by the memory tool are
estimates. Peak allocated, peak reserved, s/step, and the fit line for
a1 and a2 come from:

```bash
sbatch scripts/check_phase4_deep_memory.sbatch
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

Seeds and ablations, any subset, independent chains. `LSS_RUNS_ROOT`
defaults to `/scratch/$USER`. While scratch rejects new directories,
point new runs at home:

```bash
bash scripts/run_phase4_ablations.sh all
LSS_RUNS_ROOT=$HOME/lss-runs bash scripts/run_phase4_ablations.sh e
```

a1, b, and d are already running and writing to `~/lss-runs`. Two gpu
submit slots were free, and e uses 2 slots at CHUNKS=2. Launch f when
two more gpu submit slots are free, or launch both if four slots are
free:

```bash
LSS_RUNS_ROOT=$HOME/lss-runs bash scripts/run_phase4_ablations.sh e f
```

Host memory: training chunks still request `--mem=64G`. Reported MaxRSS
for this morning's runs was seed43 61.8 GB, seed44 34.4 GB, a2 33.4 GB,
c 33.5 GB. MaxRSS over-counts shared pages. Future chunks log the cgroup
peak (`memory.peak`, else `memory.max_usage_in_bytes`) at the end of
`scripts/train_phase3.sbatch`. The loader now builds a compact sample
index in the main process so workers do not keep the NuScenes object.
Do not drop `--mem` to 48G until a logged cgroup peak is comfortably
under 48G. Trainval fixed-batch check, on a compute node after the
cache is present:

```bash
/scratch/$USER/envs/lss/bin/python tools/check_compact_index.py --config configs/phase4_lss.yaml --root /scratch/$USER/nuscenes --cache-dir /scratch/$USER/lss-bev-cache-cell --split val --index 0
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
