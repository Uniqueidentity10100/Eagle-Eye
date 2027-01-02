# Eagle-Eye: Multi-Camera BEV Perception (Lift-Splat-Shoot)

## Your role
Act as a senior AI / computer vision engineer with deep expertise in autonomous-driving perception, 3D geometry, PyTorch, and HPC training pipelines. You build this project on my behalf: complete, working, production-quality code, not snippets. After each major component, add a short "how it works" note (3–5 lines) so I can explain the design confidently.

This is a personal research project. Keep all code, docs, and commit messages framed that way.

## Project
Multi-camera Bird's-Eye-View (BEV) perception on nuScenes, implementing Lift-Splat-Shoot in PyTorch.
- Input: 6 surround camera images
- Output: 200x200 BEV grid, 0.5 m cells, -50 m to +50 m around ego (vehicle + drivable area)
- Metric: IoU (full-grid is the headline; visible-region IoU reported alongside)

### Phases
1. Setup + data sanity check: DONE
2. Front-camera baselines (backward IPM, MLP view transformer): DONE. Full trainval on Explorer, commit `45c959ab1e7a`, seed 42, eval on `v1.0-trainval/val` (6019 samples).
3. Full 6-camera LSS model: DONE. Full trainval on Explorer, 35,180 steps, seed 42, eval on `v1.0-trainval/val` (6019 samples).
4. Ablations (cameras, backbone, resolution). Branch `phase-4` starts from `phase-3` at `a8b0fbe`. Phase 4 reference DONE on Explorer at `b49a1dc`: one chunk (13107975), 35,180 steps in 2h22m.
5. Temporal fusion (warp past BEV features with ego-motion)
6. Failure mining (night/rain/crowded, distance bands)
7. ONNX / TensorRT FP16 + INT8 optimization
8. Demo video (6 cameras + live BEV) and README

## Repo
- GitHub: https://github.com/Uniqueidentity10100/Eagle-Eye
- Object format: SHA-1 (40-char hashes). On Explorer, `git rev-parse --show-object-format` prints `sha1`.
- Working branch: `phase-4` (from `phase-3` at `a8b0fbe`). `phase-3` is the finished Phase 3 commit. `phase-3-docs` holds the annotated Phase 3 walkthrough. Do not rewrite `phase-3` or `main`.
- Every result row must record git commit, config, and seed.

## Conventions (do not break)
- Stored BEV grid (`.npz` labels): row increases with ego forward, column increases with ego left. A point 10 m forward, 5 m left = row 120, column 110. A unit test enforces this.
- Phase 4 labels and point binning use one rule: cell `i` covers `[min + i * res, min + (i + 1) * res)`, and the pixel center is at `i + 0.5`. Phase 2 and Phase 3 caches rounded polygon vertices and stay on `/scratch/$USER/lss-bev-cache` with `labels.raster: round`.
- Display only: all viewers (wandb, tools/visualize.py, tools/visualize_alignment.py) flip so forward is up and ego-left is on the left. Never flip the stored labels.
- Labels verified on real v1.0-mini frames: image-left vehicles at ego-left; drivable mask matches nuScenes ego-aligned map at IoU 0.88–0.91.

## Key decisions and why
- Backbone BatchNorm frozen (eval mode, ImageNet stats, affine not trained); decoder uses GroupNorm. Reason: batch size 2 made BN stats noisy and eval IoU collapsed (IPM 0.002 eval vs 0.277 train).
- `model.ipm: backward` is the default: each BEV cell on z=0 is projected into the camera and sampled with `F.grid_sample`. Forward splat kept as a config option. Reason: forward splat reached only 54 of 1045 visible vehicle cells; backward reaches all 1045 (visible vehicle IoU 0.31 -> 0.994 in overfit).
- LR: 500-step warmup to 2e-4, cosine decay to 1e-6 at step 35,180 (20 epochs, batch 16, 1,759 steps/epoch on 28,130 train keyframes).
- Loss: BCE with pos_weight for vehicles + BCE for drivable area.
- Front-only models cannot see most of the grid: on the overfit set, a perfect-in-wedge prediction caps full-grid vehicle IoU at ~0.737. Report visible-region IoU to show true quality.

## Overfit results (4 mini samples, 2000 steps, threshold 0.5)
| Model | vehicle | drivable | vehicle (visible) | drivable (visible) |
|---|---|---|---|---|
| Backward IPM | 0.7885 | 0.4416 | 0.9943 | 0.9884 |
| View transformer | 1.0000 | 1.0000 | 1.0000 | 1.0000 (memorization, expected) |
| Phase 3 LSS | 0.96–1.00 | 0.90–0.93 | 0.97–1.00 | 0.95 |

Phase 3 overfit: 4 mini samples, 2000 steps, loss 1.43 → 0.05–0.07. Debug chain verified eval-release on real SLURM: spare chunks cancelled in the same second chunk 1 finished, and eval was retargeted.

Image size: `configs/phase3_overfit.yaml` and `configs/phase3_debug.yaml` use 128×352. The trained model, `configs/phase3_lss.yaml`, uses 224×480. The coverage numbers first recorded here were the overfit size.

Frustum coverage on those 4 overfit samples at 128×352, d_bound 1–45 m, grid ±50 m: mean vehicle 0.459, mean drivable 0.469. Per sample vehicle / drivable: 0.373/0.463, 0.436/0.477, 0.506/0.478, 0.519/0.458. The same 4 samples at the Phase 3 train size 224×480: mean vehicle 0.537, mean drivable 0.558. Per sample: 0.439/0.548, 0.509/0.564, 0.605/0.572, 0.595/0.548. On 81 mini val samples at 224×480: vehicle 0.696, drivable 0.597; drivable cells beyond 45 m are covered at 0.184. The decoder still fills many uncovered cells on the overfit set, which is why IoU is high despite the coverage gap.

ResNet-18 in Phase 3 is BN-frozen and weights-trained, same as Phase 2. Conv weights require grad; BatchNorm stays in eval mode and its affine parameters are not trained.

Mini overfit cache: token `39586f9d59004284a7114a68825e8eec` is mini-train sample 1 of the 4 overfit frames. The cache path includes the version, so `v1.0-mini/train/<token>.npz` is a different file from `v1.0-trainval/train/<token>.npz`. The warning prints only the first miss, and the loader is rebuilt every epoch, so the same token repeats. A complete trainval cache does not satisfy a mini config. Phase 3 trainval uses `v1.0-trainval` and the same label spec as Phase 2; `check_label_cache.py` refuses to launch unless that manifest is complete, so a passing check means every trainval sample hits the cache.

## Phase 3 trainval results (seed 42, v1.0-trainval/val, 6019 samples)
The results row records `11aa216`, the commit at launch. Steps 4000-35180 ran on `a8b0fbe` (resume plumbing only; training math unchanged). No git pull on the cluster between launches.

| run | vehicle@0.5 | drivable@0.5 | vehicle_visible | drivable_visible | vehicle_best | drivable_best | veh 0-20 | veh 20-35 | veh 35-50 | veh day | veh night | veh rain | drv day | drv night | drv rain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phase3-lss-resnet18 | 0.2650 | 0.5258 | 0.2724 | 0.5812 | 0.2751@0.60 | 0.5462@0.30 | 0.4107 | 0.2564 | 0.1467 | 0.2665 | 0.2205 | 0.2629 | 0.5276 | 0.4949 | 0.5176 |

Phase 2/3 IoU is measured against labels with a half-cell rasterization offset, fixed from Phase 4.

LSS paper (Philion and Fidler, ECCV 2020): vehicle IoU 32.07, drivable 72.94. Settings: EfficientNet-B0, images 128×352, grid 200×200 at 0.5 m from -50 to 50, depth 4.0 to 45.0 m step 1.0 m. Phase 3 used ResNet-18, 224×480, depth 1 to 45 m.

Run timeline, one H200, about 1.1 s/step throughout:

| chunk | steps | ended by |
|---|---|---|
| 12855948 (old batch script, commit 11aa216) | 0 -> 4180 | system hard kill ("CANCELLED by 0"); last periodic save at 4000; 180 steps redone |
| 12893785 (commit a8b0fbe) | 4000 -> 23900 | system cancel; SIGTERM at 23:06:31 ET, saved step 23900 at 23:06:32 ET |
| 12893786 (a8b0fbe) | 23900 -> 32860 | system cancel; SIGTERM at 02:48:36 ET, saved step 32860 at 02:48:37 ET |
| 12893787 (a8b0fbe) | 32860 -> 35180 | finished, DONE; eval and collect ran automatically |

Diagnostics on all 81 v1.0-mini val samples, CPU bf16 autocast, Phase 3 geometry path:
- Train and eval enable AMP only on CUDA, and the Phase 3 forward, including frustum and splat indices, ran inside that autocast. IPM already forced fp32 geometry.
- 56.4851% of in-grid frustum points changed cell (0-20 m 0.550909, 20-35 m 0.565778, 35-50 m 0.585848). Max xy error 0.286419 m. 13505 points left the grid, 4636 entered.
- Cache raster vs cell-center raster: vehicle IoU 0.749607, drivable 0.955830, vehicle bands 0.753446 / 0.750830 / 0.738133, mean vertex offset 0.499661 cells. Floor binning and cell-center raster agree with row 120, column 110. The cache round path does not.
- Mini val IoU of the Phase 3 checkpoint: fp32 geometry 0.2765 / 0.4885, Phase 3 bf16 geometry 0.2790 / 0.4889. Cell-center labels move that fp32 score to 0.2805 / 0.4874.
- CPU autocast caveat: the bf16 IoU replay ran on CPU. CPU autocast casts a different set of ops than CUDA autocast. The trainval GPU diagnostic is now recorded and confirms the CPU result: both paths keep frustum points in bfloat16, and the index-change rate stays near 57%.
- Recommendation: the index and label mismatches are large, and the IoU moves are under 0.01. The Phase 3 numbers stand. The fixes go into Phase 4. A Phase 3 rerun is not warranted for these checks. Details: `docs/code_walkthrough.md`.

Trainval GPU diagnostic, 6019 val samples, H200, CUDA autocast:
- autocast facts: train/eval forward in autocast = True, splat_forces_fp32 = True, phase3_geometry_ran_under_autocast = True, point_dtype = bfloat16.
- geometry: changed_fraction 0.571440 (bands 0.553067 / 0.574857 / 0.596048), max_xy_error 0.303635 m, moved_out 969982, moved_in 390430 of 2662242749 in-grid points.
- labels: vehicle IoU 0.767743, drivable 0.950835, vehicle_disagree_fraction 0.004005, mean_vertex_offset 0.499920 cells; vehicle by band 0.784191 / 0.773256 / 0.792875. Convention point -> row 120, col 110; cache fills 4 cells, cell-center 1; floor binning agrees.

The diagnostic command, on a gpu-short allocation, after `git checkout phase-4`:

```bash
srun --partition=gpu-short --nodes=1 --ntasks=1 --gres=gpu:h200:1 --cpus-per-task=4 --mem=32G --time=02:00:00 --pty bash
cd ~/Eagle-Eye
module load anaconda3/2024.06
module load cuda/12.1.1
export PYTHONNOUSERSITE=1
/scratch/$USER/envs/lss/bin/python tools/diagnose_precision_alignment.py --config configs/phase3_lss.yaml --root /scratch/$USER/nuscenes --version v1.0-trainval --split val --samples 0 --device cuda --autocast bf16
```

Phase 4 reference launcher, from the login node. If the cell-center manifest is incomplete it submits the 16-shard cache array, then training:

```bash
git checkout phase-4
bash scripts/run_phase4_full.sh
```

Phase 3 rescore on the cell-center cache, from the login node, after that cache is complete:

```bash
git checkout phase-4
bash scripts/run_phase3_rescore.sh
```

The launcher refuses to submit if `/scratch/$USER/lss-bev-cache-cell` is incomplete. The gpu-short job scores `~/lss-results/phase3-lss-resnet18/last.pt` with `configs/phase3_rescore_cell.yaml`, fp32 geometry, and no on-the-fly raster. If that archive copy is missing, it uses `/scratch/$USER/lss-phase3/last.pt`. It writes `/scratch/$USER/lss-phase3-rescore-cell/eval.json`. Collect appends `phase3-lss-resnet18 rescored, cell-center labels` and leaves the original Phase 3 row and `/scratch/$USER/lss-phase3/eval.json` in place. The results `commit` is the hash that scored. JSON also stores `checkpoint_commit`.

Rescoring the Phase 3 checkpoint with corrected labels and fp32 geometry changed every metric by at most 0.005, so Phase 3 stands (vehicle 0.265, drivable 0.526). Whether training on corrected labels with fp32 geometry improves the model is what the Phase 4 reference run will show.

The cluster checkout may already have these Phase 3 and rescore rows in `results/results.md` as a local uncommitted edit. Safe pull on Explorer, from `~/Eagle-Eye`:

```bash
git fetch origin phase-4
cp results/results.md "$HOME/lss-results-results.md.bak"
git restore -- results/results.md
git checkout phase-4
git pull --ff-only origin phase-4
```

That keeps a backup of the local table, drops the uncommitted copy, and fast-forwards to the committed rows.

Phase 4 cell-center label cache is complete: `/scratch/$USER/lss-bev-cache-cell`, train 28130, val 6019, manifest complete: true. The meta.json race fix held (0 failures in the final 16-shard fill-in). One earlier 64-shard task was SIGKILLed (exit 0:9, MaxRSS 9.5 GB of 16 GB, likely a memory spike), so cache shards need about 24 GB. A validation sweep found 26341 existing npz files, 0 corrupt, before the fill-in. `scripts/cache_phase4.sbatch` requests 24G.

Loader profile, gpu-short, 8 CPUs, same as training:

```bash
sbatch scripts/profile_loader.sbatch
```

Explorer loader profile, H200, 8 CPUs, `phase3_lss.yaml`, batch 16:
decode full 0.1048 s/sample, reduced 0.0425 s/sample. Loader sec/batch:
1.986 (0 workers), 0.559 (2), 0.365 (4), 0.287 (6), 0.195 (8). Host-to-device
with 6 workers: pinned 0.2286 vs unpinned 0.2175 s/batch. Phase 3 training
ran at about 1.1 s/step with 6 workers, so the loader (0.29 s/batch) is not
the main bottleneck: about 0.8 s/step is spent in the training step itself.
Pinned memory gave no gain; leave `pin_memory` as is.

Phase 4 uses 8 workers and `--cpus-per-task=16` from `scripts/run_phase4_full.sh`.
Phase 3 stays at 6 workers and 8 CPUs. Reduced JPEG decode stays off.

Training-step profile, gpu-short, batches preloaded:

```bash
sbatch scripts/profile_train_step.sbatch
```

Explorer H200 step profile, `phase4_lss.yaml`, batch 16, preloaded:
candidate step times 49-56 ms (index_add 53.9, cache_frustum_grid 48.9,
fused_lift 49.1, channels_last 55.7), compile 27.9, cumsum 329,
sort_scatter 196. Training ran at about 1100 ms/step, so the GPU step is
about 5% of it. The bottleneck is per-step host work: `utils/visibility.py`
(`.cpu().numpy()`, `np.linalg.inv`, a Python loop over 96 camera masks)
and about 25 `float()` syncs in `train.py` for logging, plus the loader
(0.29 s/batch at 6 workers, 0.20 at 8). Cumsum and sort_scatter are
dropped. Speedup candidates stay opt-in. The default train loop now keeps
loss on device, logs the interval mean every `train.log_every` steps
(50 in the Phase 4 config), computes IoU and visible IoU only then, and
builds the visible mask on GPU. A sticky device flag records any
non-finite loss and is checked at log time and before every checkpoint
save, so a bad step cannot overwrite `last.pt`.

End-to-end throughput, gpu-short, 8 workers, 16 CPUs, about 300 real
steps before (`9c45dbc`) and after:

```bash
sbatch scripts/throughput_phase4.sbatch
```

## Phase 4 trainval results (commit b49a1dc02492, seed 42, v1.0-trainval/val, 6019 samples)
Phase 4 reference finished on Explorer (phase-4 at b49a1dc): one chunk (13107975), 35,180 steps in 2h22m (~0.24 s/step average incl. checkpoints/logging), spares auto-cancelled, eval and collect ran.

| run | vehicle@0.5 | drivable@0.5 | vehicle_visible | drivable_visible | vehicle_best | drivable_best | veh 0-20 | veh 20-35 | veh 35-50 | veh day | veh night | veh rain | drv day | drv night | drv rain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phase4-lss-resnet18 | 0.2664 | 0.5228 | 0.2742 | 0.5782 | 0.2735@0.60 | 0.5447@0.35 | 0.4128 | 0.2585 | 0.1427 | 0.2682 | 0.2174 | 0.2577 | 0.5241 | 0.5000 | 0.5184 |

Drivable by distance: 0.7650 / 0.6102 / 0.4271 (0-20 / 20-35 / 35-50 m).

vs Phase 3 rescored on the same labels (0.2631 / 0.5208), the reference is +0.003 vehicle / +0.002 drivable, within single-seed noise, so the label and fp32 fixes were correctness fixes, not accuracy changes. Speed: Phase 3 trained at ~1.1 s/step (~10.7 h); Phase 4 at ~0.24 s/step (~2.4 h), ~4.5x, by moving per-step logging (CPU visibility mask, GPU-CPU syncs) off the training loop; the model math is unchanged. The throughput job measured 3.37 -> 0.196 s/step (17x), but its "before" doesn't match the real Phase 3 run, so quote ~4.5x as the real-world number.

The reference encoder is truncated. `_resnet18_stride8` keeps stem + layer1 + layer2 only: conv1 9,408, bn1 128, layer1 147,968, layer2 525,568, body 683,072, plus the 1x1 projection 8,256, encoder 691,328. Full ResNet-18 is 11,689,512. `_efficientnet_stride8` keeps `features[0]` through `features[3]`: 928, 1,448, 16,714, 46,640, body 65,730, plus projection 2,624, encoder 68,354. Full EfficientNet-B0 is 5,288,548. The cancelled truncated B0 LSS total was 149,488. The reference LSS total is 772,462. The paper uses the full EfficientNet-B0 trunk to stride 32, then upsamples and concatenates with the stride-16 features.

H200 memory check, measured by the user: peak allocated reference 8.1 GB, a 12.1 GB, b 7.7 GB, c 10.1 GB, d 3.4 GB. GPU s/step 0.046 / 0.067 / 0.044 / 0.055 / 0.023, all far below the ~0.2 s loader time. All five fitted. Ablation a was cancelled because a truncated EfficientNet-B0 versus a truncated ResNet-18 does not test the paper's encoder.

Deep-encoder ablations, one change each versus the reference, seed 42:
- a1 `configs/phase4_resnet18_deep.yaml`: full ResNet-18 through layer4. Neck: upsample layer4 to layer3 and concatenate, fuse, upsample that to layer2 and concatenate, fuse, project to 64. Output stays stride 8, 28×60 at 224×480.
- a2 `configs/phase4_efficientnet_deep.yaml`: full EfficientNet-B0 through `features[8]`. Paper concat: upsample `features[8]` (1280 ch, stride 32) and concatenate with `features[5]` (112 ch, last stride-16 map). That concat is still stride 16, so the neck then upsamples and concatenates with `features[3]` (40 ch, stride 8), then projects to 64.
Backbone BatchNorm on the new stages is frozen the same way as the truncated encoder: `_freeze_batchnorm` walks every BatchNorm, sets eval, and turns off affine grads. The neck and the BEV decoder use GroupNorm. ImageNet files stay `resnet18-f37072fd.pth` and `efficientnet_b0_rwightman-7f5810bc.pth`. Local parameter counts, pretrained=False, built models: a1 LSS 13,478,510 (encoder 13,397,376: stem 9,536, layer1 147,968, layer2 525,568, layer3 2,099,712, layer4 8,393,728, fuse16 1,769,984, fuse8 442,624, proj 8,256). a2 LSS 5,579,722 (encoder 5,498,588: features 4,007,548 plus fuse16 1,403,360 and fuse8 87,680). fp32 parameter storage estimate: a1 53,914,040 bytes, a2 22,318,888 bytes. That estimate is weights only, not peak training memory. This machine has no H200, so a1 and a2 memory is not measured here.

Seeds 43 and 44, a2, and depth 1-60 m finished on Explorer at `8412303719f4`. Rows are in `results/results.md`.

| run | vehicle@0.5 | drivable@0.5 | vehicle_visible | drivable_visible | vehicle_best | drivable_best | veh 0-20 | veh 20-35 | veh 35-50 | veh day | veh night | veh rain | drv day | drv night | drv rain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phase4-lss-resnet18 seed43 | 0.2637 | 0.5185 | 0.2713 | 0.5744 | 0.2691@0.60 | 0.5460@0.30 | 0.4093 | 0.2558 | 0.1418 | 0.2653 | 0.2173 | 0.2594 | 0.5196 | 0.4986 | 0.5093 |
| phase4-lss-resnet18 seed44 | 0.2652 | 0.5193 | 0.2728 | 0.5749 | 0.2725@0.60 | 0.5429@0.30 | 0.4027 | 0.2583 | 0.1465 | 0.2668 | 0.2203 | 0.2623 | 0.5203 | 0.5020 | 0.5122 |
| phase4-lss-efficientnet-b0-deep | 0.3185 | 0.6427 | 0.3283 | 0.7082 | 0.3352@0.70 | 0.6506@0.35 | 0.5306 | 0.3126 | 0.1745 | 0.3190 | 0.3026 | 0.3153 | 0.6468 | 0.5705 | 0.6014 |
| phase4-lss-depth-1-60 | 0.2665 | 0.5575 | 0.2743 | 0.6022 | 0.2738@0.60 | 0.5812@0.30 | 0.4081 | 0.2596 | 0.1534 | 0.2678 | 0.2281 | 0.2609 | 0.5590 | 0.5303 | 0.5544 |

Phase 4 seed summary over seeds 42, 43, and 44
```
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
```
An ablation counts as real only if its vehicle and/or drivable IoU differs from the 3-seed mean by more than 2 times the seed standard deviation.
vehicle IoU is real if |ablation - 0.2651| > 0.0027
drivable IoU is real if |ablation - 0.5202| > 0.0046

Conclusions:
- The truncated encoder (cut after layer2, 0.77 M params total) was the main cause of the gap to the paper. The full EfficientNet-B0 trunk plus neck (5.58 M) gives vehicle 0.3185 and drivable 0.6427. The paper's reported scores are 32.07 and 72.94. Versus the 3-seed mean 0.2651 / 0.5202, the gains are +0.053 / +0.123, about 40x the seed noise. The largest relative gain is night vehicle IoU, 0.2183 to 0.3026 (0.218 -> 0.303).
- Extending depth to 60 m improves drivable (0.5575 vs mean 0.5202, +0.037, real) and far vehicles (35-50 m 0.1534 vs mean 0.1437, about +0.010), and does not move overall vehicle IoU (0.2665 vs 0.2651, +0.001, noise).
- Remaining differences versus the paper: images 224×480 here versus 128×352; depth 1-45 m here versus 4-45 m; label filters. This repo keeps `vehicle.car`, `vehicle.truck`, `vehicle.bus` (rigid and bendy), `vehicle.trailer`, and `vehicle.construction`, drops bikes and emergency vehicles, and keeps a box only when `labels.min_visibility` is at least 2 (nuScenes level 1, 0-40% visible, is dropped). See `data/targets.py` and `docs/phase2.md`.

The second wave (a1 deep ResNet-18, b depth 4-45 m, d 128×352) is running on Explorer and writing to `~/lss-runs`. Do not invent scores for those runs. Two gpu submit slots were free, so run e can launch now.

## Phase 2 trainval results (commit 45c959ab1e7a, seed 42, v1.0-trainval/val, 6019 samples)
Training: 35,180 steps (20 epochs, batch 16) on one H200, about 2 h 07 min (IPM) and 2 h 10 min (view), about 0.2 s/step. Final train-batch visible vehicle IoU for IPM was 0.249 vs 0.288 on val (no overfitting gap). Full table: `results/results.md`.

| run | vehicle@0.5 | drivable@0.5 | vehicle_visible | drivable_visible | vehicle_best | drivable_best | veh 0-20 | veh 20-35 | veh 35-50 | veh day | veh night | veh rain | drv day | drv night | drv rain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phase2-ipm-resnet18 (backward IPM) | 0.1148 | 0.2244 | 0.2884 | 0.7027 | 0.1188@0.40 | 0.3310@0.25 | 0.1415 | 0.1246 | 0.0936 | 0.1135 | 0.1535 | 0.0991 | 0.2228 | 0.2535 | 0.2073 |
| phase2-view-resnet18 (MLP view transformer) | 0.0408 | 0.4786 | 0.0507 | 0.6516 | 0.0639@0.25 | 0.5036@0.30 | 0.0674 | 0.0333 | 0.0181 | 0.0414 | 0.0186 | 0.0368 | 0.4841 | 0.3857 | 0.4472 |

Phase 2/3 IoU is measured against labels with a half-cell rasterization offset, fixed from Phase 4.

- IPM wins vehicles about 6x in the visible region (0.288 vs 0.051): explicit geometry generalizes; the MLP view transform memorized 4 overfit samples but does not generalize to small objects.
- The view transformer's higher full-grid drivable IoU (0.479 vs 0.224) comes mostly from regions outside the front camera's view, where it predicts a learned road prior. Inside the visible region IPM is better (0.703 vs 0.652). Full-grid drivable IoU rewards guessing for front-only models, which is why visible-region IoU is reported alongside.
- Open questions for Phase 6: IPM vehicle IoU is higher at night (0.154) than in daytime (0.114), likely a small-sample effect; count val night samples before interpreting. Best-threshold columns are tuned on val, so they are a calibration diagnostic, not a headline. This eval counted 602 night, 5417 day, and 1088 rain samples.

## Compute: Northeastern Explorer HPC cluster
- Access ONLY through the browser: http://ood.explorer.northeastern.edu -> Clusters -> Explorer Shell Access. SSH from my Mac is not available (key auth rejected by the cluster); do not suggest SSH, scp, or rsync from the laptop.
- You (Claude Code) cannot run commands on the cluster. Give me exact commands to paste into the browser shell, and tell me what output to expect.
- SLURM. Partitions: `gpu` (1 GPU, 8 h max), `gpu-short` (2 h max, higher priority), `short` (CPU). H200 GPUs.
- Per-user QoS, checked with sacctmgr and scontrol: gpu (training chunks) MaxSubmitPU 8, MaxJobsPU 4. gpu-short (evals, memory checks, profiling) MaxSubmitPU 8, MaxJobsPU 2. short (collects, cache) MaxJobsPU 50, no submit limit. User QoS `normal` has none of these GPU caps. With CHUNKS=2, four Phase 4 chains can be submitted (8 gpu jobs) and all 4 first chunks can run at once.
- Never run heavy work on the login node. Installs and data processing go in `srun --pty bash` or sbatch jobs.
- `/scratch/$USER` holds the dataset, conda env (`/scratch/$USER/envs/lss`), label cache, and ImageNet weights (`/scratch/$USER/torch`). Scratch is purged and the cluster is near storage limits: keep only what's needed, and the collect job copies results to `$HOME/lss-results/<run-name>`.
- Explorer scratch quota incident: `/scratch/$USER` rejected new files and directories with "Disk quota exceeded" even after deleting about 5 GB and about 34k files. Current scratch use was about 39 GB and about 280k files (nuscenes, envs, lss-bev-cache-cell, run dirs). Existing files could still be read. Home (`/home/$USER`) was writable, with 11 GB used. Seed runs failed at mkdir of their checkpoint dirs. Research Computing was asked for the limits.
- Workaround: `LSS_RUNS_ROOT` is the run-output root. Default `/scratch/$USER`, so unset keeps the old paths. Set `LSS_RUNS_ROOT=$HOME/lss-runs` to put new checkpoint dirs, `eval.json`, and wandb dirs on home. Dataset, cell-center label cache, `TORCH_HOME`, and the conda env stay on scratch and are only read. Phase 4 configs set `save_epochs: false` and keep `last.pt` only. Launchers refuse to submit if a probe file and directory cannot be created under `LSS_RUNS_ROOT`.
- Code lives in `~/Eagle-Eye`.
- wandb: jobs fall back to offline mode if api.wandb.ai is unreachable; sync with `bash scripts/sync_wandb.sh` from the login node.
- GPU nodes have no outbound internet. Cache ImageNet weights on a CPU compute node with `tools/cache_weights.py` before submitting training. The launcher refuses to submit if those files are missing.
- Jobs call `"${CONDA_PREFIX_LSS:-/scratch/$USER/envs/lss}/bin/python"` with `PYTHONNOUSERSITE=1`, and fail if `sys.prefix` is not that env.
- Explorer env is pip, not `requirements/environment.yml`. The pytorch/nvidia conda channels stopped publishing after torch 2.5. Create python=3.11 from conda-forge at `/scratch/$USER/envs/lss`, then:
  `pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121`
  `pip install numpy matplotlib pyyaml tqdm pytest opencv-python-headless nuscenes-devkit wandb`
  `environment.yml` stays in the repo for reference. A pinned lock file will be added later from `pip freeze` on the cluster (`requirements/lock-explorer.txt`). See `requirements/README.md`.

## Pipeline scripts (already built)
- `bash scripts/run_phase2_full.sh`: checks prerequisites, including cached ImageNet weights, submits label cache -> IPM and view-transformer training (3 chained 8 h chunks each, auto-resume) -> eval (gpu-short) -> collect into results/results.md. A STOP file blocks relaunch after a real failure; DONE marks a finished run. The chunk that writes DONE cancels that run's spare chunks and retargets eval onto itself.
- `bash scripts/status_phase2.sh`: job states, steps, latest IoU, flags NaN or stalled runs.
- `scripts/eval_phase2.sbatch`: val eval on gpu-short.
- `bash scripts/check_pretrained_weights.sh`: bash-only weight check. Phase 2 and later launchers call this before sbatch. Do not start Python on the login node for this check.
- `tools/check_label_cache.py`: login-node cache preflight. It reads the YAML, `manifest.json`, and npz counts. It does not import torch, nuScenes, or the dataset. Exit 2 means incomplete. Exit 137, 143, or any other error means the check failed and must not start a cache build.
- `bash scripts/run_phase3_debug.sh`: short 3-chunk chain that checks eval-release on real SLURM.
- `bash scripts/report_phase3_release.sh`: prints sacct for the spare chunks and the eval start time.
- `bash scripts/run_phase3_full.sh`: six-camera trainval chain. Calls the weight preflight before any submit. Checks all six camera directories. Queues 5 chained 8 h chunks, because 35,180 steps at about 1.1 s/step is longer than one slot and Phase 3 used every spare after two cancels.
- `bash scripts/run_phase3_overfit.sh`: submits the 4-sample, 2000-step overfit on gpu-short.
- `bash scripts/run_phase4_full.sh`: Phase 4 reference chain. Default 2 chunks. Submits the cell-center cache array when that manifest is incomplete.
- `bash scripts/run_phase3_rescore.sh`: gpu-short rescore of the Phase 3 checkpoint on the Phase 4 cell-center cache. Refuses to submit if that cache is incomplete.
- `sbatch scripts/profile_loader.sbatch`: times the six-camera loader on gpu-short.
- `sbatch scripts/profile_train_step.sbatch`: times one training step on gpu-short, data loading excluded.
- `sbatch scripts/throughput_phase4.sbatch`: times about 300 real Phase 4 steps before `9c45dbc` and after the cheap-metrics change. Throwaway dirs only.
- `bash scripts/run_phase4_ablations.sh all`: queues seed 43, seed 44, and ablations a1, a2, b, c, d, e, f as independent chains. Default 2 chunks (`CHUNKS` or `--chunks`). Skips a run if gpu jobs + CHUNKS would exceed 8, or gpu-short jobs + 1 eval would exceed 8. Prints submitted and skipped runs and the resubmit command.
- Run e, `configs/phase4_efficientnet_deep_depth_1_60.yaml`: `efficientnet_b0_deep` and depth 1-60 m together. Run f, `configs/phase4_efficientnet_deep_paper.yaml`: `efficientnet_b0_deep`, 128×352, and depth 4-45 m together, the paper comparison.
- `sbatch scripts/check_phase4_ablation_memory.sbatch`: batch-16 peak memory and a short steady step for the reference and ablations a1, a2, b, c, d. Does not train.
- `sbatch scripts/check_phase4_deep_memory.sbatch`: the same gpu-short memory check for a1 and a2 only. Does not train.

## Phase 4 host memory
Phase 4 training jobs request 64 GB. MaxRSS reported by the user for this morning's runs: seed43 61.8 GB (near the limit), seed44 34.4 GB, a2 33.4 GB, c 33.5 GB. MaxRSS over-counts shared pages. The likely cause is 8 DataLoader workers each holding a copy of the nuScenes metadata, with copy-on-write growth after fork. This machine has no Explorer cgroup and no trainval set, so no new peak was measured here.

Plan, for future pulls only. Queued jobs keep the code they were submitted with.
- Each chunk now logs the job cgroup peak at the end: `memory.peak` when that file exists, else `memory.max_usage_in_bytes`, and a line saying when neither is present. MaxRSS is printed beside it. Script: `scripts/log_cgroup_memory.sh`, called from `scripts/train_phase3.sbatch`.
- The main process builds a compact per-sample index (image paths, calibration, ego poses, label-cache paths). Workers read that index and drop the NuScenes object. Sample order, split membership, augmentation, and RNG stay the same. Cache misses still rasterize in the main process; a worker with no cache file raises instead of opening the devkit.
- Mini fixed-batch equality ran on this Mac against v1.0-mini. Trainval is not on this machine. The trainval check still needs Explorer:

```bash
/scratch/$USER/envs/lss/bin/python tools/check_compact_index.py --config configs/phase4_lss.yaml --root /scratch/$USER/nuscenes --cache-dir /scratch/$USER/lss-bev-cache-cell --split val --index 0
```

- Phase 4 chunk `--mem` stays 64G. d4053 was reported with 6 free H200s and 0 memory left, and d4052 with 1 free H200 and about 36 GB. Lower the default to 48G only after a future chunk logs a cgroup peak comfortably under 48G. No such measurement exists yet.

After a future chunk finishes, from `~/Eagle-Eye`:

```bash
grep -E 'cgroup|MaxRSS' outputs/slurm/*-<jobid>.out
```

## Next steps (where we are now)
1. Seeds 43 and 44, a2, and depth 1-60 m are recorded above. a1, b, and d are still running. Do not invent those scores.
2. Launch e now: `LSS_RUNS_ROOT=$HOME/lss-runs bash scripts/run_phase4_ablations.sh e`. With CHUNKS=2, one chain uses 2 gpu submit slots. Launch f when two more gpu submit slots are free, or launch e and f together if four slots are free: `LSS_RUNS_ROOT=$HOME/lss-runs bash scripts/run_phase4_ablations.sh e f`. Plan: `docs/phase4.md`.
3. Future chunks log cgroup peak memory. Keep `--mem=64G` until a measured peak is comfortably under 48G.

## Interview log (bugs worth explaining)
- BN with batch size 2 broke eval (0.277 -> 0.002 IoU). Fix: frozen backbone BN + GroupNorm decoder.
- Forward-splat IPM covered 54/1045 visible vehicle cells. Fix: backward grid_sample IPM; visible IoU 0.31 -> 0.99.
- Visualization drew the BEV mirrored while stored labels were correct; fixed the display flip, not the data.
- SIGTERM handler saved mid-iteration, so the checkpoint had the new weights but the old step. Fix: the handler only sets a flag, and the save runs after the iteration counters update.
- GPU nodes have no internet: the pretrained-weight download hung and crashed. Fix: pre-cache weights + preflight check.
- Job ran the wrong Python, inherited from the launch shell. Fix: absolute interpreter path, PYTHONNOUSERSITE, fail-fast sys.prefix check.
- Spare walltime chunks blocked eval for hours. Fix: the finishing chunk cancels spares and releases eval.
- Phase 2: SIGTERM handler saved mid-iteration -> off-by-one checkpoint; fixed with flag + end-of-iteration save. Phase 3: the cluster cancelled the job three times. First: the batch shell died before Python saved (180 steps lost), and the resume crashed because torch.load(map_location=cuda) moved the RNG state to the GPU. Fixes: resume only from last.pt, RNG restored as CPU uint8, batch script forwards SIGTERM and waits for the save. The next two cancellations each saved the exact step in under a second; the run finished across three chunks with zero lost work.
- The reference encoder stops after layer2. ResNet-18 body 683,072 plus projection 8,256 is encoder 691,328; the LSS total is 772,462, about 0.77 M. Full ResNet-18 is 11,689,512. The full EfficientNet-B0 trunk plus neck is 5,579,722 params and scored vehicle 0.3185 / drivable 0.6427, which closed most of the measured gap to the paper's reported 32.07 / 72.94. Notes: `docs/interview_log.md`.

## Harmless leftovers
- Dummy `fy = fx` in `default_intrinsics` is only for a CPU smoke test with no calibration. Training and eval pass the real intrinsic.
- Map rings are lifted at global z = 0, the nuScenes 2D map convention. A 1 degree pitch moves a 50 m point by under 1 m, and the drivable labels already matched the ego-aligned map at IoU 0.88-0.91.
