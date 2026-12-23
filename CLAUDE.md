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
3. Full 6-camera LSS model: overfit and eval-release debug done. Full trainval not yet launched.
4. Ablations (cameras, backbone, resolution)
5. Temporal fusion (warp past BEV features with ego-motion)
6. Failure mining (night/rain/crowded, distance bands)
7. ONNX / TensorRT FP16 + INT8 optimization
8. Demo video (6 cameras + live BEV) and README

## Repo
- GitHub: https://github.com/Uniqueidentity10100/Eagle-Eye
- Object format: SHA-1 (40-char hashes). On Explorer, `git rev-parse --show-object-format` prints `sha1`.
- Working branch: `phase3-lss` (from main after PR #1).
- Every result row must record git commit, config, and seed.

## Conventions (do not break)
- Stored BEV grid (`.npz` labels): row increases with ego forward, column increases with ego left. A point 10 m forward, 5 m left = row 120, column 110. A unit test enforces this.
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

Frustum coverage on those 4 overfit samples (image 128×352, d_bound 1–45 m, grid ±50 m): mean vehicle 0.459, mean drivable 0.469. Per sample vehicle / drivable: 0.373/0.463, 0.436/0.477, 0.506/0.478, 0.519/0.458. About half of the labeled cells never receive a splat point. Cells beyond 45 m are covered less often (drivable about 0.08–0.13). The decoder still fills many of those cells on the overfit set, which is why IoU is high despite the coverage gap.

ResNet-18 in Phase 3 is BN-frozen and weights-trained, same as Phase 2. Conv weights require grad; BatchNorm stays in eval mode and its affine parameters are not trained.

Mini overfit cache: token `39586f9d59004284a7114a68825e8eec` is mini-train sample 1 of the 4 overfit frames. The cache path includes the version, so `v1.0-mini/train/<token>.npz` is a different file from `v1.0-trainval/train/<token>.npz`. The warning prints only the first miss, and the loader is rebuilt every epoch, so the same token repeats. A complete trainval cache does not satisfy a mini config. Phase 3 trainval uses `v1.0-trainval` and the same label spec as Phase 2; `check_label_cache.py` refuses to launch unless that manifest is complete, so a passing check means every trainval sample hits the cache.

## Phase 2 trainval results (commit 45c959ab1e7a, seed 42, v1.0-trainval/val, 6019 samples)
Training: 35,180 steps (20 epochs, batch 16) on one H200, about 2 h 07 min (IPM) and 2 h 10 min (view), about 0.2 s/step. Final train-batch visible vehicle IoU for IPM was 0.249 vs 0.288 on val (no overfitting gap). Full table: `results/results.md`.

| run | vehicle@0.5 | drivable@0.5 | vehicle_visible | drivable_visible | vehicle_best | drivable_best | veh 0-20 | veh 20-35 | veh 35-50 | veh day | veh night | veh rain | drv day | drv night | drv rain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phase2-ipm-resnet18 (backward IPM) | 0.1148 | 0.2244 | 0.2884 | 0.7027 | 0.1188@0.40 | 0.3310@0.25 | 0.1415 | 0.1246 | 0.0936 | 0.1135 | 0.1535 | 0.0991 | 0.2228 | 0.2535 | 0.2073 |
| phase2-view-resnet18 (MLP view transformer) | 0.0408 | 0.4786 | 0.0507 | 0.6516 | 0.0639@0.25 | 0.5036@0.30 | 0.0674 | 0.0333 | 0.0181 | 0.0414 | 0.0186 | 0.0368 | 0.4841 | 0.3857 | 0.4472 |

- IPM wins vehicles about 6x in the visible region (0.288 vs 0.051): explicit geometry generalizes; the MLP view transform memorized 4 overfit samples but does not generalize to small objects.
- The view transformer's higher full-grid drivable IoU (0.479 vs 0.224) comes mostly from regions outside the front camera's view, where it predicts a learned road prior. Inside the visible region IPM is better (0.703 vs 0.652). Full-grid drivable IoU rewards guessing for front-only models, which is why visible-region IoU is reported alongside.
- Open questions for Phase 6: IPM vehicle IoU is higher at night (0.154) than in daytime (0.114), likely a small-sample effect; count val night samples before interpreting. Best-threshold columns are tuned on val, so they are a calibration diagnostic, not a headline. This eval counted 602 night, 5417 day, and 1088 rain samples.

## Compute: Northeastern Explorer HPC cluster
- Access ONLY through the browser: http://ood.explorer.northeastern.edu -> Clusters -> Explorer Shell Access. SSH from my Mac is not available (key auth rejected by the cluster); do not suggest SSH, scp, or rsync from the laptop.
- You (Claude Code) cannot run commands on the cluster. Give me exact commands to paste into the browser shell, and tell me what output to expect.
- SLURM. Partitions: `gpu` (1 GPU, 8 h max), `gpu-short` (2 h max, higher priority), `short` (CPU). H200 GPUs.
- Never run heavy work on the login node. Installs and data processing go in `srun --pty bash` or sbatch jobs.
- `/scratch/$USER` holds the dataset, conda env (`/scratch/$USER/envs/lss`), label cache, ImageNet weights (`/scratch/$USER/torch`), and checkpoints. Scratch is purged and the cluster is near storage limits: keep only what's needed, and the collect job copies results to `$HOME/lss-results/<run-name>`.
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
- `bash scripts/run_phase3_debug.sh`: short 3-chunk chain that checks eval-release on real SLURM.
- `bash scripts/report_phase3_release.sh`: prints sacct for the spare chunks and the eval start time.
- `bash scripts/run_phase3_full.sh`: six-camera trainval chain. Calls the weight preflight before any submit.
- `bash scripts/run_phase3_overfit.sh`: submits the 4-sample, 2000-step overfit on gpu-short.

## Next steps (where we are now)
1. Launch `bash scripts/run_phase3_full.sh` on Explorer. The launcher checks the trainval label manifest before submit.
2. Review val IoU against the Phase 2 IPM baseline.

## Interview log (bugs worth explaining)
- BN with batch size 2 broke eval (0.277 -> 0.002 IoU). Fix: frozen backbone BN + GroupNorm decoder.
- Forward-splat IPM covered 54/1045 visible vehicle cells. Fix: backward grid_sample IPM; visible IoU 0.31 -> 0.99.
- Visualization drew the BEV mirrored while stored labels were correct; fixed the display flip, not the data.
- SIGTERM handler saved mid-iteration, so the checkpoint had the new weights but the old step. Fix: the handler only sets a flag, and the save runs after the iteration counters update.
- GPU nodes have no internet: the pretrained-weight download hung and crashed. Fix: pre-cache weights + preflight check.
- Job ran the wrong Python, inherited from the launch shell. Fix: absolute interpreter path, PYTHONNOUSERSITE, fail-fast sys.prefix check.
- Spare walltime chunks blocked eval for hours. Fix: the finishing chunk cancels spares and releases eval.
