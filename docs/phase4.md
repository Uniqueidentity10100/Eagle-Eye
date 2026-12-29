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
job, 1 h cap.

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

Training uses 8 CPUs and, in the Phase 3 config, 6 workers. Profile that
on gpu-short before changing workers or decode:

```bash
sbatch scripts/profile_loader.sbatch
```

The job builds the dataset once, warms the prefetch queue, then times 40
steady-state batches. It also times host-to-device copies with and without
`pin_memory`, and a half-resolution JPEG decode. Training still uses the
full decode and `pin_memory` only when CUDA is available.

A local preview on this Mac, mini train, 32 cached samples, batch 8,
224×480, no CUDA: full decode 0.0453 s/sample, reduced JPEG decode
0.0374 s/sample; steady-state batch time 0.43 s at 0 workers, 0.29 s at
2, and 0.60 s at 4. Four workers were slower than two on that machine.
Host-to-device copy needs CUDA, so that part waits for the gpu-short job.
The cluster number is the one that decides the change.
