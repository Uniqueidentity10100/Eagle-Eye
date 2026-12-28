# Phase 4: reference run, then ablations

Phase 3 scored vehicle IoU 0.2650 and drivable IoU 0.5258 on trainval val.
The paper reports 0.3207 and 0.7294. Labels and geometry both change in
Phase 4, so the first run is a reference run: the Phase 3 setup retrained
on cell-center labels with fp32 geometry. Every later ablation is compared
with that reference, not with 0.2650.

At about 1.1 s/step, one 35,180-step run is about 10.7 h and needs five
8-hour slots. The hours below are that budget. EfficientNet and a larger
image can run slower; measure one debug step before quoting a new rate.

## Order

1. Reference. `configs/phase4_lss.yaml`. ResNet-18, 224×480, depth 1–45 m,
   six cameras, cell-center labels, fp32 geometry. About 10.7 h.
2. EfficientNet-B0, everything else equal to the reference. About 10.7 h,
   or longer if the debug step is slower. The paper uses this backbone and
   says it beats ResNet. This is the first architecture change to try
   against the vehicle gap.
3. Depth 4–45 m, the paper range, on the reference backbone. About 10.7 h.
   41 bins instead of 44. This checks whether the extra near bins help or
   hurt, including drivable cells close to the ego vehicle.
4. Resolution. The paper uses 128×352. Phase 3 already trained at 224×480.
   On the 4 overfit mini samples, 224×480 covers 0.537 of vehicle cells and
   0.558 of drivable cells, against 0.459 and 0.469 at 128×352. On 81 mini
   val samples at 224×480, coverage is 0.696 vehicle and 0.597 drivable,
   and drivable cells beyond 45 m are covered at 0.184. A 128×352 run tests
   the paper resolution. A larger image is worth a run only if the loader
   profile shows the step is not already waiting on decode. About 10.7 h
   each; 128×352 should be cheaper.
5. Cameras last. The paper and Phase 3 both use six cameras. Dropping
   cameras measures dependence. It does not close the gap to a six-camera
   paper score. About 10.7 h for a six-camera reference already planned;
   a front-only run should be shorter.

Drivable is the larger gap: 0.5258 against 0.7294, and visible drivable is
0.5812. About 40% of mini-val drivable cells receive no splat point at
224×480, and cells past 45 m are mostly uncovered. Backbone and depth come
before a camera ablation because those change what the six cameras write
into the grid.

## Launch

The login-node launcher submits the cell-center cache array when the
manifest is incomplete, then the reference chain:

```bash
git checkout phase-4
bash scripts/run_phase4_full.sh
```

Do not overwrite `/scratch/$USER/lss-bev-cache`.

## Loader profile

Training uses 8 CPUs and, in the Phase 3 config, 6 workers. Profile that
on gpu-short before changing workers or decode:

```bash
sbatch scripts/profile_loader.sbatch
```

A local preview on this Mac, mini train, cached labels, batch 16, 224×480,
no CUDA: decode 0.060 s/sample; batch time 0.77 s at 0 workers, 0.49 s at
2, 0.44 s at 4, and 0.76 s at 6. Six workers were slower than four on
that machine. The cluster number is the one that decides the change.
