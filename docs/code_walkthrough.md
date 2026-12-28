# Phase 3 diagnostics and Phase 4 conventions

This note records the Phase 3 val score, the two alignment checks, and the
convention Phase 4 uses. The checks measure the finished run. They do not
change the Phase 3 checkpoint or the Phase 3 label cache.

## Phase 3 val score

`v1.0-trainval` val, 6019 samples, threshold 0.5, seed 42. The results row
records commit `11aa216`, the commit at the start of the run. Steps 4000
through 35180 ran on `a8b0fbe`. That commit fixes resume plumbing. The
training math is the same. No `git pull` happened on the cluster between
launches.

| slice | vehicle | drivable |
|---|---|---|
| full grid | 0.2650 | 0.5258 |
| visible, union of 6 camera footprints | 0.2724 | 0.5812 |
| best threshold | 0.2751 at 0.60 | 0.5462 at 0.30 |
| vehicle 0-20 / 20-35 / 35-50 m | 0.4107 / 0.2564 / 0.1467 | |
| day / night / rain | 0.2665 / 0.2205 / 0.2629 | 0.5276 / 0.4949 / 0.5176 |

Philion and Fidler, ECCV 2020, report nuScenes vehicle IoU 32.07 and
drivable IoU 72.94. Their settings are EfficientNet-B0, images resized and
cropped to 128×352, BEV from -50 m to 50 m at 0.5 m, and depth from 4.0 m
to 45.0 m in 1.0 m steps. The public repository later reports vehicle IoU
33.03 for the released weights. Phase 3 used ResNet-18, 224×480 images,
depth from 1 m to 45 m, frozen backbone BatchNorm, and a GroupNorm decoder.
The Phase 3 vehicle score is 0.2650 against that 0.3207 paper number.

## How the check was run

Local command, all 81 `v1.0-mini` val samples, CPU, bf16 autocast:

```bash
/opt/anaconda3/bin/python tools/diagnose_precision_alignment.py \
  --config configs/phase3_lss.yaml \
  --root "/Users/arunachalamthyagarajan/Desktop/Eagle Eye/nuscenes-data" \
  --version v1.0-mini --split val --samples 0 --device cpu --autocast bf16
```

The tool rebuilds the Phase 3 frustum without the Phase 4 fp32 guard, so
the measurement stays on the path that produced the checkpoint.

## bf16 geometry

Training and eval turn AMP on only for CUDA:

```python
amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
```

The model forward, including `frustum_points` and `splat_to_bev`, ran
inside `with autocast(...)` in both `train.py` and `eval.py`. Phase 3
`models/splat.py` did not disable autocast. IPM already forced its
geometry to fp32. On this CPU, the same autocast context produced
bfloat16 frustum points.

On 81 mini val samples, 35,827,048 frustum points landed in the grid.
Of those, 20,236,945 changed row or column under bf16, a fraction of
0.564851.

| band | in-grid points that changed cell |
|---|---|
| 0-20 m | 0.550909 |
| 20-35 m | 0.565778 |
| 35-50 m | 0.585848 |

The largest ego xy error was 0.286419 m. 13,505 points left the grid and
4,636 points entered it. bf16 has a 0.25 m step between 32 m and 64 m,
which is half of a 0.5 m cell, so a large index change is expected.

The same checkpoint, scored on those 81 samples with the Phase 3 geometry
path and the Phase 3 round labels:

| geometry | vehicle | drivable | frustum dtype |
|---|---|---|---|
| fp32 | 0.2765 | 0.4885 | float32 |
| CPU bf16 autocast | 0.2790 | 0.4889 | bfloat16 |

Vehicle IoU moves by 0.0025 and drivable IoU by 0.0004. Train and eval
used the same autocast path, so the published score is the score of that
path.

This replay used CPU autocast. CPU autocast casts a different set of ops
than CUDA autocast. The trainval GPU diagnostic is the authoritative bf16
measurement.

## Label alignment

Point binning uses floor. Cell `i` covers
`[min + i * res, min + (i + 1) * res)`. A point 10 m forward and 5 m left
is row 120, column 110. The Phase 3 cache rounded each polygon vertex to
the nearest integer before `cv2.fillPoly`.

The footprint with corners at 10.05 m and 10.45 m forward, and 5.05 m and
5.45 m left, floors entirely into row 120, column 110. The cache fill
wrote four cells: `(120, 110)`, `(120, 111)`, `(121, 110)`, `(121, 111)`.
The cell-center fill writes only `(120, 110)`. Cell-center raster agrees
with the convention test, because it places OpenCV pixel `i` at the
center of the same half-open cell that floor binning uses. The cache
path agrees with the older unit test that expected those four cells.

On the 81 mini val samples, mean IoU between the cache raster and the
cell-center raster is 0.749607 for vehicles and 0.955830 for drivable
area. Vehicle IoU by band is 0.753446, 0.750830, and 0.738133. The mean
vertex offset is 0.499661 cells. Vehicle cells that disagree are 0.006565
of the grid.

Scoring the Phase 3 checkpoint on mini val against the two label versions,
with fp32 geometry:

| labels | vehicle | drivable |
|---|---|---|
| cache, round | 0.2765 | 0.4885 |
| cell-center | 0.2805 | 0.4874 |

Vehicle IoU moves by 0.0040 and drivable IoU by 0.0011.

## Recommendation

The cell-index change rate and the label-mask IoU are both far above 1%.
The scored IoU is not. On mini val, bf16 geometry moves vehicle IoU by
0.0025, and the label convention moves vehicle IoU by 0.0040. Both are
under 0.01. The Phase 3 numbers stand as the score of the run that
finished. The fp32 geometry fix and the cell-center cache belong in
Phase 4. A Phase 3 rerun is not warranted for these two checks. The gap
to the paper's 0.3207 vehicle IoU is larger than either measured IoU
move.

The mini check is 81 samples on CPU. The trainval check is the gpu-short
command in `CLAUDE.md`.

## Phase 4 convention

Phase 4 keeps one rule for labels and for the splat. Cell `i` covers
`[min + i * res, min + (i + 1) * res)`, and the pixel center is at
`i + 0.5`. `configs/phase4_lss.yaml` sets `labels.raster: cell_center`
and writes `/scratch/$USER/lss-bev-cache-cell`. Phase 2 and Phase 3
configs keep `labels.raster: round` and `/scratch/$USER/lss-bev-cache`.

LSS unprojection, the camera transform, and the floor indices run in
fp32 with autocast disabled, the same way IPM already did.

## Two paths left unchanged

`default_intrinsics` sets `fy` equal to `fx`. That matrix is only for a
dummy CPU batch with no calibration. Training and eval pass the real
intrinsic, so a scored run never uses it.

Map polygons are stored in 2D. The loader lifts each ring at global
`z = 0`, which is the nuScenes map convention. A 1 degree pitch moves a
point at 50 m by under 1 m. The recorded drivable labels already matched
the ego-aligned map at IoU 0.88 to 0.91.
