# Code walkthrough

This note is the interview map for Eagle Eye. It follows one Phase 3 training
step, then the two Phase 2 front-camera baselines, the BEV grid convention,
the Explorer job chain, and the results that exist so far. Phase 3 trainval
IoU is not in this note: that run is still on the cluster.

Shapes below use `configs/phase3_lss.yaml`: batch 16, six cameras, image
224×480, ResNet-18 stride 8, 64 channels, depth bins 1–45 m at 1 m, BEV
±50 m at 0.5 m.

## Phase 3: one training step

### 1. Dataset

`NuScenesBEVDataset.__getitem__` loads one lidar keyframe.

- Six JPEGs, resized to 224×480, stored as RGB float in `[0, 1]`. After the
  batch collate, `images` is `(16, 6, 3, 224, 480)`.
- Each intrinsic is scaled from the native resolution to 224×480.
  `intrinsics` is `(16, 6, 3, 3)`, units of pixels.
- Each camera pose is moved into the lidar-keyframe ego:
  sensor → that camera's ego → global → inverse of the lidar ego pose.
  `extrinsics` is `(16, 6, 4, 4)`, `ego_from_camera`. Camera axes are OpenCV
  (x right, y down, z forward). Ego axes are x forward, y left, z up.
- Train split only: color jitter, then a random crop resized back to 224×480.
  The crop shifts the principal point and the resize scales focal length.
  Extrinsics stay put.
- Target comes from the label cache when the npz exists:
  `{cache_dir}/v1.0-trainval/{split}/{token}.npz`. `target` is `(16, 2, 200, 200)`.
  Channel 0 is vehicle, channel 1 is drivable.

### 2. Encoder

`LiftSplatShoot.forward` folds cameras into the batch:

`(16, 6, 3, 224, 480) → (96, 3, 224, 480)`.

`Encoder` applies ImageNet mean and std, runs ResNet-18 through `layer2`
(stride 8), and projects 128 channels to 64 with a 1×1 convolution:

`(96, 3, 224, 480) → (96, 64, 28, 60)`.

BatchNorm stays in eval mode. Its affine weights are frozen. Convolution
weights still train. `Encoder.train()` calls that freeze again, because
`model.train()` would otherwise put BatchNorm back into train mode.

### 3. Lift

`Lift` predicts a depth distribution and a context vector at each feature pixel.

- Depth logits `(96, 44, 28, 60)`, softmax over the 44 bins.
- Context `(96, 64, 28, 60)`.
- Outer product: `context.unsqueeze(2) * depth_prob.unsqueeze(1)`
  → `(96, 64, 44, 28, 60)`.
- View back to cameras: `(16, 6, 64, 44, 28, 60)`.

Bin centers are `1.5, 2.5, …, 44.5` meters, from
`d_min + (i + 0.5) * step`. A single depth would force a hard decision per
pixel. The distribution lets the splat put a fraction of the feature at each
candidate depth, and the loss can move that mass.

### 4. Frustum geometry

`frustum_points` builds one ego-frame point per camera, depth bin, and feature
pixel. Feature pixel `(r, c)` is placed at the center of its stride-8 image
cell, in the same pixel units as the (possibly cropped) intrinsic.

Unprojection, camera frame, meters:

- `x = (u - cx) * depth / fx`
- `y = (v - cy) * depth / fy`
- `z = depth`

Then `ego = ego_from_camera @ [x, y, z, 1]`. Output shape
`(16, 6, 44, 28, 60, 3)`.

### 5. Splat

`splat_to_bev` bins ego x and y:

- row = floor((x - (-50)) / 0.5)
- col = floor((y - (-50)) / 0.5)

Points outside `[0, 200)` are zeroed. Features are permuted
`(16, 6, 64, 44, 28, 60) → (16, 64, 6, 44, 28, 60)` and flattened to
`(16, 64, 6*44*28*60)`. `scatter_add` sums every valid point into its cell.
The BEV tensor is `(16, 64, 200, 200)`. Cells no ray hits stay zero. This is a
sum, not a mean: a cell hit by many frustum points gets a larger magnitude.

### 6. BEV head, loss, metrics

`BEVHead` is two 3×3 GroupNorm convolutions and a 1×1 classifier.
Logits are `(16, 2, 200, 200)`. GroupNorm is used because BatchNorm on the
decoder, with the small batches tried earlier, made train and eval disagree.

`BEVLoss` is BCE with logits. Vehicle `pos_weight` is 5, because empty cells
dominate that map. Drivable `pos_weight` is 1. The weight tensor is shaped
`(1, 2, 1, 1)` so it broadcasts on the class axis. Each class is averaged over
batch and cells, then the two means are added. Focal loss is implemented and
turned off in the configs.

Training logs full-grid IoU at threshold 0.5, and visible-region IoU inside
the union of the six camera ground wedges (`surround_mask`), out to 50 m.
Eval also reports the best threshold on val, radial bands 0–20 / 20–35 /
35–50 m, and day / night / rain slices from the scene description.

The optimizer step uses AdamW, bf16 autocast, and grad clip 1.0. The learning
rate is set from the global step before the forward: 500-step warmup to
2e-4, then cosine decay to 1e-6 at step 35,180.

## Phase 2: backward IPM and the MLP view transformer

Both baselines see only `CAM_FRONT`. Images are `(B, 1, 3, 224, 480)`. The
same frozen ResNet-18 encoder produces `(B, 64, 28, 60)`. The same `BEVHead`
emits `(B, 2, 200, 200)`.

**Backward IPM** (`model.ipm: backward`, the default). Each of the 200×200
cell centers is placed on z = 0 in the ego frame, transformed by
`camera_from_ego`, and projected with the intrinsic. `grid_sample` reads the
feature map at that pixel. Cells behind the camera or outside the image are
zero. Every visible ground cell gets a sample, including cells that no
feature-pixel ray happens to hit.

**Forward IPM** (`model.ipm: forward`) is kept for comparison. Each feature
pixel shoots a ray, intersects z = 0, and the hits are averaged into BEV
cells. On the overfit set that splat reached 54 of 1045 visible vehicle cells.

**MLP view transformer.** The feature width is flipped so image left, which
is ego left, moves toward the high column index. Each image column is
flattened over channels and feature height, `(B, Wf, C*Hf)`, and a linear
layer maps it to `(B, Wf, C, bev_h)`. The result is permuted to
`(B, C, bev_h, Wf)` and bilinearly resized to `(B, C, 200, 200)`. There is no
camera geometry in this map. It can memorize four overfit frames. On trainval
it does not place small vehicles: visible vehicle IoU 0.0507 versus 0.2884
for backward IPM.

IPM beat the view transformer on vehicles because the projection is the true
camera model. The view transformer's higher full-grid drivable IoU
(0.479 vs 0.224) is mostly a learned road prior outside the front camera.
Inside the visible wedge, IPM drivable IoU is higher (0.703 vs 0.652).
Full-grid drivable IoU rewards guessing for a front-only model, which is why
visible-region IoU is reported next to the headline.

## BEV convention

Stored grids, including the `.npz` labels, use:

- row increases with ego forward (+x)
- column increases with ego left (+y)

On the ±50 m grid with 0.5 m cells, ego `(x, y) = (0, 0)` falls in row 100,
column 100. The point 10 m forward and 5 m left falls in

- row = floor((10 - (-50)) / 0.5) = 120
- column = floor((5 - (-50)) / 0.5) = 110

`tests/test_phase2.py::test_box_at_ten_forward_five_left_fills_those_cells`
checks that bin, and checks that a small footprint around it fills rows
120–121 and columns 110–111.

Viewers flip the grid for display only: `utils.bev_vis.display_bev` flips
up-down and left-right so forward is up and ego left is image left. The
stored labels are never flipped. An earlier bug drew the picture mirrored
while the labels were already correct; the fix was the display path.

## Explorer pipeline

`bash scripts/run_phase3_full.sh` runs on the login node. It checks the
dataset layout, the conda interpreter, cached ImageNet weights
(`scripts/check_pretrained_weights.sh`, bash only), and the label manifest
(`tools/check_label_cache.py`). It does not train.

If the manifest is missing or incomplete, it submits a 16-way CPU cache array
and a finalize job. Training chunks wait on that finalize job.

Three 8-hour GPU chunks are chained with `afterany`. Each chunk runs
`scripts/train_phase3.sbatch`, which resumes from `last.pt` when that file
exists. Eval is submitted `afterok` the last chunk. The collector waits
`afterok` on eval, appends `results/results.md`, and copies the run to
`$HOME/lss-results`.

**Walltime.** SLURM sends SIGTERM. The batch script forwards it and waits.
`train.py` sets a stop flag, finishes the current iteration, saves `last.pt`,
and exits 2. The chunk script treats 2 as a resume and does not write `STOP`.
The next `afterany` chunk continues from that checkpoint.

**External cancel.** Same SIGTERM path when the handler runs. Exit 2, 130,
137, or 143 resumes. A hard kill leaves the last `save_every` checkpoint
(every 1000 steps). Cancel does not write `STOP`.

**Real failure.** Any other non-zero exit writes `STOP` and cancels later
chunks. A later chunk that sees `STOP` exits without training. Eval is not
released while `STOP` is present. The launcher refuses to submit until
`STOP` is removed.

**DONE.** The chunk that reaches `train.steps` writes `DONE`, retargets eval
onto itself with `scontrol`, and cancels the spare chunks. Without that
release, eval would wait for the empty spare slots.

Resume state comes from `last.pt` only: step, epoch, batch in epoch,
optimizer, schedule, and RNG. `progress.json` is written every step for the
status tools and can sit ahead of the checkpoint. RNG tensors are restored as
CPU uint8, because `torch.load(..., map_location=cuda)` would otherwise move
them onto the GPU and `torch.set_rng_state` would reject them.

Jobs call `/scratch/$USER/envs/lss/bin/python` with `PYTHONNOUSERSITE=1` and
refuse to run if `sys.prefix` is not that env. GPU nodes have no internet, so
weights are cached before submit.

## Results so far

Phase 2, commit `45c959ab1e7a`, seed 42, `v1.0-trainval/val`, 6019 samples.
Headline is full-grid IoU at threshold 0.5.

| run | vehicle | drivable | vehicle visible | drivable visible |
| --- | --- | --- | --- | --- |
| backward IPM | 0.1148 | 0.2244 | 0.2884 | 0.7027 |
| MLP view transformer | 0.0408 | 0.4786 | 0.0507 | 0.6516 |

How to explain that table:

- Visible vehicle IoU is the fair front-camera comparison. IPM is about 6×
  the view transformer (0.288 vs 0.051). Explicit geometry generalizes.
- Full-grid vehicle IoU is lower than visible IoU because the front camera
  does not see most of the 200×200 grid. On the overfit set, a perfect
  in-wedge prediction still caps full-grid vehicle IoU near 0.737.
- The view transformer's full-grid drivable score is not evidence that it
  understands the road behind the car. Check the visible column.
- Best-threshold columns are tuned on val. They are a calibration check, not
  the headline.
- IPM vehicle IoU is higher at night (0.154) than day (0.114). Count the
  night samples (602) before reading that as a real night advantage.

Phase 3 overfit, 4 mini samples, 2000 steps: vehicle IoU 0.96–1.00, drivable
0.90–0.93, loss 1.43 → 0.05–0.07. That shows the six-camera model can fit
the labels. It is not a generalization result.

Frustum coverage on those same 4 samples, image 128×352: mean vehicle 0.459,
mean drivable 0.469. About 46% of labeled cells receive at least one splat
point. Depth bins stop at 45 m and the grid goes to ±50 m; drivable coverage
beyond 45 m is about 0.08–0.13. The decoder still fills many uncovered cells
on the overfit set, which is why overfit IoU is high despite the gap. On
trainval, that gap is a reason not to expect the decoder to invent distant
structure the splat never wrote.

Phase 3 trainval scores are not recorded yet.

## Interview questions

1. **Why does LSS predict a depth distribution instead of one depth?**
   A pixel does not have a known depth. The categorical distribution puts
   feature mass at every bin, and the splat adds those weighted features into
   BEV cells. A single depth would commit to one cell and could not express
   uncertainty along the ray.

2. **What does the lift multiply, and what is the shape?**
   Context `(B*N, 64, h, w)` times depth probability `(B*N, 44, h, w)` gives
   `(B*N, 64, 44, h, w)`. Each pixel becomes a ray of 44 weighted features.

3. **Why are depth values bin centers rather than bin edges?**
   `depth_bin_centers` uses `d_min + (i + 0.5) * step`, so the 1–45 m range
   is represented by 1.5 m through 44.5 m. The point sits in the middle of
   the meter the bin covers.

4. **Why backward IPM covers more cells than a forward splat.**
   Backward starts from every BEV cell and asks where it lands in the image.
   Forward starts from feature pixels and keeps only the ground cells those
   rays hit. The forward splat reached 54 of 1045 visible vehicle cells;
   backward reaches the visible cells and the overfit visible vehicle IoU
   went from about 0.31 to 0.99.

5. **Why was backbone BatchNorm frozen?**
   With a small batch, BN running stats were noisy and eval IoU collapsed
   (IPM 0.277 train vs 0.002 eval). Freezing BN in eval mode, and using
   GroupNorm in the decoder, makes train and eval see the same normalization.

6. **Does freezing BN freeze the ResNet?**
   No. Convolution weights still require grad. Only BatchNorm stays in eval
   and its scale and bias are not trained.

7. **What is visible-region IoU, and why report it?**
   It is IoU restricted to ground cells the cameras can see, out to 50 m.
   Phase 2 uses the front-camera wedge. Phase 3 uses the union of the six
   wedges. Full-grid IoU stays the headline. Visible IoU shows whether the
   model is right where it has pixels, instead of rewarding guesses in
   unseen cells.

8. **Why can full-grid drivable IoU mislead a front-only model?**
   Most drivable cells are outside the front wedge. A model can score well
   by painting a road prior there. The view transformer did that: full-grid
   drivable 0.479, visible drivable 0.652, while IPM visible drivable was
   0.703.

9. **What is the BEV index of 10 m forward, 5 m left?**
   Row 120, column 110. Row grows with +x, column with +y, origin at
   (-50, -50), cell 0.5 m. The unit test is
   `test_box_at_ten_forward_five_left_fills_those_cells`.

10. **Why flip the BEV only in the viewer?**
    The stored convention is the training convention. Flipping the npz would
    desynchronize labels, splat indices, and metrics. The picture is flipped
    so a person sees forward up and ego left on the left.

11. **How does a camera point reach the keyframe ego?**
    `reference_ego_from_sensor` builds sensor → camera ego → global, then
    applies the inverse of the lidar keyframe ego pose. Each camera has its
    own timestamped ego pose, so the chain cannot stop at the camera ego.

12. **What does a training crop do to the intrinsic?**
    The principal point moves by the crop offset, then focal length and
    principal point scale by the resize back to the network resolution.
    Extrinsics do not change.

13. **Why pos_weight 5 on vehicles only?**
    Vehicle cells are rare, so plain BCE is dominated by empty cells.
    `pos_weight` multiplies the loss on positive vehicle cells. Drivable area
    is common enough that its weight stays 1.

14. **Why is pos_weight shaped `(1, 2, 1, 1)`?**
    A length-2 vector would broadcast against the width dimension. The
    4-D shape lines the two weights up with the class axis.

15. **Why BCE with logits rather than MSE?**
    The targets are binary cell labels. BCE with logits is the matching
    probabilistic loss and is stable in bf16. The head emits logits, not
    probabilities.

16. **What is the learning-rate schedule?**
    Step 0 starts partway up a 500-step linear warmup to 2e-4, then cosine
    decay to 1e-6 at step 35,180. The schedule is stored in `last.pt` so a
    resumed chunk keeps the original horizon even if the new process asks
    for a different step count.

17. **How does resume stay consistent?**
    `last.pt` stores model, optimizer, scaler, epoch, batch in epoch, step,
    schedule, and RNG. The next process restores those fields from `last.pt`
    only. `progress.json` is a status file and is ignored for the restart
    position. The loader skips `batch_in_epoch` batches of the resumed epoch,
    with the shuffle seed `seed + epoch`.

18. **Why did RNG restore fail on GPU?**
    Checkpoints are loaded with `map_location=cuda`, which moves the saved
    CPU ByteTensors onto the GPU. `torch.set_rng_state` requires a CPU
    ByteTensor. Restore now calls `.cpu().to(torch.uint8)` first.

19. **Why does the SIGTERM handler only set a flag?**
    A signal can arrive after `optimizer.step()` and before the step counter
    moves. Saving inside the handler would store new weights with the old
    step. The loop saves after the counters match the update, then exits 2.

20. **What does exit 2 mean to the chunk script?**
    Walltime or a handled cancel. The script does not write `STOP`. The next
    chunk resumes. Exits 130, 137, and 143 are also treated as resumes.
    Other failures write `STOP`.

21. **What does `save_every: 1000` bound?**
    A hard kill can lose the steps since the last periodic save. At about
    1 s/step that is about 17 minutes. Each checkpoint is about 9 MB. A
    handled SIGTERM saves immediately after the current step, so the bound
    matters when the process dies without that save.

22. **Why cancel spare chunks when DONE appears?**
    The launcher queues three 8-hour slots so a walltime can resume. After
    the step budget is finished, those spare jobs would otherwise hold eval
    until they start and exit. The finishing chunk retargets eval onto
    itself and cancels the spares.

23. **Why is the weight check written in bash?**
    The login node kills heavy Python. GPU nodes cannot download. The
    launcher checks that the cached `.pth` exists and that its sha256 starts
    with the hash in the torchvision filename, without starting Python.

24. **Why the absolute interpreter path?**
    A job inherits the launch shell. Plain `python` can resolve to the
    module interpreter or `~/.local`. The scripts call the env binary,
    set `PYTHONNOUSERSITE=1`, and fail if `sys.prefix` is wrong.

25. **Why can Phase 3 overfit IoU be high when coverage is about 46%?**
    Coverage counts labeled cells that receive a splat point. The decoder
    convolves over the BEV grid, so it can fill a neighbor that the splat
    left empty. That works on four memorized frames. It is not evidence that
    uncovered cells will be correct on val.

26. **Why does the splat sum rather than average?**
    `scatter_add` adds every valid frustum feature. A cell seen by more
    cameras or more depth mass gets a larger value. The decoder learns from
    that. The older forward IPM averaged, because many pixels could land in
    one ground cell and a sum would depend on the hit count.

27. **What would you try next to raise IoU?**
    Phase 3 trainval IoU first, then compare visible vehicle IoU with the
    Phase 2 IPM 0.288. If distant cells are weak, the 45 m depth cap versus
    the 50 m grid is the first geometry suspect. Other levers already in the
    plan: more cameras are already used; later phases add resolution,
    temporal fusion, and failure mining by distance and weather. Do not tune
    the headline threshold on val.

28. **Why is the view transformer width flipped?**
    Image left is ego +y, and BEV columns grow with ego +y. Without the
    flip, the left side of the picture would land on the low column index,
    opposite the labels.

29. **What does an empty union do to IoU?**
    `iou_from_counts` returns 1 when a class has no positives and no
    predictions. A slice with no vehicles does not become a zero by
    dividing 0/0.

30. **Why are mini and trainval label caches separate?**
    The path includes the dataset version. A complete
    `v1.0-trainval` manifest does not satisfy a `v1.0-mini` config. The
    miss warning prints the first token only, and the loader is rebuilt
    each epoch, so the same warning repeats.

## Open questions

These are notes from reading the code for this walkthrough. None of them
were changed.

- `train.py` `handle_signal`: a second SIGTERM or SIGINT calls
  `SystemExit(2)` immediately and does not save. The first signal is
  supposed to finish the iteration and save. If the second signal arrives
  before that save, the process can exit 2 with `last.pt` still at the
  previous `save_every` step. The chunk script treats exit 2 as a resume,
  so training continues, but the steps since the last periodic save can be
  lost.
- `utils/results.py` `PREAMBLE`: the results table says `visible` is the
  front-camera ground wedge. Phase 3 eval uses the union of the six camera
  wedges. The Phase 2 rows match the sentence. A Phase 3 row would not.
- `tools/check_label_cache.py` module docstring still says "Phase 2".
  `scripts/run_phase3_full.sh` calls the same checker for the trainval
  manifest.
- `models/splat.py` `splat_to_bev`: invalid points are clamped into cell
  `(0, 0)` or the last cell and then multiplied by zero before
  `scatter_add`. The multiply is what keeps them from changing the canvas.
  The clamp exists so the scatter index stays in range.
- `eval.py` loads the checkpoint with `map_location` set to the eval device.
  Eval does not restore RNG, so the CUDA RNG move that broke training resume
  does not affect scoring. It would matter if eval later started restoring
  RNG through the same load path.
- `models/splat.py` `frustum_points` builds pixel centers and the unprojection
  in `intrinsics.dtype`. `models/ipm.py` forces that geometry to fp32 because
  AMP reduced precision jittered the ray-plane hit. Training wraps the LSS
  forward in bf16 autocast. The dataset stores intrinsics as float32, but
  this path does not force fp32 the way IPM does.
- `models/lss.py` `default_intrinsics` sets `fy` to `0.8 * width`, the same
  value as `fx`, while `cy` is `height / 2`. That matrix is only the dummy K
  for a CPU smoke test. Real runs use the scaled camera intrinsic.
- `models/encoder.py` `_efficientnet_stride8` stops when both probe axes are
  at most 8, then checks only `hidden.shape[-1] != 8`. The probe is square,
  so a height that undershot 8 would not be rejected by that last check.
- `data/bev.py` `_fill` rounds continuous row and column before
  `cv2.fillPoly`. `data/geometry.py` `ego_xy_to_bev_rc` floors the same ego
  x/y. The unit test locks both paths.
- `data/dataset.py` keeps `vehicle_categories=None` and
  `min_visibility=None` when those arguments are omitted. `category_allowed`
  then keeps every `vehicle.*` name, including bikes, and a None visibility
  floor keeps every level. `_spec()` still records `VEHICLE_CATEGORIES` and
  visibility 1. Cache writes refuse the omitted values. Training configs pass
  the category list and `min_visibility: 2`.
- `tools/visualize.py` builds `NuScenesBEVDataset` without categories,
  `min_visibility`, or `cache_dir`. The PNG can therefore keep bikes and
  visibility-1 boxes, and it rasterizes instead of reading the training
  cache. `tools/visualize_alignment.py` passes those label fields.
- `data/dataset.py` `_drivable_polygons` lifts each map ring with global
  `z = 0`, transforms into the keyframe ego, and drops ego z. Vehicle boxes
  use the 3D bottom corners. Ego pitch or roll can move a z = 0 map point in
  ego xy.
- `tools/collect_phase2_results.py` rewrites `results/results.md` from the
  two Phase 2 JSON files. `tools/collect_phase3_results.py` appends. A later
  Phase 2 collect would drop an appended Phase 3 row.
- `tools/frustum_coverage.py` prints `grid ±50 m` even when the config bounds
  differ. The current Phase 3 configs use ±50 m.
- `utils/schedule.py` rejects `min_lr < 0` and allows `min_lr == 0`, while
  the error text says learning rates must be positive. The recorded configs
  use `1e-6`.
- `scripts/run_phase3_full.sh` checks that `samples/CAM_FRONT` and
  `samples/CAM_BACK` exist. It does not check the other four camera
  directories.
- `scripts/train_gpu.sbatch` runs `train.py` in the foreground and has no
  SIGTERM trap. Phase 2 and Phase 3 chunk scripts forward SIGTERM and wait
  for the save. `train.py` still saves on SIGTERM if that signal reaches the
  Python process.
- `scripts/sync_wandb.sh` default directories are the two Phase 2 wandb
  folders. A Phase 3 offline run has to be passed as an extra argument.
- `scripts/smoke_cuda.sh` uses `python` from PATH, or `python3`. It does not
  source `scripts/use_lss_python.sh`.
- `tests/test_phase2.py` `test_results_table_appends_a_row` asserts that
  `HEADER` appears in the repo file `results/results.md`, not only in the
  temporary table the test writes.
