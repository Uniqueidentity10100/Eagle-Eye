"""Phase 4 profiler, opt-in speedups, and loader defaults."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import NuScenesBEVDataset
from data.layout import CAMERAS
from models.lift import Lift
from models.lss import LiftSplatShoot, build_model, default_extrinsics, default_intrinsics
from models.speedups import maybe_compile
from models.splat import SPLAT_METHODS, feature_pixel_centers, frustum_points, splat_to_bev
from tools.profile_train_step import inspect_static_offenders
from utils.config import load_config

BOUNDS = (-50.0, 50.0, 0.5)
MINI_ROOT = Path("/Users/arunachalamthyagarajan/Desktop/Eagle Eye/nuscenes-data")


def test_opt_in_splats_match_scatter_add():
    torch.manual_seed(0)
    features = torch.randn(2, 6, 4, 3, 4, 6)
    points = torch.randn(2, 6, 3, 4, 6, 3) * 20.0
    baseline = splat_to_bev(features, points, BOUNDS, BOUNDS, method="scatter_add")
    for method in SPLAT_METHODS:
        other = splat_to_bev(features, points, BOUNDS, BOUNDS, method=method)
        torch.testing.assert_close(other, baseline, atol=1e-4, rtol=1e-4)


def test_cached_pixel_grid_matches_fresh_frustum_when_intrinsics_change():
    torch.manual_seed(1)
    depth = torch.tensor([5.0, 12.0, 20.0])
    extrinsics = default_extrinsics(1, 6, torch.device("cpu"), torch.float32)
    grid = feature_pixel_centers((4, 8), (32, 64), torch.device("cpu"))
    first = default_intrinsics(1, 6, 32, 64, torch.device("cpu"), torch.float32)
    second = first.clone()
    second[..., 0, 0] *= 1.1
    second[..., 0, 2] -= 3.0
    for intrinsic in (first, second):
        fresh = frustum_points(intrinsic, extrinsics, depth, (4, 8), (32, 64))
        cached = frustum_points(intrinsic, extrinsics, depth, (4, 8), (32, 64), pixel_grid=grid)
        torch.testing.assert_close(cached, fresh)
    moved = frustum_points(second, extrinsics, depth, (4, 8), (32, 64), pixel_grid=grid)
    original = frustum_points(first, extrinsics, depth, (4, 8), (32, 64), pixel_grid=grid)
    assert float((moved - original).abs().max()) > 0.0


def test_fused_lift_channels_last_and_compile_match_baseline():
    torch.manual_seed(2)
    features = torch.randn(2, 8, 4, 6)
    plain = Lift(8, 8, 3, fused=False)
    fused = Lift(8, 8, 3, fused=True)
    fused.load_state_dict(plain.state_dict())
    torch.testing.assert_close(fused(features), plain(features), atol=1e-5, rtol=1e-5)

    kwargs = dict(
        x_bound=BOUNDS,
        y_bound=BOUNDS,
        d_bound=(1.0, 5.0, 1.0),
        backbone_channels=8,
        context_channels=8,
        backbone="tiny",
    )
    images = torch.randn(1, 6, 3, 32, 64)
    baseline = LiftSplatShoot(**kwargs)
    baseline.eval()
    with torch.no_grad():
        reference = baseline(images)

    channels = LiftSplatShoot(**kwargs, channels_last=True)
    channels.load_state_dict(baseline.state_dict())
    channels.eval()
    with torch.no_grad():
        torch.testing.assert_close(channels(images), reference, atol=5e-3, rtol=5e-3)

    cached = LiftSplatShoot(**kwargs, cache_frustum_grid=True, splat_method="index_add", fused_lift=True)
    cached.load_state_dict(baseline.state_dict())
    cached.eval()
    with torch.no_grad():
        torch.testing.assert_close(cached(images), reference, atol=1e-4, rtol=1e-4)

    compiled = maybe_compile(baseline, True, backend="eager")
    with torch.no_grad():
        torch.testing.assert_close(compiled(images), reference, atol=1e-4, rtol=1e-4)


def test_phase4_defaults_keep_reference_math_and_raise_loader_cpus():
    phase4 = load_config(ROOT / "configs" / "phase4_lss.yaml")
    phase3 = load_config(ROOT / "configs" / "phase3_lss.yaml")
    assert phase4["data"]["num_workers"] == 8
    assert phase3["data"]["num_workers"] == 6
    assert "jpeg_decode" not in phase4["data"]
    assert "splat" not in phase4["model"]
    assert "compile" not in phase4["model"]
    assert "channels_last" not in (phase4.get("train") or {})
    model = build_model({**phase4, "model": {**phase4["model"], "pretrained": False}})
    assert model.splat.method == "scatter_add"
    assert model.splat.cache_frustum_grid is False
    assert model.lift.fused is False
    launcher = (ROOT / "scripts" / "run_phase4_full.sh").read_text()
    assert "--cpus-per-task=16" in launcher
    phase3_sbatch = (ROOT / "scripts" / "train_phase3.sbatch").read_text()
    assert "#SBATCH --cpus-per-task=8" in phase3_sbatch
    phase3_launch = (ROOT / "scripts" / "run_phase3_full.sh").read_text()
    assert "--cpus-per-task=16" not in phase3_launch
    profile = (ROOT / "scripts" / "profile_train_step.sbatch").read_text()
    assert "gpu-short" in profile
    assert "use_lss_python.sh" in profile
    assert "profile_train_step.py" in profile
    assert "--mem=64G" in profile
    assert "--time=02:00:00" in profile
    assert "--speedups" in profile
    tool = (ROOT / "tools" / "profile_train_step.py").read_text()
    assert "prepare_checkpoint_dir" not in tool
    assert "save_checkpoint" not in tool
    assert '("channels_last", {"channels_last": True})' in tool
    assert '("compile", {"compile": True})' in tool
    assert "speedup {name} failed" in tool
    assert "cumsum" not in tool
    assert "sort_scatter" not in tool
    assert "default vs default noise floor" in tool
    splat = (ROOT / "models" / "splat.py").read_text()
    assert "cumsum" not in splat
    assert "sort_scatter" not in splat
    findings = inspect_static_offenders()
    joined = "\n".join(findings)
    assert "utils/visibility.py" in joined
    assert "float(loss)" in joined


def test_profile_train_step_cpu_smoke(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [
            sys.executable,
            "tools/profile_train_step.py",
            "--dummy",
            "--device",
            "cpu",
            "--tiny",
            "--batch-size",
            "1",
            "--image-size",
            "32",
            "64",
            "--steps",
            "1",
            "--warmup",
            "1",
            "--preload",
            "1",
            "--no-profiler",
        ],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "checkpoint writes disabled" in result.stdout
    assert "stage mean ms" in result.stdout
    assert "logging_iou_ms" in result.stdout
    assert "static CPU/sync offenders" in result.stdout
    assert list(tmp_path.iterdir()) == []


def test_reduced_jpeg_decode_difference_and_intrinsics():
    if not (MINI_ROOT / "v1.0-mini").is_dir():
        return
    common = dict(
        root=str(MINI_ROOT),
        version="v1.0-mini",
        split="val",
        cameras=CAMERAS,
        image_size=(224, 480),
        max_samples=2,
        raster="round",
    )
    full = NuScenesBEVDataset(**common, jpeg_decode="full")
    reduced = NuScenesBEVDataset(**common, jpeg_decode="reduced")
    means = []
    maxes = []
    for index in range(len(full)):
        left = full[index]
        right = reduced[index]
        delta = (left["images"] - right["images"]).abs()
        means.append(float(delta.mean()))
        maxes.append(float(delta.max()))
        torch.testing.assert_close(left["intrinsics"], right["intrinsics"])
        assert left["images"].shape == right["images"].shape == (6, 3, 224, 480)
    mean_abs = float(np.mean(means))
    max_abs = float(np.max(maxes))
    # Half-resolution decode then resize is close in the mean and can differ
    # by about 0.25 on a few high-contrast pixels.
    assert mean_abs < 0.02
    assert max_abs < 0.40
    assert max_abs > 0.0


def test_loss_buffers_match_the_previous_per_step_weights():
    from utils.loss import BEVLoss

    torch.manual_seed(0)
    logits = torch.randn(2, 2, 4, 4)
    target = torch.rand(2, 2, 4, 4)
    criterion = BEVLoss(pos_weight_vehicle=5.0, vehicle_weight=1.0, drivable_weight=1.0)
    assert "pos_weight" in dict(criterion.named_buffers())
    assert "class_weights" in dict(criterion.named_buffers())
    pos_weight = logits.new_tensor([5.0, 1.0]).view(1, 2, 1, 1)
    per_cell = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, target, pos_weight=pos_weight, reduction="none"
    )
    expected = (per_cell.mean(dim=(0, 2, 3)) * logits.new_tensor([1.0, 1.0])).sum()
    torch.testing.assert_close(criterion(logits, target), expected)


def test_finite_guard_records_a_nan_until_the_next_check():
    from train import FiniteLossGuard

    guard = FiniteLossGuard(torch.device("cpu"))
    guard.observe(torch.tensor(1.25))
    guard.check()
    guard.observe(torch.tensor(float("nan")))
    guard.observe(torch.tensor(0.5))
    try:
        guard.check()
        raise AssertionError("a non-finite loss was skipped")
    except RuntimeError as exc:
        assert "non-finite" in str(exc)


def test_gpu_visibility_matches_the_host_reference():
    import numpy as np
    from models.ipm import pixels_to_ground
    from utils.visibility import frustum_mask

    pose = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    intrinsic = torch.tensor(
        [[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    image_hw = (80, 100)

    def host_line(u):
        rows = torch.linspace(float(image_hw[0] - 1), 0.0, 24)
        cols = torch.full((24,), float(u))
        xy, valid = pixels_to_ground(torch.stack((cols, rows), dim=-1), intrinsic, pose)
        hits = xy.detach().cpu().numpy()[valid.detach().cpu().numpy()]
        if len(hits) < 2:
            return None
        return hits[0].astype(np.float64), hits[-1].astype(np.float64)

    def cross(origin, toward, point):
        direction = toward - origin
        delta = point - origin
        return direction[0] * delta[..., 1] - direction[1] * delta[..., 0]

    rows = cols_n = 200
    x_center = -50.0 + (np.arange(rows) + 0.5) * 0.5
    y_center = -50.0 + (np.arange(cols_n) + 0.5) * 0.5
    xx, yy = np.meshgrid(x_center, y_center, indexing="ij")
    centers = np.stack([xx, yy], axis=-1)
    radius = np.hypot(xx, yy)
    left = host_line(0.0)
    right = host_line(99.0)
    center = host_line(49.5)
    left_sign = float(cross(left[0], left[1], center[0]))
    right_sign = float(cross(right[0], right[1], center[0]))
    between = (cross(left[0], left[1], centers) * left_sign >= 0.0) & (
        cross(right[0], right[1], centers) * right_sign >= 0.0
    )
    flat = centers.reshape(-1, 2)
    homo = np.concatenate([flat, np.zeros((flat.shape[0], 1)), np.ones((flat.shape[0], 1))], axis=1)
    camera_from_ego = np.linalg.inv(pose.numpy().astype(np.float64))
    depth = (camera_from_ego @ homo.T)[2].reshape(rows, cols_n)
    reference = between & (depth > 0.1) & (radius <= 50.0 + 1e-6)
    got = frustum_mask(intrinsic, pose, image_hw, BOUNDS, BOUNDS)[0].cpu().numpy()
    assert got.shape == reference.shape
    assert np.array_equal(got, reference)


def test_default_noise_floor_and_agreement_limit():
    from tools.profile_train_step import agreement_limit, measure_default_noise_floor
    from utils.synthetic import synthetic_batch

    cfg = load_config(ROOT / "configs" / "debug.yaml")
    cfg["model"]["backbone"] = "tiny"
    cfg["model"]["pretrained"] = False
    cfg["model"]["channels"] = 8
    cfg["model"]["context_channels"] = 8
    cfg["data"]["image_size"] = [32, 64]
    cfg["train"]["batch_size"] = 1
    batch = synthetic_batch(cfg, torch.device("cpu"))
    packed = tuple(item.cpu() for item in batch)
    floor = measure_default_noise_floor(cfg, packed, torch.device("cpu"), False, None)
    assert floor["output_max_abs"] >= 0.0
    assert floor["grad_max_abs"] >= 0.0
    assert agreement_limit(0.0) == 1e-5
    assert agreement_limit(1e-3) == 5e-3


def test_throughput_job_stays_off_the_real_phase4_run():
    import subprocess

    script = (ROOT / "scripts" / "throughput_phase4.sbatch").read_text()
    assert "gpu-short" in script
    assert "--cpus-per-task=16" in script
    assert "lss-phase4-throughput" in script
    assert "9c45dbc" in script
    assert "results/results.md" in script
    assert "lss-results" in script
    assert "worktree add" in script
    assert "trap cleanup EXIT" in script
    assert "collect_phase3" not in script
    helper = (ROOT / "tools" / "measure_train_throughput.py").read_text()
    assert "refuse_real_run" in helper
    from tools.measure_train_throughput import refuse_real_run

    try:
        refuse_real_run(Path("/scratch/user/lss-phase4"))
        raise AssertionError("the real Phase 4 dir was accepted")
    except SystemExit as exc:
        assert "Phase 4" in str(exc)
    try:
        refuse_real_run(Path.home() / "lss-results" / "phase4")
        raise AssertionError("the archive dir was accepted")
    except SystemExit as exc:
        assert "archive" in str(exc) or "lss-results" in str(exc)
    refuse_real_run(Path("/scratch/user/lss-phase4-throughput-1/after-full"))
    subprocess.check_call(["bash", "-n", "scripts/throughput_phase4.sbatch"], cwd=ROOT)
