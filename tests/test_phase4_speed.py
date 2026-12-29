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
