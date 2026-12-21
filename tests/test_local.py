"""Local Mac run helpers. No nuScenes files and no SLURM."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import torch

from data.subset import blob_label, parse_blobs, subset_name
from utils.config import load_config
from utils.device import amp_settings, pin_memory, select_device
from utils.results import HEADER, result_row

ROOT = Path(__file__).resolve().parents[1]


def test_parse_blobs_accepts_ranges_and_lists():
    assert parse_blobs("1-2") == [1, 2]
    assert parse_blobs("1,2") == [1, 2]
    assert parse_blobs([2, 1, 2]) == [1, 2]
    assert parse_blobs(None) is None
    assert blob_label([1, 2]) == "blobs-1-2"
    try:
        parse_blobs("0")
    except ValueError:
        pass
    else:
        raise AssertionError("blob 0 was accepted")


def test_local_configs_are_small_and_marked():
    ipm = load_config(ROOT / "configs" / "phase2_local.yaml")
    view = load_config(ROOT / "configs" / "phase2_local_view.yaml")
    assert ipm["run"]["local"] is True
    assert view["run"]["local"] is True
    assert ipm["model"]["kind"] == "ipm"
    assert view["model"]["kind"] == "view_transform"
    assert ipm["data"]["version"] == view["data"]["version"] == "v1.0-mini"
    assert ipm["data"]["image_size"] == [128, 352]
    assert ipm["train"]["batch_size"] == 2
    assert ipm["data"]["num_workers"] == 0
    assert ipm["train"]["steps"] == 4000
    assert ipm["train"]["save_every"] == 25
    assert ipm["train"]["estimate_after_steps"] == 50
    assert ipm["train"]["save_epochs"] is False
    assert ipm["data"]["require_present_files"] is True
    assert subset_name(ipm).startswith("v1.0-mini")


def test_local_env_overrides_switch_to_trainval_blobs(monkeypatch):
    monkeypatch.setenv("LSS_LOCAL_BLOBS", "1-2")
    monkeypatch.setenv("LSS_MAX_VAL_SAMPLES", "8")
    monkeypatch.setenv("LSS_LOCAL_STEPS", "12")
    cfg = load_config(ROOT / "configs" / "phase2_local.yaml")
    assert cfg["data"]["version"] == "v1.0-trainval"
    assert cfg["data"]["blobs"] == [1, 2]
    assert cfg["data"]["max_val_samples"] == 8
    assert cfg["train"]["steps"] == 12
    cluster = load_config(ROOT / "configs" / "phase2_front.yaml")
    assert cluster["data"]["version"] == "v1.0-trainval"
    assert cluster["data"].get("blobs") is None
    assert cluster["train"]["steps"] == 35180


def test_cluster_config_ignores_local_env(monkeypatch):
    monkeypatch.setenv("LSS_LOCAL_BLOBS", "1-2")
    monkeypatch.setenv("LSS_LOCAL_STEPS", "12")
    cfg = load_config(ROOT / "configs" / "phase2_front.yaml")
    assert cfg["train"]["steps"] == 35180
    assert cfg["data"].get("blobs") in (None, [])


def test_select_device_prefers_cuda_then_mps_then_cpu():
    device = select_device()
    if torch.cuda.is_available():
        assert device.type == "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        assert device.type == "mps"
    else:
        assert device.type == "cpu"
    assert pin_memory() is bool(torch.cuda.is_available())


def test_amp_falls_back_when_the_device_cannot_use_it():
    cfg = load_config(ROOT / "configs" / "phase2_local.yaml")
    amp, dtype = amp_settings(cfg, torch.device("cpu"))
    assert amp is False
    assert dtype is None
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        amp, dtype = amp_settings(cfg, torch.device("mps"))
        if amp:
            assert dtype in (torch.bfloat16, torch.float16)
        else:
            assert dtype is None


def test_local_result_row_keeps_columns_and_marks_the_run():
    payload = {
        "when": "2026-12-21 13:00:00 EST",
        "run": "phase2-local-ipm",
        "model": "ipm",
        "split": "v1.0-mini/val",
        "local": True,
        "device": "mps",
        "data_subset": "v1.0-mini present-files",
        "iou_0.5": {"vehicle": 0.2, "drivable": 0.5},
        "iou_visible_0.5": {"vehicle": 0.4, "drivable": 0.7},
        "best_threshold": {
            "vehicle": {"threshold": 0.4, "iou": 0.22},
            "drivable": {"threshold": 0.5, "iou": 0.5},
        },
        "distance_iou_0.5": {
            "0-20": {"vehicle": 0.3, "drivable": 0.6},
            "20-35": {"vehicle": 0.2, "drivable": 0.4},
            "35-50": {"vehicle": 0.1, "drivable": 0.2},
        },
        "condition_iou_0.5": {
            "day": {"vehicle": 0.21, "drivable": 0.51, "samples": 3},
            "night": {"vehicle": 0.11, "drivable": 0.22, "samples": 1},
            "rain": {"vehicle": 0.05, "drivable": 0.12, "samples": 1},
        },
        "commit": "abc123def4567890",
        "seed": 42,
    }
    row = result_row(payload)
    assert row.count("|") == HEADER.splitlines()[0].count("|")
    assert "phase2-local-ipm [local mps v1.0-mini present-files]" in row
    assert "v1.0-mini/val [local]" in row
    cluster = dict(payload)
    cluster["local"] = False
    cluster["run"] = "phase2-ipm-resnet18"
    cluster_row = result_row(cluster)
    assert "[local" not in cluster_row
    assert "phase2-ipm-resnet18" in cluster_row


def test_local_scripts_parse_and_do_not_submit_slurm():
    launcher = (ROOT / "scripts" / "run_phase2_local.sh").read_text()
    assert "sbatch" not in launcher
    assert "train.py" in launcher
    assert "precompute_labels.py" in launcher
    assert "collect_phase2_results.py" in launcher
    for name in ("scripts/run_phase2_local.sh", "scripts/status_phase2_local.sh"):
        subprocess.check_call(["bash", "-n", name], cwd=ROOT)
    cluster = (ROOT / "scripts" / "run_phase2_full.sh").read_text()
    assert "sbatch" in cluster
    assert "train.py" not in cluster


def test_dummy_front_step_runs_on_the_local_device(tmp_path):
    env = os.environ.copy()
    env["CHECKPOINT_DIR"] = str(tmp_path)
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    subprocess.check_call(
        [
            sys.executable,
            "train.py",
            "--config",
            "configs/phase2_debug.yaml",
            "--dummy",
            "--steps",
            "1",
            "--no-resume",
        ],
        cwd=ROOT,
        env=env,
    )
    subprocess.check_call(
        [sys.executable, "eval.py", "--config", "configs/phase2_debug.yaml", "--dummy"],
        cwd=ROOT,
        env=env,
    )
    assert (tmp_path / "last.pt").is_file()
