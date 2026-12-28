"""Phase 4 fixes: fp32 geometry, label convention, results merge, chunk history."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.bev import rasterize_bev
from data.geometry import ego_xy_to_bev_rc
from models.splat import frustum_points, splat_to_bev
from train import load_chunk_history, write_chunk_record
from utils.config import load_config
from utils.results import HEADER, merge_results_table, result_row

BOUNDS = (-50.0, 50.0, 0.5)


def _payload(run: str, vehicle: float) -> dict:
    return {
        "when": "2026-12-26 00:00:00 EST",
        "run": run,
        "model": "lss",
        "split": "v1.0-trainval/val",
        "iou_0.5": {"vehicle": vehicle, "drivable": 0.5},
        "iou_visible_0.5": {"vehicle": vehicle, "drivable": 0.5},
        "best_threshold": {
            "vehicle": {"threshold": 0.5, "iou": vehicle},
            "drivable": {"threshold": 0.5, "iou": 0.5},
        },
        "distance_iou_0.5": {
            "0-20": {"vehicle": vehicle, "drivable": 0.5},
            "20-35": {"vehicle": vehicle, "drivable": 0.5},
            "35-50": {"vehicle": vehicle, "drivable": 0.5},
        },
        "condition_iou_0.5": {},
        "commit": "a8b0fbe",
        "seed": 42,
    }


def test_frustum_and_splat_stay_fp32_inside_bf16_autocast():
    intrinsics = torch.eye(3).view(1, 1, 3, 3).repeat(1, 1, 1, 1)
    intrinsics[..., 0, 0] = 200.0
    intrinsics[..., 1, 1] = 200.0
    intrinsics[..., 0, 2] = 40.0
    intrinsics[..., 1, 2] = 20.0
    extrinsics = torch.eye(4).view(1, 1, 4, 4)
    depth = torch.tensor([10.0, 20.0, 40.0])
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        points = frustum_points(intrinsics, extrinsics, depth, (4, 6), (32, 48))
        features = torch.ones(1, 1, 2, 3, 4, 6)
        canvas = splat_to_bev(features, points, BOUNDS, BOUNDS)
    assert points.dtype == torch.float32
    assert canvas.dtype == torch.float32
    plain = frustum_points(intrinsics.float(), extrinsics.float(), depth.float(), (4, 6), (32, 48))
    torch.testing.assert_close(points, plain)


def test_cell_center_raster_matches_floor_binning():
    row, col = ego_xy_to_bev_rc(np.array([[10.0, 5.0]]), BOUNDS, BOUNDS)
    assert int(row[0]) == 120 and int(col[0]) == 110
    footprint = np.array([[10.05, 5.05], [10.45, 5.05], [10.45, 5.45], [10.05, 5.45]], dtype=np.float64)
    filled = np.argwhere(rasterize_bev([footprint], [], [], BOUNDS, BOUNDS)[0] > 0.5)
    assert filled.tolist() == [[120, 110]]
    phase4 = load_config(ROOT / "configs" / "phase4_lss.yaml")
    phase3 = load_config(ROOT / "configs" / "phase3_lss.yaml")
    assert phase4["labels"]["raster"] == "cell_center"
    assert phase4["labels"]["cache_dir"] != phase3["labels"]["cache_dir"]
    assert phase3["labels"]["raster"] == "round"


def test_results_merge_keeps_a_phase3_row(tmp_path):
    table = tmp_path / "results.md"
    table.write_text("# Results\n\n" + HEADER + result_row(_payload("phase3-lss-resnet18", 0.2650)))
    merge_results_table(table, [_payload("phase2-ipm-resnet18", 0.1148)])
    text = table.read_text()
    assert "phase3-lss-resnet18" in text
    assert "phase2-ipm-resnet18" in text
    merge_results_table(table, [_payload("phase3-lss-resnet18", 0.2700)])
    text = table.read_text()
    assert text.count("phase3-lss-resnet18") == 1
    assert "0.2700" in text
    assert "phase2-ipm-resnet18" in text


def test_chunk_history_appends(tmp_path):
    path = tmp_path / "chunk.json"
    first = {
        "slurm_job_id": "1",
        "start_step": 0,
        "end_step": 10,
        "commit": "aaa",
        "started": "t0",
        "ended": "t1",
        "exit_reason": "exit 2",
    }
    write_chunk_record(path, [first], first)
    history = load_chunk_history(path)
    second = {
        "slurm_job_id": "2",
        "start_step": 10,
        "end_step": 20,
        "commit": "bbb",
        "started": "t2",
        "ended": "t3",
        "exit_reason": "done",
    }
    history.append(second)
    write_chunk_record(path, history, second)
    saved = json.loads(path.read_text())
    assert saved["slurm_job_id"] == "2"
    assert saved["step"] == 10
    assert [entry["slurm_job_id"] for entry in saved["history"]] == ["1", "2"]
    assert saved["history"][0]["exit_reason"] == "exit 2"
    assert saved["history"][1]["commit"] == "bbb"


def test_phase4_scripts_and_encoder_checks():
    encoder = (ROOT / "models" / "encoder.py").read_text()
    assert "hidden.shape[-2] != 64 // 8 or hidden.shape[-1] != 64 // 8" in encoder
    visualize = (ROOT / "tools" / "visualize.py").read_text()
    assert "min_visibility" in visualize
    assert "vehicle_categories" in visualize
    sync = (ROOT / "scripts" / "sync_wandb.sh").read_text()
    assert "lss-phase3/wandb" in sync
    assert "lss-phase4/wandb" in sync
    smoke = (ROOT / "scripts" / "smoke_cuda.sh").read_text()
    assert "PYTHONNOUSERSITE=1" in smoke
    assert "/scratch/${USER}/envs/lss}/bin/python" in smoke
    launcher = (ROOT / "scripts" / "run_phase3_full.sh").read_text()
    assert "CHUNKS=5" in launcher
    for camera in (
        "CAM_FRONT",
        "CAM_FRONT_RIGHT",
        "CAM_FRONT_LEFT",
        "CAM_BACK",
        "CAM_BACK_LEFT",
        "CAM_BACK_RIGHT",
    ):
        assert camera in launcher
    legacy = (ROOT / "scripts" / "train_gpu.sbatch").read_text()
    assert "Legacy Phase 1" in legacy
    assert "kill -TERM" in legacy
    splat = (ROOT / "models" / "splat.py").read_text()
    assert "enabled=False" in splat
    launcher = (ROOT / "scripts" / "run_phase4_full.sh").read_text()
    assert "check_label_cache.py" in launcher
    assert "cache_phase4.sbatch" in launcher
    assert "finalize_phase4_cache.sbatch" in launcher
    assert "configs/phase4_lss.yaml" in launcher
    assert "lss-bev-cache-cell" in (ROOT / "configs" / "phase4_lss.yaml").read_text()
    assert "train.py" not in launcher
    assert "eval.py" not in launcher
    assert launcher.index("check_pretrained_weights.sh") < launcher.index("sbatch --parsable")
    cache = (ROOT / "scripts" / "cache_phase4.sbatch").read_text()
    assert "configs/phase4_lss.yaml" in cache
    assert "phase2_front.yaml" not in cache
    assert "--array=0-15%8" in cache
    subprocess = __import__("subprocess")
    subprocess.check_call(["bash", "-n", "scripts/run_phase4_full.sh"], cwd=ROOT)
    subprocess.check_call(["bash", "-n", "scripts/cache_phase4.sbatch"], cwd=ROOT)
    subprocess.check_call(["bash", "-n", "scripts/finalize_phase4_cache.sbatch"], cwd=ROOT)
    subprocess.check_call(["bash", "-n", "scripts/profile_loader.sbatch"], cwd=ROOT)
