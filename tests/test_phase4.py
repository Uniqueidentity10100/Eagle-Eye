"""Phase 4 fixes: fp32 geometry, label convention, results merge, chunk history."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.bev import rasterize_bev
from data.cache import assert_meta, label_spec, meta_path, read_meta, write_meta
from data.geometry import ego_xy_to_bev_rc
from models.splat import frustum_points, splat_to_bev
from train import load_chunk_history, write_chunk_record
from utils.config import load_config
from utils.results import HEADER, filesystem_slug, merge_results_table, result_row, run_file_slug, write_results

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


def test_results_merge_keeps_notes_after_the_table_and_appends_inside_it(tmp_path):
    table = tmp_path / "results.md"
    note = "Phase 3 provenance: steps 0-4000 ran on 11aa216, steps 4000-35180 on a8b0fbe (resume plumbing fix only).\n"
    table.write_text(
        "# Results\n\n"
        + HEADER
        + result_row(_payload("phase3-lss-resnet18", 0.2650))
        + "\n"
        + note
    )
    merge_results_table(table, [_payload("phase3-lss-resnet18 rescored, cell-center labels", 0.2631)])
    text = table.read_text()
    assert note.strip() in text
    table_end = text.index(note.strip())
    assert "phase3-lss-resnet18 rescored, cell-center labels" in text[:table_end]
    assert text.index("| phase3-lss-resnet18 |") < text.index("rescored, cell-center labels")
    merge_results_table(table, [_payload("phase4-lss-resnet18", 0.2800)])
    text = table.read_text()
    assert note.strip() in text
    assert text.index("phase4-lss-resnet18") < text.index(note.strip())
    repo_table = (ROOT / "results" / "results.md").read_text()
    assert "| 2026-12-25 10:39:48 | phase3-lss-resnet18 | lss | v1.0-trainval/val | 0.2650 | 0.5258 |" in repo_table
    assert "| 2026-12-29 04:42:07 | phase3-lss-resnet18 rescored, cell-center labels |" in repo_table
    assert "| 2026-12-29 10:40:24 | phase4-lss-resnet18 | lss | v1.0-trainval/val | 0.2664 | 0.5228 |" in repo_table
    assert "Phase 4 reference drivable by distance: 0.7650 / 0.6102 / 0.4271" in repo_table
    assert "phase2-ipm-resnet18" in repo_table
    assert "phase2-view-resnet18" in repo_table
    assert "steps 0-4000 ran on 11aa216, steps 4000-35180 on a8b0fbe" in repo_table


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
    assert "run_label_cache_check" in launcher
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
    assert "--mem=24G" in cache
    subprocess = __import__("subprocess")
    subprocess.check_call(["bash", "-n", "scripts/run_phase4_full.sh"], cwd=ROOT)
    subprocess.check_call(["bash", "-n", "scripts/cache_phase4.sbatch"], cwd=ROOT)
    subprocess.check_call(["bash", "-n", "scripts/finalize_phase4_cache.sbatch"], cwd=ROOT)
    subprocess.check_call(["bash", "-n", "scripts/profile_loader.sbatch"], cwd=ROOT)
    subprocess.check_call(["bash", "-n", "scripts/profile_train_step.sbatch"], cwd=ROOT)
    collect = (ROOT / "scripts" / "collect_phase3.sbatch").read_text()
    assert 'LSS_CONFIG="${LSS_CONFIG:-configs/phase3_lss.yaml}"' in collect
    assert '--config "${LSS_CONFIG}"' in collect
    launcher = (ROOT / "scripts" / "run_phase4_full.sh").read_text()
    assert 'LSS_CONFIG="${LSS_CONFIG}"' in launcher
    finalize = (ROOT / "tools" / "finalize_label_cache.py").read_text()
    assert 'raster=str(labels.get("raster") or "round")' in finalize


def test_phase3_rescore_uses_cell_center_cache_and_a_separate_row(tmp_path):
    phase3 = load_config(ROOT / "configs" / "phase3_lss.yaml")
    phase4 = load_config(ROOT / "configs" / "phase4_lss.yaml")
    rescore = load_config(ROOT / "configs" / "phase3_rescore_cell.yaml")
    assert rescore["run"]["name"] == "phase3-lss-resnet18 rescored, cell-center labels"
    assert rescore["run"]["slug"] == "phase3-lss-resnet18-rescored-cell"
    assert rescore["model"] == phase3["model"]
    assert rescore["data"]["image_size"] == phase3["data"]["image_size"]
    assert rescore["data"]["cameras"] == phase3["data"]["cameras"]
    assert rescore["bev"] == phase3["bev"]
    assert rescore["labels"]["raster"] == "cell_center"
    assert rescore["labels"]["cache_dir"] == phase4["labels"]["cache_dir"]
    assert rescore["labels"]["cache_dir"] != phase3["labels"]["cache_dir"]
    assert rescore["labels"]["require_cache"] is True
    assert rescore["eval"]["require_complete_cache"] is True
    assert rescore["eval"]["record_eval_commit"] is True
    assert "lss-phase3-rescore-cell" in rescore["train"]["checkpoint_dir"]
    assert "lss-phase3/" not in rescore["train"]["checkpoint_dir"].rstrip("/") + "/"
    table = tmp_path / "results.md"
    table.write_text("# Results\n\n" + HEADER + result_row(_payload("phase3-lss-resnet18", 0.2650)))
    merge_results_table(table, [_payload("phase3-lss-resnet18 rescored, cell-center labels", 0.2700)])
    text = table.read_text()
    assert "phase3-lss-resnet18 |" in text or "| phase3-lss-resnet18 |" in text
    assert "phase3-lss-resnet18 rescored, cell-center labels" in text
    assert text.count("phase3-lss-resnet18") == 2
    merge_results_table(table, [_payload("phase3-lss-resnet18", 0.2650)])
    text = table.read_text()
    assert "0.2650" in text
    assert "0.2700" in text
    from eval import require_complete_cache

    incomplete = dict(rescore)
    incomplete["labels"] = dict(rescore["labels"])
    incomplete["labels"]["cache_dir"] = str(tmp_path / "missing-cache")
    incomplete["data"] = dict(rescore["data"])
    try:
        require_complete_cache(incomplete)
        raise AssertionError("incomplete Phase 4 cache must refuse the rescore")
    except SystemExit as exc:
        assert "not complete" in str(exc)
    sbatch = (ROOT / "scripts" / "rescore_phase3.sbatch").read_text()
    assert "configs/phase3_rescore_cell.yaml" in sbatch
    assert "lss-results/phase3-lss-resnet18/last.pt" in sbatch
    assert "lss-phase3/last.pt" in sbatch
    assert "lss-phase3-rescore-cell" in sbatch
    assert "run_label_cache_check" in sbatch
    assert "lss-phase3/eval.json" in sbatch
    launcher = (ROOT / "scripts" / "run_phase3_rescore.sh").read_text()
    assert "run_label_cache_check" in launcher
    assert "train.py" not in launcher
    assert "eval.py" not in launcher
    collect = (ROOT / "scripts" / "collect_phase3_rescore.sbatch").read_text()
    assert "phase3_rescore_cell.yaml" in collect
    subprocess = __import__("subprocess")
    subprocess.check_call(["bash", "-n", "scripts/rescore_phase3.sbatch"], cwd=ROOT)
    subprocess.check_call(["bash", "-n", "scripts/collect_phase3_rescore.sbatch"], cwd=ROOT)
    subprocess.check_call(["bash", "-n", "scripts/run_phase3_rescore.sh"], cwd=ROOT)


def test_profile_loader_measures_steady_state_and_keeps_train_defaults():
    profile = (ROOT / "tools" / "profile_loader.py").read_text()
    assert "build_dataset(cfg" in profile
    assert "warmup" in profile
    assert "h2d" in profile
    assert "pin_memory" in profile
    assert "reduced" in profile
    sbatch = (ROOT / "scripts" / "profile_loader.sbatch").read_text()
    assert "--cpus-per-task=8" in sbatch
    assert "--batches 40" in sbatch
    dataset = (ROOT / "data" / "dataset.py").read_text()
    assert 'jpeg_decode: str = "full"' in dataset
    assert "require_cache: bool = False" in dataset
    phase4 = load_config(ROOT / "configs" / "phase4_lss.yaml")
    phase3 = load_config(ROOT / "configs" / "phase3_lss.yaml")
    assert "jpeg_decode" not in phase4["data"]
    assert phase4["data"]["num_workers"] == 8
    assert phase3["data"]["num_workers"] == 6
    train = (ROOT / "train.py").read_text()
    assert "non_blocking=True" in train


def _mini_spec(**overrides) -> dict:
    spec = label_spec("v1.0-mini", "train", BOUNDS, BOUNDS, ("vehicle.car",), 2)
    spec.update(overrides)
    return spec


def test_existing_meta_is_not_rewritten(tmp_path):
    spec = _mini_spec()
    write_meta(str(tmp_path), spec)
    path = meta_path(str(tmp_path), "v1.0-mini", "train")
    before = path.stat()
    time.sleep(0.02)
    write_meta(str(tmp_path), spec)
    after = path.stat()
    assert after.st_ino == before.st_ino
    assert after.st_mtime_ns == before.st_mtime_ns
    assert_meta(str(tmp_path), spec)


def test_missing_meta_is_written_atomically(tmp_path, monkeypatch):
    spec = _mini_spec()
    seen = []
    real_replace = os.replace

    def spy(src, dst):
        seen.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    write_meta(str(tmp_path), spec)
    path = meta_path(str(tmp_path), "v1.0-mini", "train")
    assert path.is_file()
    assert json.loads(path.read_text()) == spec
    assert seen, "meta.json was not published with os.replace"
    src, dst = seen[0]
    assert dst == path
    assert src.parent == path.parent
    assert src.name != path.name
    leftovers = [item.name for item in path.parent.iterdir() if item.name != "meta.json"]
    assert leftovers == []


def test_partial_meta_is_retried_then_succeeds(tmp_path):
    spec = _mini_spec()
    path = meta_path(str(tmp_path), "v1.0-mini", "train")
    path.parent.mkdir(parents=True)
    path.write_text("{")

    def finish() -> None:
        time.sleep(0.08)
        path.write_text(json.dumps(spec, indent=2) + "\n")

    worker = threading.Thread(target=finish)
    worker.start()
    found = read_meta(str(tmp_path), "v1.0-mini", "train")
    worker.join()
    assert found == spec


def test_persistently_partial_meta_fails_and_is_not_overwritten(tmp_path):
    spec = _mini_spec()
    path = meta_path(str(tmp_path), "v1.0-mini", "train")
    path.parent.mkdir(parents=True)
    path.write_text("{")
    try:
        read_meta(str(tmp_path), "v1.0-mini", "train")
    except RuntimeError as exc:
        assert "not valid JSON" in str(exc)
    else:
        raise AssertionError("a persistently partial meta.json was accepted")
    try:
        write_meta(str(tmp_path), spec)
    except RuntimeError as exc:
        assert "not valid JSON" in str(exc)
    else:
        raise AssertionError("write_meta overwrote a persistently partial meta.json")
    assert path.read_text() == "{"


def test_concurrent_writers_with_the_same_spec_succeed(tmp_path):
    spec = _mini_spec()

    def publish(_index: int) -> None:
        write_meta(str(tmp_path), spec)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(publish, range(8)))
    assert read_meta(str(tmp_path), "v1.0-mini", "train") == spec
    assert_meta(str(tmp_path), spec)


def test_mismatched_meta_is_refused_without_rewrite(tmp_path):
    spec = _mini_spec()
    write_meta(str(tmp_path), spec)
    path = meta_path(str(tmp_path), "v1.0-mini", "train")
    before = path.read_text()
    other = _mini_spec(min_visibility=1)
    try:
        write_meta(str(tmp_path), other)
    except RuntimeError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("a mismatched cache spec was accepted")
    assert path.read_text() == before


def test_phase2_meta_without_raster_stays_readable(tmp_path):
    spec = _mini_spec()
    assert "raster" not in spec
    path = meta_path(str(tmp_path), "v1.0-mini", "train")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(spec, indent=2) + "\n")
    assert_meta(str(tmp_path), spec)
    phase4 = label_spec("v1.0-mini", "train", BOUNDS, BOUNDS, ("vehicle.car",), 2, raster="cell_center")
    try:
        assert_meta(str(tmp_path), phase4)
    except RuntimeError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("a Phase 2 cache was accepted as a cell-center cache")


def test_run_slug_keeps_simple_names_and_sanitizes_labels():
    assert filesystem_slug("phase3-lss-resnet18") == "phase3-lss-resnet18"
    assert filesystem_slug("phase2-ipm-resnet18") == "phase2-ipm-resnet18"
    assert filesystem_slug("phase4-lss-resnet18") == "phase4-lss-resnet18"
    label = "phase3-lss-resnet18 rescored, cell-center labels"
    assert filesystem_slug(label) == "phase3-lss-resnet18-rescored-cell-center-labels"
    assert run_file_slug(label) == "phase3-lss-resnet18-rescored-cell-center-labels"
    assert run_file_slug(label, "phase3-lss-resnet18-rescored-cell") == "phase3-lss-resnet18-rescored-cell"
    assert filesystem_slug("../etc/passwd") == "etc-passwd"
    assert filesystem_slug("   ") == "eval"
    rescore = load_config(ROOT / "configs" / "phase3_rescore_cell.yaml")
    assert run_file_slug(rescore["run"]["name"], rescore["run"]["slug"]) == "phase3-lss-resnet18-rescored-cell"
    phase3 = load_config(ROOT / "configs" / "phase3_lss.yaml")
    assert run_file_slug(phase3["run"]["name"], phase3["run"].get("slug")) == "phase3-lss-resnet18"


def test_write_results_uses_a_slug_and_keeps_the_human_label(tmp_path):
    payload = _payload("phase3-lss-resnet18 rescored, cell-center labels", 0.2700)
    payload["slug"] = "phase3-lss-resnet18-rescored-cell"
    json_path, table = write_results(tmp_path, payload)
    assert json_path.name.startswith("phase3-lss-resnet18-rescored-cell-")
    assert json_path.name.endswith(".json")
    assert " " not in json_path.name
    assert "," not in json_path.name
    saved = json.loads(json_path.read_text())
    assert saved["run"] == "phase3-lss-resnet18 rescored, cell-center labels"
    assert saved["slug"] == "phase3-lss-resnet18-rescored-cell"
    text = table.read_text()
    assert "| phase3-lss-resnet18 rescored, cell-center labels |" in text
    simple = _payload("phase3-lss-resnet18", 0.2650)
    simple_path, _table = write_results(tmp_path, simple)
    assert simple_path.name.startswith("phase3-lss-resnet18-")
    assert "rescored" not in simple_path.name


def test_label_cache_preflight_does_not_import_torch_or_the_dataset(tmp_path):
    import subprocess
    import sys

    import yaml

    cfg = yaml.safe_load((ROOT / "configs" / "phase4_lss.yaml").read_text())
    cfg["labels"]["cache_dir"] = str(tmp_path / "cache")
    config_path = tmp_path / "phase4.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    probe = r"""
import runpy
import sys
sys.argv = ["tools/check_label_cache.py", "--config", sys.argv[1]]
code = 0
try:
    runpy.run_path("tools/check_label_cache.py", run_name="__main__")
except SystemExit as exc:
    code = 0 if exc.code is None else int(exc.code)
heavy = [name for name in ("torch", "nuscenes", "data.dataset") if name in sys.modules]
print("HEAVY", ",".join(heavy) if heavy else "none")
raise SystemExit(code)
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, str(config_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "HEAVY none" in result.stdout, result.stdout + result.stderr
    assert result.returncode == 2
    assert "no label manifest" in result.stdout


def test_killed_cache_check_is_not_treated_as_incomplete(tmp_path):
    import subprocess

    fake = tmp_path / "python-killed"
    fake.write_text("#!/bin/bash\nexit 137\n")
    fake.chmod(0o755)
    killed = subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail; source scripts/label_cache_check.sh; set +e; run_label_cache_check "$1" configs/phase4_lss.yaml; echo RC:$?',
            "cache-check",
            str(fake),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "RC:3" in killed.stdout
    assert "not an incomplete cache" in killed.stderr
    assert "killed" in killed.stderr
    incomplete = tmp_path / "python-incomplete"
    incomplete.write_text("#!/bin/bash\nexit 2\n")
    incomplete.chmod(0o755)
    missing = subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail; source scripts/label_cache_check.sh; set +e; run_label_cache_check "$1" configs/phase4_lss.yaml; echo RC:$?',
            "cache-check",
            str(incomplete),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "RC:2" in missing.stdout
    assert "not an incomplete cache" not in missing.stderr
    for relative in (
        "scripts/run_phase2_full.sh",
        "scripts/run_phase3_full.sh",
        "scripts/run_phase3_debug.sh",
        "scripts/run_phase4_full.sh",
        "scripts/run_phase3_rescore.sh",
        "scripts/rescore_phase3.sbatch",
    ):
        text = (ROOT / relative).read_text()
        assert "run_label_cache_check" in text
        assert "cache_rc" in text
        subprocess.check_call(["bash", "-n", relative], cwd=ROOT)
    overfit = (ROOT / "scripts" / "run_phase3_overfit.sh").read_text()
    assert "check_label_cache.py" not in overfit
    phase4 = (ROOT / "scripts" / "run_phase4_full.sh").read_text()
    assert 'cache_rc}" -eq 2' in phase4
    assert "check failed" in phase4
    rescore = (ROOT / "scripts" / "run_phase3_rescore.sh").read_text()
    assert "check failed" in rescore
    subprocess.check_call(["bash", "-n", "scripts/label_cache_check.sh"], cwd=ROOT)
    subprocess.check_call(["bash", "-n", "scripts/run_phase3_overfit.sh"], cwd=ROOT)


def test_archive_dest_uses_the_run_slug(tmp_path):
    from tools.archive_phase2 import _run_name

    rescore = ROOT / "configs" / "phase3_rescore_cell.yaml"
    phase3 = ROOT / "configs" / "phase3_lss.yaml"
    phase2 = ROOT / "configs" / "phase2_front.yaml"
    assert _run_name(rescore) == "phase3-lss-resnet18-rescored-cell"
    assert _run_name(phase3) == "phase3-lss-resnet18"
    assert _run_name(phase2) == "phase2-ipm-resnet18"
    messy = tmp_path / "messy.yaml"
    messy.write_text("run:\n  name: phase3-lss-resnet18 rescored, cell-center labels\n")
    assert _run_name(messy) == "phase3-lss-resnet18-rescored-cell-center-labels"
    collect = (ROOT / "scripts" / "collect_phase3_rescore.sbatch").read_text()
    assert "tools/archive_phase2.py" in collect
    assert "configs/phase3_rescore_cell.yaml" in collect
