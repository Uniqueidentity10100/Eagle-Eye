"""Configurable Phase 4 run-output root, quota preflight, and last.pt-only saves."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import load_config

PHASE4_CONFIGS = (
    "configs/phase4_lss.yaml",
    "configs/phase4_lss_seed43.yaml",
    "configs/phase4_lss_seed44.yaml",
    "configs/phase4_resnet18_deep.yaml",
    "configs/phase4_efficientnet_deep.yaml",
    "configs/phase4_efficientnet.yaml",
    "configs/phase4_depth_4_45.yaml",
    "configs/phase4_depth_1_60.yaml",
    "configs/phase4_image_128x352.yaml",
    "configs/phase4_efficientnet_deep_depth_1_60.yaml",
    "configs/phase4_efficientnet_deep_paper.yaml",
)


def test_phase4_configs_keep_last_pt_and_default_to_scratch(monkeypatch):
    monkeypatch.delenv("LSS_RUNS_ROOT", raising=False)
    user = os.environ.get("USER") or "user"
    for relative in PHASE4_CONFIGS:
        cfg = load_config(ROOT / relative)
        assert cfg["train"]["save_epochs"] is False
        assert cfg["train"]["checkpoint_dir"].startswith(f"/scratch/{user}/lss-phase4")
        assert cfg["labels"]["cache_dir"].startswith(f"/scratch/{user}/")
        assert cfg["data"]["root"].startswith(f"/scratch/{user}/")


def test_phase4_checkpoint_dir_follows_lss_runs_root(monkeypatch, tmp_path):
    monkeypatch.setenv("LSS_RUNS_ROOT", str(tmp_path))
    cfg = load_config(ROOT / "configs" / "phase4_lss_seed43.yaml")
    assert cfg["train"]["checkpoint_dir"] == str(tmp_path / "lss-phase4-seed43")
    assert cfg["labels"]["cache_dir"].endswith("/lss-bev-cache-cell")
    assert "/scratch/" in cfg["labels"]["cache_dir"]
    phase2 = load_config(ROOT / "configs" / "phase2_front.yaml")
    assert phase2["train"]["checkpoint_dir"].endswith("/lss-phase2-ipm")
    assert str(tmp_path) not in phase2["train"]["checkpoint_dir"]


def _write_exec(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | 0o111)


def test_launchers_abort_before_sbatch_when_runs_root_is_not_writable(tmp_path):
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("quota\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "slurm.log"
    _write_exec(bin_dir / "sbatch", f'#!/bin/bash\nprintf "sbatch %s\\n" "$*" >> "{log}"\necho 1\n')
    _write_exec(bin_dir / "squeue", "#!/bin/bash\nexit 0\n")
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env["LSS_RUNS_ROOT"] = str(blocked)
    for command in (
        ["bash", "scripts/run_phase4_full.sh"],
        ["bash", "scripts/run_phase4_ablations.sh", "seed43"],
        ["bash", "scripts/run_phase3_rescore.sh"],
    ):
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
        text = result.stdout + result.stderr
        assert result.returncode != 0, command
        assert str(blocked) in text
        assert "Disk quota exceeded" in text
        assert "No jobs were submitted." in text
    assert not log.exists()


def test_ablation_dry_run_does_not_require_a_writable_runs_root(tmp_path):
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("quota\n")
    env = os.environ.copy()
    env["LSS_RUNS_ROOT"] = str(blocked)
    result = subprocess.run(
        ["bash", "scripts/run_phase4_ablations.sh", "--dry-run", "seed43"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Dry run: no jobs were submitted." in result.stdout
    assert str(blocked / "lss-phase4-seed43") in result.stdout


def test_ablation_jobs_file_records_the_override_checkpoint_dir(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "slurm.log"
    counter = tmp_path / "count"
    counter.write_text("0\n")
    _write_exec(bin_dir / "squeue", "#!/bin/bash\nexit 0\n")
    _write_exec(
        bin_dir / "sbatch",
        "#!/bin/bash\n"
        f'printf "sbatch %s\\n" "$*" >> "{log}"\n'
        f'n=$(cat "{counter}")\n'
        "n=$((n + 1))\n"
        f'echo "${{n}}" > "{counter}"\n'
        'echo "$((7000 + n))"\n',
    )
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env["LSS_SKIP_PREFLIGHT"] = "1"
    runs = tmp_path / "lss-runs"
    env["LSS_RUNS_ROOT"] = str(runs)
    jobs = ROOT / "outputs" / "slurm" / "phase4-seed43-jobs.txt"
    if jobs.exists():
        jobs.unlink()
    try:
        result = subprocess.run(
            ["bash", "scripts/run_phase4_ablations.sh", "--chunks", "2", "seed43"],
            cwd=ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        text = jobs.read_text()
        assert f"LSS_DIR={runs}/lss-phase4-seed43" in text
        assert f"LSS_RUNS_ROOT={runs}" in text
        assert "/scratch/" not in text.split("LSS_DIR=", 1)[1].splitlines()[0]
        logged = log.read_text()
        assert f"CHECKPOINT_DIR={runs}/lss-phase4-seed43" in logged
        assert "Submitted: seed43" in result.stdout
    finally:
        if jobs.exists():
            jobs.unlink()
