"""Phase 4 seed configs, one-change ablations, launcher dry-run, seed summary."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.lss import depth_bin_centers
from tools.summarize_phase4_seeds import REAL_RULE, SEED_RUNS, rows_from_table, summarize
from utils.config import load_config
from utils.results import filesystem_slug, run_file_slug

REF = load_config(ROOT / "configs" / "phase4_lss.yaml")
RUNS = {
    "seed43": ROOT / "configs" / "phase4_lss_seed43.yaml",
    "seed44": ROOT / "configs" / "phase4_lss_seed44.yaml",
    "a1": ROOT / "configs" / "phase4_resnet18_deep.yaml",
    "a2": ROOT / "configs" / "phase4_efficientnet_deep.yaml",
    "b": ROOT / "configs" / "phase4_depth_4_45.yaml",
    "c": ROOT / "configs" / "phase4_depth_1_60.yaml",
    "d": ROOT / "configs" / "phase4_image_128x352.yaml",
    "e": ROOT / "configs" / "phase4_efficientnet_deep_depth_1_60.yaml",
    "f": ROOT / "configs" / "phase4_efficientnet_deep_paper.yaml",
}


def _flat(cfg: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in cfg.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(_flat(value, path))
        else:
            out[path] = value
    return out


def test_reference_config_stays_seed_42_and_the_original_checkpoint_dir():
    assert REF["seed"] == 42
    assert REF["run"]["name"] == "phase4-lss-resnet18"
    assert REF["model"]["backbone"] == "resnet18"
    assert REF["data"]["image_size"] == [224, 480]
    assert REF["bev"]["d_bound"] == [1.0, 45.0, 1.0]
    assert REF["train"]["checkpoint_dir"].endswith("/lss-phase4")
    assert REF["train"]["batch_size"] == 16
    assert REF["data"]["num_workers"] == 8
    assert REF["train"]["log_every"] == 50


def test_seed_and_ablation_configs_are_isolated_and_change_one_thing():
    dirs = {REF["train"]["checkpoint_dir"]}
    names = {REF["run"]["name"]}
    ref_flat = _flat(REF)
    identity = {"seed", "run.name", "run.slug", "train.checkpoint_dir"}
    expected_change = {
        "seed43": {"seed"},
        "seed44": {"seed"},
        "a1": {"model.backbone"},
        "a2": {"model.backbone"},
        "b": {"bev.d_bound"},
        "c": {"bev.d_bound"},
        "d": {"data.image_size"},
        "e": {"model.backbone", "bev.d_bound"},
        "f": {"model.backbone", "data.image_size", "bev.d_bound"},
    }
    for key, path in RUNS.items():
        cfg = load_config(path)
        assert cfg["train"]["checkpoint_dir"] not in dirs
        assert cfg["run"]["name"] not in names
        dirs.add(cfg["train"]["checkpoint_dir"])
        names.add(cfg["run"]["name"])
        assert cfg["labels"] == REF["labels"]
        assert cfg["train"]["batch_size"] == 16
        assert cfg["data"]["num_workers"] == 8
        assert cfg["train"]["log_every"] == 50
        assert cfg["train"]["steps"] == REF["train"]["steps"]
        changed = {field for field, value in _flat(cfg).items() if ref_flat.get(field) != value}
        extra = changed - identity
        if key.startswith("seed"):
            assert extra == set(), (key, extra)
            assert cfg["seed"] == int(key[-2:])
            assert cfg["seed"] != REF["seed"]
        else:
            assert extra == expected_change[key], (key, extra)
        if key.startswith("seed"):
            assert cfg["model"] == REF["model"]
            assert cfg["data"]["image_size"] == REF["data"]["image_size"]
            assert cfg["bev"] == REF["bev"]
        if key == "a1":
            assert cfg["model"]["backbone"] == "resnet18_deep"
            assert cfg["seed"] == 42
            assert cfg["run"]["name"] == "phase4-lss-resnet18-deep"
            assert cfg["train"]["checkpoint_dir"].endswith("/lss-phase4-resnet18-deep")
        if key == "a2":
            assert cfg["model"]["backbone"] == "efficientnet_b0_deep"
            assert cfg["seed"] == 42
            assert cfg["run"]["name"] == "phase4-lss-efficientnet-b0-deep"
            assert cfg["train"]["checkpoint_dir"].endswith("/lss-phase4-efficientnet-b0-deep")
        if key == "b":
            assert cfg["bev"]["d_bound"] == [4.0, 45.0, 1.0]
            assert int(depth_bin_centers(cfg["bev"]["d_bound"]).numel()) == 41
        if key == "c":
            assert cfg["bev"]["d_bound"] == [1.0, 60.0, 1.0]
            assert int(depth_bin_centers(cfg["bev"]["d_bound"]).numel()) == 59
        if key == "d":
            assert cfg["data"]["image_size"] == [128, 352]
        if key == "e":
            assert cfg["model"]["backbone"] == "efficientnet_b0_deep"
            assert cfg["bev"]["d_bound"] == [1.0, 60.0, 1.0]
            assert cfg["data"]["image_size"] == [224, 480]
            assert cfg["seed"] == 42
            assert cfg["run"]["name"] == "phase4-lss-efficientnet-b0-deep-depth-1-60"
            assert cfg["train"]["checkpoint_dir"].endswith("/lss-phase4-efficientnet-b0-deep-depth-1-60")
            assert cfg["train"]["save_epochs"] is False
        if key == "f":
            assert cfg["model"]["backbone"] == "efficientnet_b0_deep"
            assert cfg["data"]["image_size"] == [128, 352]
            assert cfg["bev"]["d_bound"] == [4.0, 45.0, 1.0]
            assert cfg["seed"] == 42
            assert cfg["run"]["name"] == "phase4-lss-efficientnet-b0-deep-paper"
            assert cfg["train"]["checkpoint_dir"].endswith("/lss-phase4-efficientnet-b0-deep-paper")
            assert cfg["train"]["save_epochs"] is False
    assert int(depth_bin_centers(REF["bev"]["d_bound"]).numel()) == 44


def test_seed_run_names_slug_safely():
    assert filesystem_slug("phase4-lss-resnet18 seed43") == "phase4-lss-resnet18-seed43"
    assert filesystem_slug("phase4-lss-resnet18 seed44") == "phase4-lss-resnet18-seed44"
    seed43 = load_config(RUNS["seed43"])
    assert run_file_slug(seed43["run"]["name"], seed43["run"]["slug"]) == "phase4-lss-resnet18-seed43"
    assert " " not in run_file_slug(seed43["run"]["name"])
    for path in RUNS.values():
        cfg = load_config(path)
        slug = run_file_slug(cfg["run"]["name"], cfg["run"].get("slug"))
        assert slug == filesystem_slug(slug)
        assert "/" not in slug and " " not in slug


def test_ablation_launcher_parses_a_subset_and_prints_job_ids_without_submitting():
    script = (ROOT / "scripts" / "run_phase4_ablations.sh").read_text()
    assert "PHASE3_JOBS_FILE" in script
    assert "phase4-${name}-jobs.txt" in script
    assert "lss-phase4-seed43" in script
    assert "run_label_cache_check" in script
    assert "check_pretrained_weights.sh" in script
    assert 'CHUNKS="${CHUNKS:-2}"' in script
    assert script.splitlines()[14] == 'CHUNKS="${CHUNKS:-2}"'
    subprocess.check_call(["bash", "-n", "scripts/run_phase4_ablations.sh"], cwd=ROOT)
    bad = subprocess.run(
        ["bash", "scripts/run_phase4_ablations.sh", "--dry-run", "nope"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    result = subprocess.run(
        ["bash", "scripts/run_phase4_ablations.sh", "--dry-run", "seed43", "a1"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    text = result.stdout + result.stderr
    assert "run seed43" in text
    assert "run a1" in text
    assert "DRY-seed43-chunk-1" in text
    assert "DRY-seed43-chunk-2" in text
    assert "DRY-seed43-chunk-3" not in text
    five = subprocess.run(
        ["bash", "scripts/run_phase4_ablations.sh", "--dry-run", "--chunks", "5", "seed43"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "DRY-seed43-chunk-5" in five.stdout
    assert "DRY-a1-eval" in text
    assert "DRY-a1-collect" in text
    assert "lss-phase4-seed43" in text
    assert "lss-phase4-resnet18-deep" in text
    assert "Dry run: no jobs were submitted." in text
    assert "seed44" not in text.split("selected:")[1].splitlines()[0]
    all_runs = subprocess.run(
        ["bash", "scripts/run_phase4_ablations.sh", "--dry-run", "all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    all_text = all_runs.stdout
    for name in ("seed43", "seed44", "a1", "a2", "b", "c", "d", "e", "f"):
        assert f"run {name}" in all_text
        assert f"DRY-{name}-chunk-1" in all_text
    ef = subprocess.run(
        ["bash", "scripts/run_phase4_ablations.sh", "--dry-run", "e", "f"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "run e" in ef.stdout
    assert "run f" in ef.stdout
    assert "lss-phase4-efficientnet-b0-deep-depth-1-60" in ef.stdout
    assert "lss-phase4-efficientnet-b0-deep-paper" in ef.stdout
    assert "run a\n" not in all_text
    cancelled = subprocess.run(
        ["bash", "scripts/run_phase4_ablations.sh", "--dry-run", "a"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert cancelled.returncode != 0


def test_seed_summary_reads_fixture_rows_and_refuses_missing_seeds(tmp_path):
    table = tmp_path / "results.md"
    header = (
        "| when | run | model | split | vehicle@0.5 | drivable@0.5 | vehicle_visible | drivable_visible | "
        "vehicle_best | drivable_best | vehicle_0_20 | vehicle_20_35 | vehicle_35_50 | vehicle_day | "
        "vehicle_night | vehicle_rain | drivable_day | drivable_night | drivable_rain | commit | seed |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )

    def row(name: str, vehicle: float, seed: int) -> str:
        return (
            f"| 2026-12-29 10:40:24 | {name} | lss | v1.0-trainval/val | {vehicle:.4f} | 0.5200 | "
            f"0.2700 | 0.5700 | 0.2700@0.6000 | 0.5400@0.3500 | 0.4100 | 0.2500 | 0.1400 | 0.2600 | "
            f"0.2100 | 0.2500 | 0.5200 | 0.5000 | 0.5100 | b49a1dc02492 | {seed} |\n"
        )

    table.write_text(header + row(SEED_RUNS[0], 0.2664, 42))
    try:
        summarize(rows_from_table(table))
        raise AssertionError("missing seeds were summarized")
    except SystemExit as exc:
        assert "Missing" in str(exc)
        assert "fake seed" in str(exc)
    table.write_text(
        header
        + row(SEED_RUNS[0], 0.2600, 42)
        + row(SEED_RUNS[1], 0.2700, 43)
        + row(SEED_RUNS[2], 0.2800, 44)
    )
    report = summarize(rows_from_table(table))
    vehicle = report["metrics"]["vehicle@0.5"]
    assert abs(vehicle["mean"] - 0.2700) < 1e-9
    assert abs(vehicle["std"] - 0.0100) < 1e-9
    assert abs(vehicle["real_if_abs_diff_gt"] - 0.0200) < 1e-9
    assert "2 times the seed standard deviation" in REAL_RULE
    printed = subprocess.run(
        [sys.executable, "tools/summarize_phase4_seeds.py", "--results", str(table)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "vehicle@0.5" in printed.stdout
    assert "0.2700" in printed.stdout


def _write_exec(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | 0o111)


def test_ablation_launcher_skips_when_gpu_or_gpu_short_budget_is_full(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "slurm.log"
    _write_exec(
        bin_dir / "squeue",
        "#!/bin/bash\n"
        "part=gpu\n"
        "while [[ $# -gt 0 ]]; do\n"
        "  if [[ \"$1\" == \"-p\" ]]; then part=\"$2\"; shift; fi\n"
        "  shift\n"
        "done\n"
        "count=0\n"
        "if [[ \"${part}\" == \"gpu\" ]]; then count=\"${LSS_TEST_GPU_JOBS:-0}\"; fi\n"
        "if [[ \"${part}\" == \"gpu-short\" ]]; then count=\"${LSS_TEST_GPU_SHORT_JOBS:-0}\"; fi\n"
        "i=0\n"
        "while [[ \"${i}\" -lt \"${count}\" ]]; do echo job; i=$((i + 1)); done\n",
    )
    _write_exec(
        bin_dir / "sbatch",
        f'#!/bin/bash\nprintf "sbatch %s\\n" "$*" >> "{log}"\necho 9001\n',
    )
    _write_exec(bin_dir / "scancel", f'#!/bin/bash\nprintf "scancel %s\\n" "$*" >> "{log}"\n')
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env["LSS_SKIP_PREFLIGHT"] = "1"
    env["LSS_RUNS_ROOT"] = str(tmp_path / "runs")
    env["LSS_TEST_GPU_JOBS"] = "7"
    env["LSS_TEST_GPU_SHORT_JOBS"] = "0"
    skipped = subprocess.run(
        ["bash", "scripts/run_phase4_ablations.sh", "seed43", "seed44"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    text = skipped.stdout + skipped.stderr
    assert "Skipping seed43" in text
    assert "gpu submit cap" in text
    assert "Skipped for the gpu submit cap: seed43 seed44" in text
    assert "bash scripts/run_phase4_ablations.sh --chunks 2 seed43 seed44" in text
    assert not log.exists() or "sbatch" not in log.read_text()

    env["LSS_TEST_GPU_JOBS"] = "0"
    env["LSS_TEST_GPU_SHORT_JOBS"] = "8"
    short_skip = subprocess.run(
        ["bash", "scripts/run_phase4_ablations.sh", "a1"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    short_text = short_skip.stdout + short_skip.stderr
    assert "gpu-short submit cap" in short_text
    assert "Skipped for the gpu submit cap: a1" in short_text


def test_ablation_launcher_rolls_back_a_partial_chain(tmp_path):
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
        'if [[ "${n}" -eq 3 ]]; then echo "sbatch failed" >&2; exit 1; fi\n'
        'echo "$((8000 + n))"\n',
    )
    _write_exec(bin_dir / "scancel", f'#!/bin/bash\nprintf "scancel %s\\n" "$*" >> "{log}"\n')
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env["LSS_SKIP_PREFLIGHT"] = "1"
    env["LSS_RUNS_ROOT"] = str(tmp_path / "runs")
    result = subprocess.run(
        ["bash", "scripts/run_phase4_ablations.sh", "--chunks", "2", "seed43"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    text = result.stdout + result.stderr
    assert "Cancelling this run's jobs" in text
    logged = log.read_text()
    assert "scancel 8001" in logged
    assert "scancel 8002" in logged
    jobs = ROOT / "outputs" / "slurm" / "phase4-seed43-jobs.txt"
    assert not jobs.exists()


def test_release_eval_accepts_a_jobs_file_with_no_eval_id(tmp_path):
    ckpt = tmp_path / "lss"
    ckpt.mkdir()
    (ckpt / "DONE").write_text("ok\n")
    jobs = tmp_path / "phase4-seed44-jobs.txt"
    jobs.write_text(
        "\n".join(
            [
                "LSS_JOBS=401,402",
                "EVAL_LSS_JOB=",
                f"LSS_DIR={ckpt}",
                "",
            ]
        )
    )
    log = tmp_path / "slurm.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_exec(bin_dir / "scontrol", f'#!/bin/bash\nprintf "scontrol %s\\n" "$*" >> "{log}"\n')
    _write_exec(bin_dir / "scancel", f'#!/bin/bash\nprintf "scancel %s\\n" "$*" >> "{log}"\n')
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    result = subprocess.run(
        ["bash", "scripts/phase2_release_eval.sh", str(jobs), str(ckpt), "401"],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "No eval job id" in result.stdout
    text = log.read_text() if log.exists() else ""
    assert "scontrol" not in text
    assert "scancel 402" in text


def test_memory_check_job_is_gpu_short_and_does_not_train():
    script = (ROOT / "scripts" / "check_phase4_ablation_memory.sbatch").read_text()
    assert "gpu-short" in script
    assert "check_ablation_memory.py" in script
    assert "train.py" not in script
    tool = (ROOT / "tools" / "check_ablation_memory.py").read_text()
    assert "peak_allocated_bytes" in tool
    assert "estimate" in tool
    assert "phase4_resnet18_deep.yaml" in tool
    assert "phase4_efficientnet_deep.yaml" in tool
    assert "phase4_efficientnet.yaml" not in tool
    subprocess.check_call(["bash", "-n", "scripts/check_phase4_ablation_memory.sbatch"], cwd=ROOT)
    deep = (ROOT / "scripts" / "check_phase4_deep_memory.sbatch").read_text()
    assert "gpu-short" in deep
    assert "--only a1,a2" in deep
    assert "train.py" not in deep
    subprocess.check_call(["bash", "-n", "scripts/check_phase4_deep_memory.sbatch"], cwd=ROOT)
