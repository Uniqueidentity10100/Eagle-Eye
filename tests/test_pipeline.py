"""Pipeline guards found on the Explorer Phase 2 run.

Locks save_every, camera-only layout reporting, ImageNet hash checks, the
absolute LSS Python, and eval release that cancels spare chunks after DONE.
The login-node weight check is bash-only.
"""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path

from data.layout import OPTIONAL_CAMERA_ONLY, layout_rows
from tools.cache_weights import checkpoint_path, file_sha256, verify_weight, weight_specs
from utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _write_exec(path: Path, body: str) -> None:
    """Write a stub executable for SLURM or Python stand-ins.

    Args:
        path: Destination path.
        body: Script text, including the shebang.
    """
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def test_full_trainval_save_every_is_1000_and_overfit_is_unchanged():
    """Trainval IPM and view save every 1000 steps; overfit cadences stay as recorded.

    The full runs last about two hours, so a 1000-step checkpoint is the
    resume grain. Overfit IPM saves every 20 steps and overfit view every 100.
    """
    front = load_config(ROOT / "configs" / "phase2_front.yaml")
    view = load_config(ROOT / "configs" / "phase2_view.yaml")
    overfit = load_config(ROOT / "configs" / "phase2_overfit.yaml")
    overfit_view = load_config(ROOT / "configs" / "phase2_overfit_view.yaml")
    assert front["train"]["save_every"] == 1000
    assert view["train"]["save_every"] == 1000
    assert overfit["train"]["save_every"] == 20
    assert overfit_view["train"]["save_every"] == 100


def test_layout_reports_lidar_as_optional_camera_only(tmp_path):
    """Missing LiDAR folders print optional (camera-only); missing cameras print MISSING.

    This project is camera-only, so samples/LIDAR_TOP and sweeps/LIDAR_TOP
    are in OPTIONAL_CAMERA_ONLY. check_layout.py must not label those MISSING.
    CAM_FRONT is still required for the camera pipeline.

    Args:
        tmp_path: Empty dataroot.
    """
    rows = {label: present for label, _path, present in layout_rows(tmp_path, "v1.0-mini")}
    assert "samples/LIDAR_TOP" in OPTIONAL_CAMERA_ONLY
    assert "sweeps/LIDAR_TOP" in OPTIONAL_CAMERA_ONLY
    assert rows["samples/LIDAR_TOP"] is False
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "tools/check_layout.py", "--root", str(tmp_path), "--version", "v1.0-mini"],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert "optional (camera-only)\tsamples/LIDAR_TOP" in result.stdout
    assert "optional (camera-only)\tsweeps/LIDAR_TOP" in result.stdout
    assert "MISSING\tsamples/LIDAR_TOP" not in result.stdout
    assert "MISSING\tsamples/CAM_FRONT" in result.stdout


def test_cache_weights_verifies_filename_hash_prefix(tmp_path):
    """A weight file is accepted only when SHA-256 starts with the filename hash.

    torchvision names ImageNet files with that prefix. A matching fixture
    passes; the same bytes under a wrong prefix raise. --check on an empty
    TORCH_HOME exits 1 and prints the CPU-node cache command. The login-node
    launcher still uses the bash-only weight check, not this Python tool.

    Args:
        tmp_path: Holds fixture weight files and an empty torch home.
    """
    payload = b"eagle-eye-weight-fixture"
    digest = hashlib.sha256(payload).hexdigest()
    good = tmp_path / f"resnet18-{digest[:8]}.pth"
    good.write_bytes(payload)
    verify_weight(good, digest[:8])
    assert file_sha256(good).startswith(digest[:8])
    bad = tmp_path / "resnet18-deadbeef.pth"
    bad.write_bytes(payload)
    try:
        verify_weight(bad, "deadbeef")
    except RuntimeError as exc:
        assert "does not start with the filename hash" in str(exc)
    else:
        raise AssertionError("hash mismatch should fail")
    names = {spec["filename"] for spec in weight_specs()}
    assert "resnet18-f37072fd.pth" in names
    assert "efficientnet_b0_rwightman-7f5810bc.pth" in names
    missing_home = tmp_path / "empty-torch"
    result = subprocess.run(
        [
            sys.executable,
            "tools/cache_weights.py",
            "--check",
            "--torch-home",
            str(missing_home),
            "--config",
            "configs/phase2_front.yaml",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "resnet18-f37072fd.pth" in result.stderr
    assert "srun --partition=short" in result.stderr
    assert str(checkpoint_path(missing_home, "resnet18-f37072fd.pth")) in result.stderr


def test_use_lss_python_fails_when_sys_prefix_is_not_the_env(tmp_path):
    """Sourcing use_lss_python.sh fails if the interpreter's sys.prefix is not the LSS env.

    A job once inherited the launch shell's Python. The helper pins the
    absolute env interpreter, sets PYTHONNOUSERSITE, and refuses a mismatched
    sys.prefix.

    Args:
        tmp_path: Fake env whose python reports a foreign sys.prefix.
    """
    env_dir = tmp_path / "lss"
    (env_dir / "bin").mkdir(parents=True)
    fake = env_dir / "bin" / "python"
    _write_exec(
        fake,
        "#!/bin/bash\n"
        'if [[ "${1:-}" == "-c" ]]; then\n'
        '  echo "/tmp/not-the-lss-env"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
    )
    env = os.environ.copy()
    env["CONDA_PREFIX_LSS"] = str(env_dir)
    env["USER"] = env.get("USER") or "tester"
    result = subprocess.run(
        ["bash", "-c", "source scripts/use_lss_python.sh"],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "sys.prefix" in result.stderr
    assert "PYTHONNOUSERSITE" in (ROOT / "scripts" / "use_lss_python.sh").read_text()


def test_use_lss_python_accepts_matching_prefix(tmp_path):
    """A matching sys.prefix exports LSS_PYTHON and PYTHONNOUSERSITE=1.

    Args:
        tmp_path: Fake env whose python reports that same prefix.
    """
    env_dir = tmp_path / "lss"
    (env_dir / "bin").mkdir(parents=True)
    fake = env_dir / "bin" / "python"
    _write_exec(
        fake,
        "#!/bin/bash\n"
        'if [[ "${1:-}" == "-c" ]]; then\n'
        f'  echo "{env_dir}"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
    )
    env = os.environ.copy()
    env["CONDA_PREFIX_LSS"] = str(env_dir)
    result = subprocess.run(
        ["bash", "-c", 'source scripts/use_lss_python.sh && printf "%s\\n" "${LSS_PYTHON}" && printf "%s\\n" "${PYTHONNOUSERSITE}"'],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert lines[0] == str(fake)
    assert lines[1] == "1"


def _jobs_file(path: Path, ipm_dir: Path, view_dir: Path) -> None:
    """Write a Phase 2 jobs file with three IPM chunks, three view chunks, and two eval ids.

    Args:
        path: Destination jobs file.
        ipm_dir: IPM checkpoint directory recorded as IPM_DIR.
        view_dir: View checkpoint directory recorded as VIEW_DIR.
    """
    path.write_text(
        "\n".join(
            [
                "IPM_JOBS=101,102,103",
                "VIEW_JOBS=201,202,203",
                "EVAL_IPM_JOB=301",
                "EVAL_VIEW_JOB=302",
                f"IPM_DIR={ipm_dir}",
                f"VIEW_DIR={view_dir}",
                "",
            ]
        )
    )


def _stub_slurm(bin_dir: Path, log: Path, scontrol_ok: bool = True) -> None:
    """Install stub scontrol and scancel that append their argv to a log.

    Args:
        bin_dir: Directory created and prepended to PATH.
        log: File that receives one line per stub call.
        scontrol_ok: If False, scontrol exits 1 so eval retarget fails.
    """
    bin_dir.mkdir()
    status = "0" if scontrol_ok else "1"
    _write_exec(
        bin_dir / "scontrol",
        "#!/bin/bash\n"
        f'printf "scontrol %s\\n" "$*" >> "{log}"\n'
        f"exit {status}\n",
    )
    _write_exec(
        bin_dir / "scancel",
        "#!/bin/bash\n"
        f'printf "scancel %s\\n" "$*" >> "{log}"\n'
        "exit 0\n",
    )


def test_done_chunk_retargets_eval_and_cancels_spare_chunks(tmp_path):
    """The IPM chunk that writes DONE retargets eval and cancels only IPM spare chunks.

    Eval release cancels spare chunks so eval does not wait on empty walltime
    slots. Chunk 101 finishing must point EVAL_IPM_JOB 301 at afterok:101 and
    scancel 102 and 103. View jobs 201 and eval 302 must be left alone.

    Args:
        tmp_path: Fake IPM/view dirs, jobs file, and stub SLURM bin.
    """
    ipm = tmp_path / "ipm"
    view = tmp_path / "view"
    ipm.mkdir()
    view.mkdir()
    (ipm / "DONE").write_text("ok\n")
    jobs = tmp_path / "phase2-jobs.txt"
    _jobs_file(jobs, ipm, view)
    log = tmp_path / "slurm.log"
    bin_dir = tmp_path / "bin"
    _stub_slurm(bin_dir, log)
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    result = subprocess.run(
        ["bash", "scripts/phase2_release_eval.sh", str(jobs), str(ipm), "101"],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    text = log.read_text()
    assert "scontrol update JobId=301 Dependency=afterok:101" in text
    assert "scancel 102" in text
    assert "scancel 103" in text
    assert "scancel 201" not in text
    assert "JobId=302" not in text


def test_stop_does_not_release_eval(tmp_path):
    """STOP blocks eval release even when DONE is also present.

    A real failure writes STOP. Eval must not start, and spare chunks must
    not be cancelled by this script.

    Args:
        tmp_path: Fake run dirs with both DONE and STOP.
    """
    ipm = tmp_path / "ipm"
    view = tmp_path / "view"
    ipm.mkdir()
    view.mkdir()
    (ipm / "DONE").write_text("ok\n")
    (ipm / "STOP").write_text("fail\n")
    jobs = tmp_path / "phase2-jobs.txt"
    _jobs_file(jobs, ipm, view)
    log = tmp_path / "slurm.log"
    bin_dir = tmp_path / "bin"
    _stub_slurm(bin_dir, log)
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    result = subprocess.run(
        ["bash", "scripts/phase2_release_eval.sh", str(jobs), str(ipm), "101"],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert not log.exists() or log.read_text() == ""
    assert "Not releasing eval" in result.stdout


def test_failed_eval_retarget_leaves_spare_chunks(tmp_path):
    """If scontrol cannot retarget eval, spare chunks stay so the original afterok can fire.

    Cancelling spares after a failed retarget would leave eval with no
    remaining dependency.

    Args:
        tmp_path: Fake run dirs and a stub scontrol that exits 1.
    """
    ipm = tmp_path / "ipm"
    view = tmp_path / "view"
    ipm.mkdir()
    view.mkdir()
    (ipm / "DONE").write_text("ok\n")
    jobs = tmp_path / "phase2-jobs.txt"
    _jobs_file(jobs, ipm, view)
    log = tmp_path / "slurm.log"
    bin_dir = tmp_path / "bin"
    _stub_slurm(bin_dir, log, scontrol_ok=False)
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    result = subprocess.run(
        ["bash", "scripts/phase2_release_eval.sh", str(jobs), str(ipm), "101"],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    text = log.read_text()
    assert "scontrol update JobId=301 Dependency=afterok:101" in text
    assert "scancel" not in text


def test_sbatch_scripts_use_absolute_python_and_drop_mail_placeholder():
    """SLURM scripts source the absolute LSS Python and do not contain the mail placeholder.

    Jobs call the env interpreter with PYTHONNOUSERSITE=1. A bare ``python``
    line would inherit the launch shell. The Phase 2 train sbatch calls
    phase2_release_eval.sh. The launcher uses the bash-only weight check
    before submit. bash -n checks that the scripts parse.
    """
    scripts = [
        "scripts/train_phase2.sbatch",
        "scripts/eval_phase2.sbatch",
        "scripts/cache_phase2.sbatch",
        "scripts/finalize_phase2_cache.sbatch",
        "scripts/collect_phase2.sbatch",
        "scripts/train_gpu.sbatch",
        "scripts/debug_gpu_short.sbatch",
    ]
    helper = (ROOT / "scripts" / "use_lss_python.sh").read_text()
    assert "PYTHONNOUSERSITE=1" in helper
    assert "${CONDA_PREFIX_LSS:-/scratch/${USER}/envs/lss}/bin/python" in helper
    for name in scripts:
        text = (ROOT / name).read_text()
        assert "source scripts/use_lss_python.sh" in text
        assert "YOUR_EMAIL@northeastern.edu" not in text
        assert "\npython " not in text
        subprocess.check_call(["bash", "-n", name], cwd=ROOT)
    train = (ROOT / "scripts" / "train_phase2.sbatch").read_text()
    assert "phase2_release_eval.sh" in train
    assert '"${LSS_PYTHON}" -c \'import socket' in train
    launcher = (ROOT / "scripts" / "run_phase2_full.sh").read_text()
    assert "check_pretrained_weights.sh" in launcher
    assert "LSS_MAIL_USER" in launcher
    assert "${USER}@northeastern.edu" in launcher
    assert "YOUR_EMAIL@northeastern.edu" not in launcher
    for name in (
        "scripts/use_lss_python.sh",
        "scripts/phase2_release_eval.sh",
        "scripts/check_pretrained_weights.sh",
        "scripts/run_phase2_full.sh",
    ):
        subprocess.check_call(["bash", "-n", name], cwd=ROOT)
