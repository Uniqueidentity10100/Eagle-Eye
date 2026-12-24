"""Phase 3 six-camera LSS wiring and the Explorer launch guards."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import torch

from models.lss import LiftSplatShoot, build_model
from utils.config import load_config
from utils.visibility import surround_mask

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = (-50.0, 50.0, 0.5)


def test_phase3_config_is_six_camera_lss_with_phase2_budget():
    cfg = load_config(ROOT / "configs" / "phase3_lss.yaml")
    debug = load_config(ROOT / "configs" / "phase3_debug.yaml")
    assert cfg["model"]["kind"] == "lss"
    assert cfg["model"]["backbone"] == "resnet18"
    assert cfg["model"]["pretrained"] is True
    assert len(cfg["data"]["cameras"]) == 6
    assert cfg["train"]["batch_size"] == 16
    assert cfg["train"]["steps"] == 35180
    assert cfg["train"]["epochs"] == 20
    assert cfg["train"]["save_every"] == 1000
    assert debug["train"]["steps"] == 20
    assert debug["data"]["cameras"] == cfg["data"]["cameras"]


def test_resnet18_lss_forward_without_downloading_weights():
    torch.manual_seed(0)
    model = LiftSplatShoot(
        x_bound=BOUNDS,
        y_bound=BOUNDS,
        d_bound=(1.0, 5.0, 1.0),
        backbone_channels=8,
        context_channels=8,
        backbone="resnet18",
        pretrained=False,
    )
    model.eval()
    images = torch.randn(1, 6, 3, 64, 128)
    with torch.no_grad():
        logits = model(images)
    assert logits.shape == (1, 2, 200, 200)
    assert torch.isfinite(logits).all()


def test_build_model_reads_phase3_backbone():
    cfg = load_config(ROOT / "configs" / "phase3_lss.yaml")
    cfg["model"]["pretrained"] = False
    model = build_model(cfg)
    assert model.backbone.name == "resnet18"


def test_surround_mask_covers_more_than_the_front_wedge():
    from models.lss import default_extrinsics, default_intrinsics
    from utils.visibility import frustum_mask

    height, width = 64, 128
    intrinsics = default_intrinsics(1, 6, height, width, torch.device("cpu"), torch.float32)
    extrinsics = default_extrinsics(1, 6, torch.device("cpu"), torch.float32)
    # Put each camera above the ground so the border rays can hit z = 0.
    extrinsics[:, :, 2, 3] = 1.5
    front = frustum_mask(intrinsics[:, 0], extrinsics[:, 0], (height, width), BOUNDS, BOUNDS)
    union = surround_mask(intrinsics, extrinsics, (height, width), BOUNDS, BOUNDS)
    assert union.shape == front.shape
    assert int(union.sum()) >= int(front.sum())
    assert bool((union | front).equal(union))


def _write_exec(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def test_phase3_done_chunk_reuses_release_eval(tmp_path):
    ckpt = tmp_path / "lss"
    ckpt.mkdir()
    (ckpt / "DONE").write_text("ok\n")
    jobs = tmp_path / "phase3-jobs.txt"
    jobs.write_text(
        "\n".join(
            [
                "LSS_JOBS=401,402,403",
                "EVAL_LSS_JOB=501",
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
    text = log.read_text()
    assert "scontrol update JobId=501 Dependency=afterok:401" in text
    assert "scancel 402" in text
    assert "scancel 403" in text


def test_lss_resnet_trains_conv_weights_and_freezes_batchnorm():
    model = LiftSplatShoot(
        x_bound=BOUNDS,
        y_bound=BOUNDS,
        d_bound=(1.0, 5.0, 1.0),
        backbone_channels=8,
        context_channels=8,
        backbone="resnet18",
        pretrained=False,
    )
    model.train()
    conv = [param for name, param in model.backbone.named_parameters() if param.ndim == 4]
    batch_norms = [module for module in model.backbone.modules() if isinstance(module, torch.nn.BatchNorm2d)]
    assert conv and all(param.requires_grad for param in conv)
    assert batch_norms
    assert all(not module.training for module in batch_norms)
    assert all(module.weight is not None and not module.weight.requires_grad for module in batch_norms)


def test_check_pretrained_weights_is_bash_only_and_rejects_a_missing_file(tmp_path):
    script = (ROOT / "scripts" / "check_pretrained_weights.sh").read_text()
    assert "python" not in script.split("Cache them on a CPU compute node:")[0]
    assert "sha256sum" in script
    env = os.environ.copy()
    env["TORCH_HOME"] = str(tmp_path / "torch")
    result = subprocess.run(
        ["bash", "scripts/check_pretrained_weights.sh", "configs/phase3_lss.yaml"],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "resnet18-f37072fd.pth" in result.stderr
    assert "srun --partition=short" in result.stderr


def test_phase3_launchers_check_weights_before_sbatch():
    for name in ("scripts/run_phase3_full.sh", "scripts/run_phase3_debug.sh", "scripts/run_phase3_overfit.sh"):
        text = (ROOT / name).read_text()
        assert "check_pretrained_weights.sh" in text
        assert text.index("check_pretrained_weights.sh") < text.index("sbatch --parsable")
        assert "train.py" not in text
        assert "eval.py" not in text
        subprocess.check_call(["bash", "-n", name], cwd=ROOT)
    train = (ROOT / "scripts" / "train_phase3.sbatch").read_text()
    assert "phase2_release_eval.sh" in train
    assert "source scripts/use_lss_python.sh" in train
    assert "-eq 143" in train
    assert "-eq 137" in train
    assert "do not write STOP" in train
    assert "progress.json" not in train
    debug = (ROOT / "docs" / "phase3.md").read_text()
    assert "sacct" in debug
    assert "report_phase3_release.sh" in debug
    assert "eval Start" in debug or "eval start" in debug
    report = (ROOT / "scripts" / "report_phase3_release.sh").read_text()
    assert "sacct" in report
    assert "spare" in report
    for name in (
        "scripts/train_phase3.sbatch",
        "scripts/eval_phase3.sbatch",
        "scripts/collect_phase3.sbatch",
        "scripts/report_phase3_release.sh",
        "scripts/run_phase3_overfit.sh",
        "scripts/overfit_phase3.sbatch",
        "scripts/check_pretrained_weights.sh",
    ):
        subprocess.check_call(["bash", "-n", name], cwd=ROOT)
