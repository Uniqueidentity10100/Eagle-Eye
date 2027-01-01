"""Resume restores the full training state, and the launcher only submits."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from data.cache import belongs_to_shard, label_spec, manifest_status, write_manifest
from utils.checkpoint import capture_rng_state, restore_rng_state
from utils.status import run_flags

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = (-50.0, 50.0, 0.5)


def _same(left, right, path="state"):
    if torch.is_tensor(left) or torch.is_tensor(right):
        assert torch.is_tensor(left) and torch.is_tensor(right), path
        if torch.is_floating_point(left):
            torch.testing.assert_close(left, right)
        else:
            assert torch.equal(left, right), path
        return
    if isinstance(left, dict):
        assert left.keys() == right.keys(), path
        for key in left:
            _same(left[key], right[key], f"{path}.{key}")
        return
    if isinstance(left, (list, tuple)):
        assert len(left) == len(right), path
        for index, (item, other) in enumerate(zip(left, right)):
            _same(item, other, f"{path}[{index}]")
        return
    if isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
        return
    assert left == right, path


def _train(directory: Path, extra: list[str]) -> None:
    env = os.environ.copy()
    env["CHECKPOINT_DIR"] = str(directory)
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.check_call(
        [sys.executable, "train.py", "--config", "configs/phase2_debug.yaml", "--dummy", *extra],
        cwd=ROOT,
        env=env,
    )


def _load(directory: Path) -> dict:
    try:
        return torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(directory / "last.pt", map_location="cpu")


def test_rng_capture_roundtrip():
    torch.manual_seed(0)
    torch.randn(3)
    saved = capture_rng_state()
    expected = torch.randn(4)
    torch.manual_seed(1)
    restore_rng_state(saved)
    torch.testing.assert_close(torch.randn(4), expected)


class _MappedRngTensor:
    """Stand-in for an RNG tensor that torch.load moved off a CPU ByteTensor.

    restore_rng_state has to call .cpu() and then cast to uint8. Passing this
    object straight to torch.set_rng_state is the old failure.
    """

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor.detach().to(dtype=torch.int16).cpu()
        self.cpu_calls = 0

    def cpu(self) -> torch.Tensor:
        self.cpu_calls += 1
        return self._tensor.cpu()


def test_restore_rng_state_accepts_non_byte_tensors():
    torch.manual_seed(0)
    torch.randn(3)
    saved = capture_rng_state()
    expected = torch.randn(4)
    mapped = dict(saved)
    mapped["torch"] = _MappedRngTensor(saved["torch"])
    if saved.get("cuda"):
        mapped["cuda"] = [_MappedRngTensor(item) for item in saved["cuda"]]
    torch.manual_seed(1)
    restore_rng_state(mapped)
    torch.testing.assert_close(torch.randn(4), expected)
    assert mapped["torch"].cpu_calls == 1
    if saved.get("cuda"):
        assert all(item.cpu_calls == 1 for item in mapped["cuda"])


def test_interrupted_run_matches_uninterrupted(tmp_path):
    """One process stopped after a step, then resumed, matches a single 3-step run.

    The second process asks for a different `--steps` count. The cosine horizon
    has to come from the checkpoint, not from that new count, or the weights
    diverge. SIGTERM uses this same checkpoint writer and exits 2.
    """
    full = tmp_path / "full"
    split = tmp_path / "split"
    _train(full, ["--steps", "3", "--max-steps", "3", "--no-resume"])
    _train(split, ["--steps", "3", "--max-steps", "1", "--no-resume"])
    _train(split, ["--steps", "2", "--max-steps", "2"])
    uninterrupted = _load(full)
    resumed = _load(split)
    assert uninterrupted["step"] == resumed["step"] == 3
    assert uninterrupted["schedule"]["total_steps"] == resumed["schedule"]["total_steps"] == 3
    assert uninterrupted["seed"] == resumed["seed"] == 0
    assert uninterrupted["git_commit"] == resumed["git_commit"]
    assert len(uninterrupted["git_commit"]) >= 7
    _same(uninterrupted["model"], resumed["model"], "model")
    _same(uninterrupted["optimizer"], resumed["optimizer"], "optimizer")
    _same(uninterrupted["scaler"], resumed["scaler"], "scaler")
    _same(uninterrupted["rng"], resumed["rng"], "rng")
    record = json.loads((split / "run.json").read_text())
    assert record["seed"] == 0
    assert record["config"] == "configs/phase2_debug.yaml"
    assert record["git_commit"] == resumed["git_commit"]
    assert record["checkpoint_dir"] == str(split)
    assert not (split / "DONE").exists()


def test_progress_json_ahead_of_last_pt_does_not_change_resume(tmp_path):
    """progress.json is status only. Resume step, epoch, batch, optimizer, and RNG come from last.pt."""
    _train(tmp_path, ["--steps", "2", "--max-steps", "2", "--no-resume"])
    saved = _load(tmp_path)
    assert saved["step"] == 2
    progress_path = tmp_path / "progress.json"
    progress = json.loads(progress_path.read_text())
    progress["step"] = 99
    progress["epoch"] = 7
    progress["batch_in_epoch"] = 50
    progress_path.write_text(json.dumps(progress) + "\n")

    env = os.environ.copy()
    env["CHECKPOINT_DIR"] = str(tmp_path)
    env["PYTHONUNBUFFERED"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "train.py",
            "--config",
            "configs/phase2_debug.yaml",
            "--dummy",
            "--steps",
            "1",
            "--max-steps",
            "1",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    assert "progress.json is not a checkpoint" in output
    assert "step=2" in output
    resumed = _load(tmp_path)
    assert resumed["step"] == 3
    assert resumed["epoch"] == saved["epoch"]
    assert resumed["batch_in_epoch"] == saved["batch_in_epoch"]
    assert resumed["schedule"]["total_steps"] == saved["schedule"]["total_steps"]
    optimizer_steps = [
        int(slot["step"])
        for slot in resumed["optimizer"]["state"].values()
        if "step" in slot
    ]
    assert optimizer_steps
    assert all(step == resumed["step"] for step in optimizer_steps)
    assert resumed.get("rng")


def test_sigterm_saves_and_exits_2(tmp_path):
    env = os.environ.copy()
    env["CHECKPOINT_DIR"] = str(tmp_path)
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [
            sys.executable,
            "train.py",
            "--config",
            "configs/phase2_debug.yaml",
            "--dummy",
            "--steps",
            "100000",
            "--no-resume",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        assert proc.stdout is not None
        seen = ""
        while "dummy step 0" not in seen:
            line = proc.stdout.readline()
            if line == "" and proc.poll() is not None:
                raise AssertionError(f"training exited before the first step:\n{seen}")
            seen += line
        proc.send_signal(signal.SIGTERM)
        code = proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
    assert code == 2
    assert (tmp_path / "last.pt").is_file()
    assert not (tmp_path / "DONE").exists()
    assert not (tmp_path / "STOP").exists()
    saved = _load(tmp_path)
    before = saved["step"]
    assert before >= 1
    optimizer_steps = [
        int(slot["step"])
        for slot in saved["optimizer"]["state"].values()
        if "step" in slot
    ]
    assert optimizer_steps
    assert all(step == before for step in optimizer_steps)
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["step"] == before
    _train(tmp_path, ["--steps", "1", "--max-steps", "1"])
    resumed = _load(tmp_path)
    assert resumed["step"] == before + 1
    resumed_steps = [
        int(slot["step"])
        for slot in resumed["optimizer"]["state"].values()
        if "step" in slot
    ]
    assert resumed_steps
    assert all(step == resumed["step"] for step in resumed_steps)


def test_shards_cover_every_index_once():
    count = 100
    shards = 16
    seen = []
    for shard in range(shards):
        seen.extend(index for index in range(count) if belongs_to_shard(index, shard, shards))
    assert sorted(seen) == list(range(count))
    try:
        belongs_to_shard(0, 16, 16)
    except ValueError:
        pass
    else:
        raise AssertionError("shard index past the end was accepted")


def test_manifest_status_requires_a_matching_spec(tmp_path):
    train = label_spec("v1.0-trainval", "train", BOUNDS, BOUNDS, ("vehicle.car",), 2)
    val = label_spec("v1.0-trainval", "val", BOUNDS, BOUNDS, ("vehicle.car",), 2)
    specs = {"train": train, "val": val}
    code, message = manifest_status(str(tmp_path), "v1.0-trainval", specs)
    assert code == 2
    assert "no label manifest" in message
    write_manifest(
        str(tmp_path),
        "v1.0-trainval",
        {
            "complete": True,
            "version": "v1.0-trainval",
            "splits": {
                "train": {"count": 10, "spec": train},
                "val": {"count": 4, "spec": val},
            },
        },
    )
    for split, count in (("train", 10), ("val", 4)):
        folder = tmp_path / "v1.0-trainval" / split
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            (folder / f"{index}.npz").write_bytes(b"npz")
    code, message = manifest_status(str(tmp_path), "v1.0-trainval", specs)
    assert code == 0
    assert "complete" in message
    (tmp_path / "v1.0-trainval" / "train" / "0.npz").unlink()
    code, message = manifest_status(str(tmp_path), "v1.0-trainval", specs)
    assert code == 2
    assert "npz files" in message
    (tmp_path / "v1.0-trainval" / "train" / "0.npz").write_bytes(b"npz")
    other = dict(train)
    other["min_visibility"] = 1
    code, message = manifest_status(str(tmp_path), "v1.0-trainval", {"train": other, "val": val})
    assert code == 1
    assert "does not match" in message


def test_unreachable_wandb_api_sets_offline(monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    from utils.wandb_net import OFFLINE_MESSAGE, apply_wandb_mode

    note = apply_wandb_mode(False)
    assert note == OFFLINE_MESSAGE
    assert os.environ["WANDB_MODE"] == "offline"
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert apply_wandb_mode(False) is None
    assert os.environ["WANDB_MODE"] == "disabled"


def test_reachable_wandb_api_leaves_the_mode_unset(monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    from utils.wandb_net import apply_wandb_mode

    assert apply_wandb_mode(True) is None
    assert "WANDB_MODE" not in os.environ


def test_archive_copies_small_checkpoints_and_warns_on_the_rest(tmp_path):
    from tools.archive_phase2 import archive_run

    source = tmp_path / "run"
    source.mkdir()
    (source / "last.pt").write_bytes(b"weights")
    (source / "run.json").write_text('{"seed": 42}\n')
    huge = source / "best.pt"
    huge.write_bytes(b"x" * 50)
    config = tmp_path / "phase2_front.yaml"
    config.write_text("seed: 42\n")
    payload = tmp_path / "eval.json"
    payload.write_text("{}\n")
    dest = tmp_path / "home" / "phase2-ipm-resnet18"
    warnings = archive_run(source, dest, config, [payload], max_bytes=16)
    assert (dest / "last.pt").read_bytes() == b"weights"
    assert (dest / "phase2_front.yaml").is_file()
    assert (dest / "eval.json").is_file()
    assert (dest / "run.json").is_file()
    assert not (dest / "best.pt").exists()
    assert any("over the 16 byte copy limit" in warning for warning in warnings)
    missing = tmp_path / "empty"
    missing.mkdir()
    warnings = archive_run(missing, tmp_path / "other", config, [], max_bytes=16)
    assert any("best.pt" in warning for warning in warnings)
    assert any("last.pt" in warning for warning in warnings)


def test_status_flags_nan_and_a_stalled_chunk():
    progress = {"step": 10, "loss": 0.4}
    chunk = {"step": 4, "slurm_job_id": "9"}
    assert run_flags(progress, chunk, job_running=False, done=False) == []
    assert run_flags({"step": 4, "loss": float("nan")}, chunk, job_running=True, done=False) == ["loss is NaN"]
    assert run_flags({"step": 4, "loss": 0.2}, chunk, job_running=True, done=False) == []
    assert run_flags({"step": 4, "loss": 0.2}, chunk, job_running=False, done=True) == []
    stalled = run_flags({"step": 4, "loss": 0.2}, chunk, job_running=False, done=False)
    assert stalled == ["step did not advance in the last job"]


def test_launcher_and_status_scripts_parse():
    launcher = (ROOT / "scripts" / "run_phase2_full.sh").read_text()
    assert "sbatch" in launcher
    assert "train.py" not in launcher
    assert "eval.py" not in launcher
    assert "PHASE2_EXTERNAL_CHAIN=1" in launcher
    train_script = (ROOT / "scripts" / "train_phase2.sbatch").read_text()
    assert "STOP" in train_script
    assert "afterany" in train_script
    assert "exit 2" in train_script or 'exit "${code}"' in train_script
    assert "-eq 143" in train_script
    assert "-eq 137" in train_script
    assert "do not write STOP" in train_script
    for name in (
        "scripts/run_phase2_full.sh",
        "scripts/status_phase2.sh",
        "scripts/train_phase2.sbatch",
        "scripts/cache_phase2.sbatch",
        "scripts/finalize_phase2_cache.sbatch",
        "scripts/collect_phase2.sbatch",
        "scripts/eval_phase2.sbatch",
        "scripts/sync_wandb.sh",
        "scripts/use_lss_python.sh",
        "scripts/phase2_release_eval.sh",
        "scripts/check_pretrained_weights.sh",
    ):
        subprocess.check_call(["bash", "-n", name], cwd=ROOT)
    assert "purged" in launcher
    assert "sync_wandb.sh" in launcher
    assert "WANDB_MODE=offline" in train_script
