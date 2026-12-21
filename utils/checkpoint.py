"""Checkpoint save/load and a writable directory for last.pt.

A checkpoint is enough to continue a run: model, optimizer, AMP scaler,
step, cosine schedule, and the Python / NumPy / torch RNG. The git commit
and seed are stored beside those tensors so a results row can name the run.
"""

from __future__ import annotations

import logging
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger(__name__)


def prepare_checkpoint_dir(preferred: str, fallback: Path) -> Path:
    path = Path(preferred)
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok")
        probe.unlink()
        return path
    except OSError as exc:
        log.warning("checkpoint dir %s is not writable (%s); using %s", path, exc, fallback)
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def git_commit(repo: Path | None = None) -> str:
    """HEAD of this repo, or ``unknown`` when git is not available."""
    root = repo or Path(__file__).resolve().parents[1]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def _cpu_byte(tensor):
    if torch.is_tensor(tensor):
        return tensor.detach().to("cpu")
    return tensor


def capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": _cpu_byte(torch.get_rng_state()),
    }
    if torch.cuda.is_available():
        state["cuda"] = [_cpu_byte(item) for item in torch.cuda.get_rng_state_all()]
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available() and hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state"):
        state["mps"] = _cpu_byte(torch.mps.get_rng_state())
    return state


def restore_rng_state(state: dict) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # Checkpoints loaded with map_location=mps/cuda move these ByteTensors.
    # torch.set_rng_state only accepts a CPU ByteTensor.
    torch.set_rng_state(_cpu_byte(state["torch"]))
    if state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([_cpu_byte(item) for item in state["cuda"]])
    mps = getattr(torch.backends, "mps", None)
    if (
        state.get("mps") is not None
        and mps is not None
        and mps.is_available()
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "set_rng_state")
    ):
        torch.mps.set_rng_state(_cpu_byte(state["mps"]))


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scaler,
    progress: dict,
    cfg: dict,
    schedule: dict | None = None,
    git_commit_hash: str | None = None,
    seed: int | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": int(progress["epoch"]),
        "batch_in_epoch": int(progress["batch_in_epoch"]),
        "step": int(progress["step"]),
        "config": cfg,
        "rng": capture_rng_state(),
    }
    if schedule is not None:
        payload["schedule"] = {
            "total_steps": int(schedule["total_steps"]),
            "warmup_steps": int(schedule["warmup_steps"]),
            "base_lr": float(schedule["base_lr"]),
            "min_lr": float(schedule["min_lr"]),
        }
    if git_commit_hash is not None:
        payload["git_commit"] = str(git_commit_hash)
    if seed is not None:
        payload["seed"] = int(seed)
    torch.save(payload, path)
    log.info("saved checkpoint %s (epoch=%s step=%s)", path, progress["epoch"], progress["step"])


def load_checkpoint(path: Path, map_location) -> dict:
    try:
        state = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        state = torch.load(path, map_location=map_location)
    required = ("model", "optimizer", "scaler", "epoch", "batch_in_epoch", "step")
    missing = [key for key in required if key not in state]
    if missing:
        raise KeyError(f"checkpoint {path} is missing keys {missing}")
    return state


def restore_checkpoint(path: Path, model, optimizer, scaler, map_location) -> dict:
    state = load_checkpoint(path, map_location)
    try:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"Checkpoint {path} does not match this model or optimizer. "
            "Start a new CHECKPOINT_DIR, or pass --no-resume. "
            f"{exc}"
        ) from exc
    if state.get("rng"):
        restore_rng_state(state["rng"])
        log.info("restored RNG from %s", path)
    else:
        log.warning("checkpoint %s has no RNG state; a resumed run will not match an uninterrupted one", path)
    return state
