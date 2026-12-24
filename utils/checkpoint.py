"""Checkpoint save/load and a writable directory for last.pt.

A checkpoint is enough to continue a run: model, optimizer, AMP scaler,
step, cosine schedule, and the Python / NumPy / torch RNG. The git commit
and seed are stored beside those tensors so a results row can name the run.

Resume reads step, epoch, batch, optimizer, schedule, and RNG from
``last.pt`` only. ``progress.json`` is a status file and can be ahead of
the checkpoint after a crash between a step and the next save.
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
    """Return a writable checkpoint directory, falling back if the preferred path fails.

    Scratch on Explorer can be missing or full. A local ``outputs/checkpoints``
    fallback keeps a dummy or debug run from dying on mkdir.

    Args:
        preferred (str): Configured checkpoint directory, often on scratch.
        fallback (Path): Directory to use when ``preferred`` is not writable.

    Returns:
        Path: Directory that accepted a write probe.
    """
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
    """HEAD of this repo, or ``unknown`` when git is not available.

    Results rows have to name the commit that produced a checkpoint. A
    missing git binary should not stop training, so the fallback is a
    literal ``unknown``.

    Args:
        repo (Path | None): Repository root. Defaults to the parent of ``utils``.

    Returns:
        str: Full commit hash, or ``unknown``.
    """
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


def capture_rng_state() -> dict:
    """Snapshot Python, NumPy, torch CPU, and CUDA RNG for a later resume.

    Returns:
        dict: Keys ``python``, ``numpy``, ``torch``, and optionally ``cuda``.
    """
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _cpu_byte_rng(tensor) -> torch.Tensor:
    """RNG restore needs a CPU ByteTensor. torch.load(map_location=cuda) moves it.

    ``torch.set_rng_state`` rejects a CUDA tensor and a non-uint8 dtype.
    Loading with ``map_location=cuda`` moves every ByteTensor onto the GPU,
    so restore has to copy back to CPU uint8 first.

    Args:
        tensor: RNG state tensor, possibly on CUDA or a non-byte dtype.

    Returns:
        torch.Tensor: CPU tensor of dtype uint8.
    """
    return tensor.cpu().to(torch.uint8)


def restore_rng_state(state: dict) -> None:
    """Restore Python, NumPy, torch, and CUDA RNG from a checkpoint snapshot.

    Args:
        state (dict): Mapping produced by ``capture_rng_state``. Empty is a no-op.
    """
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(_cpu_byte_rng(state["torch"]))
    if state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([_cpu_byte_rng(item) for item in state["cuda"]])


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
    """Write model, optimizer, scaler, counters, config, and RNG to ``path``.

    The cosine horizon is stored with the weights so a later chunk that
    asks for a different ``--steps`` still follows the original schedule.

    Args:
        path (Path): Destination file, usually ``last.pt``.
        model: Module whose ``state_dict`` is saved.
        optimizer: Optimizer whose ``state_dict`` is saved.
        scaler: AMP GradScaler whose ``state_dict`` is saved.
        progress (dict): ``epoch``, ``batch_in_epoch``, and ``step``.
        cfg (dict): Config snapshot stored beside the tensors.
        schedule (dict | None): Cosine horizon and rates, or None.
        git_commit_hash (str | None): Commit recorded for the results row.
        seed (int | None): Training seed recorded for the results row.
    """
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
    """Load a checkpoint dict and require the resume keys.

    ``weights_only=False`` is required because the payload holds Python and
    NumPy RNG tuples, not only tensors. Older torch builds lack that flag.

    Args:
        path (Path): Checkpoint file.
        map_location: Device or string passed to ``torch.load``.

    Returns:
        dict: Checkpoint payload including model, optimizer, scaler, and counters.
    """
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
    """Load ``path`` into the live model, optimizer, and scaler, then restore RNG.

    Callers take step, epoch, and batch from the returned dict. Those
    counters, the optimizer, the schedule, and the RNG come from this
    file only, never from ``progress.json``.

    Args:
        path (Path): Checkpoint file, usually ``last.pt``.
        model: Module that receives the saved weights.
        optimizer: Optimizer that receives the saved state.
        scaler: AMP GradScaler that receives the saved state.
        map_location: Device passed through to ``torch.load``.

    Returns:
        dict: Full checkpoint payload, including counters and optional schedule.
    """
    # map_location moves every tensor, including the CPU RNG ByteTensors.
    # Model weights are copied into parameters that already live on the
    # training device. Optimizer.load_state_dict casts Adam state onto each
    # parameter's device. The cosine schedule is restored later as Python
    # numbers, not as a device tensor. RNG restore moves those states back
    # to CPU uint8.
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
