"""Checkpoint save/load and a writable directory for last.pt."""

from __future__ import annotations

import logging
from pathlib import Path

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


def save_checkpoint(path: Path, model, optimizer, scaler, progress: dict, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": int(progress["epoch"]),
            "batch_in_epoch": int(progress["batch_in_epoch"]),
            "step": int(progress["step"]),
            "config": cfg,
        },
        path,
    )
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
    return state
