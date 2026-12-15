"""Decide online vs offline wandb without importing wandb or torch."""

from __future__ import annotations

import os
import socket

OFFLINE_MESSAGE = (
    "api.wandb.ai is not reachable from this compute node. "
    "WANDB_MODE=offline. Upload later from the login node: bash scripts/sync_wandb.sh"
)
ALREADY_OFFLINE_MESSAGE = (
    "WANDB_MODE=offline. Upload later from the login node: bash scripts/sync_wandb.sh"
)

_KEEP = frozenset({"offline", "disabled", "dryrun"})


def choose_wandb_mode(reachable: bool, current: str | None) -> str | None:
    """Mode to write into the environment, or None to leave it unset.

    An explicit offline, disabled, or dryrun mode is kept. If the API host
    is unreachable and the mode was not set, the run goes offline.
    """
    mode = (current or "").strip().lower()
    if mode in _KEEP:
        return mode
    if reachable:
        return None
    return "offline"


def probe_wandb_api(timeout: float = 5.0) -> bool:
    """True when a TCP connection to api.wandb.ai:443 succeeds."""
    try:
        with socket.create_connection(("api.wandb.ai", 443), timeout=timeout):
            return True
    except OSError:
        return False


def apply_wandb_mode(reachable: bool) -> str | None:
    """Set WANDB_MODE=offline when the API host is unreachable.

    Returns a log line, or None when wandb can stay on its current setting.
    """
    current = os.environ.get("WANDB_MODE")
    chosen = choose_wandb_mode(reachable, current)
    if chosen is None:
        return None
    if chosen == "offline":
        if (current or "").strip().lower() != "offline":
            os.environ["WANDB_MODE"] = "offline"
            return OFFLINE_MESSAGE
        return ALREADY_OFFLINE_MESSAGE
    os.environ["WANDB_MODE"] = chosen
    return None


def ensure_wandb_mode(timeout: float = 5.0) -> str | None:
    return apply_wandb_mode(probe_wandb_api(timeout))
