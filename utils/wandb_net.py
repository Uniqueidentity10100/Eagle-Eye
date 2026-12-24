"""Decide online vs offline wandb without importing wandb or torch.

GPU compute nodes have no outbound internet. Probing ``api.wandb.ai``
before ``wandb.init`` lets a job fall back to offline mode instead of
hanging on the first log call. The login node later syncs those runs.
"""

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

    Args:
        reachable (bool): True when ``api.wandb.ai:443`` accepted a TCP connection.
        current (str | None): Existing ``WANDB_MODE``, if any.

    Returns:
        str | None: Mode to apply, or None to leave the environment unchanged.
    """
    mode = (current or "").strip().lower()
    if mode in _KEEP:
        return mode
    if reachable:
        return None
    return "offline"


def probe_wandb_api(timeout: float = 5.0) -> bool:
    """True when a TCP connection to api.wandb.ai:443 succeeds.

    A short timeout keeps a blocked GPU node from stalling startup. Failure
    is treated as unreachable so the job can continue offline.

    Args:
        timeout (float): Seconds to wait for the TCP handshake.

    Returns:
        bool: True if the connection succeeded.
    """
    try:
        with socket.create_connection(("api.wandb.ai", 443), timeout=timeout):
            return True
    except OSError:
        return False


def apply_wandb_mode(reachable: bool) -> str | None:
    """Set WANDB_MODE=offline when the API host is unreachable.

    Returns a log line, or None when wandb can stay on its current setting.

    Args:
        reachable (bool): Result of the API probe.

    Returns:
        str | None: Warning text for the trainer log, or None if no change
        and no reminder is needed.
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
    """Probe the wandb API and apply offline mode when the host is unreachable.

    Args:
        timeout (float): Seconds to wait for the TCP handshake.

    Returns:
        str | None: Log line from ``apply_wandb_mode``, or None.
    """
    return apply_wandb_mode(probe_wandb_api(timeout))
