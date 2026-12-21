"""Pick CUDA, then Apple MPS, then CPU, and decide whether AMP is real.

CUDA keeps the Phase 2 bf16 path. MPS uses autocast only when a probe shows
the requested dtype actually changes the compute dtype. Otherwise training
stays in fp32. Grid-sample backward is missing on current MPS builds, so the
CPU fallback is enabled before the first model op.
"""

from __future__ import annotations

import logging
import os
import warnings
from contextlib import nullcontext

import torch

log = logging.getLogger(__name__)


class NullScaler:
    """AMP scaler stand-in for fp32, bf16, and devices without GradScaler."""

    def scale(self, loss):
        return loss

    def step(self, optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        return None

    def unscale_(self, optimizer) -> None:
        return None

    def is_enabled(self) -> bool:
        return False

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state) -> None:
        return None


def enable_mps_fallback() -> None:
    """Allow unimplemented MPS ops to run on CPU. Harmless on CUDA and CPU."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if mps_available():
        enable_mps_fallback()
        return torch.device("mps")
    return torch.device("cpu")


def pin_memory() -> bool:
    return bool(torch.cuda.is_available())


def non_blocking(device: torch.device) -> bool:
    return device.type == "cuda"


def requested_amp_dtype(cfg: dict) -> torch.dtype | None:
    name = str(cfg.get("train", {}).get("amp_dtype", "bf16")).lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    if name in ("fp32", "float32", "none", ""):
        return None
    raise ValueError(f"train.amp_dtype must be bf16, fp16, or fp32, got {name}")


def _autocast_changes_dtype(device_type: str, dtype: torch.dtype) -> bool:
    if device_type == "cpu":
        return False
    try:
        sample = torch.ones(2, 3, 8, 8, device=device_type)
        conv = torch.nn.Conv2d(3, 2, 1).to(device_type)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with torch.amp.autocast(device_type=device_type, dtype=dtype):
                out = conv(sample)
        return out.dtype == dtype
    except Exception:
        return False


def amp_settings(cfg: dict, device: torch.device) -> tuple[bool, torch.dtype | None]:
    """Return ``(amp_enabled, autocast_dtype)`` for this device.

    ``autocast_dtype`` is None when AMP is off. CUDA may still use the default
    fp16 autocast when the config does not ask for bf16.
    """
    if not bool(cfg.get("train", {}).get("amp", False)):
        return False, None
    requested = requested_amp_dtype(cfg)
    if device.type == "cuda":
        return True, requested
    if device.type == "mps":
        enable_mps_fallback()
        candidates = []
        if requested is not None:
            candidates.append(requested)
        for dtype in (torch.bfloat16, torch.float16):
            if dtype not in candidates:
                candidates.append(dtype)
        for dtype in candidates:
            if _autocast_changes_dtype("mps", dtype):
                if requested is not None and dtype != requested:
                    log.info("MPS does not support autocast %s; using %s", requested, dtype)
                return True, dtype
        log.info("MPS autocast is unavailable; training in fp32")
        return False, None
    return False, None


def make_scaler(enabled: bool, device: torch.device, amp_dtype: torch.dtype | None):
    """Loss scaler. bf16 and MPS/CPU stay unscaled."""
    if not enabled or amp_dtype != torch.float16 or device.type != "cuda":
        return NullScaler()
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=True)
        except (TypeError, ValueError, RuntimeError):
            pass
    return torch.cuda.amp.GradScaler(enabled=True)


def autocast(enabled: bool, dtype: torch.dtype | None, device: torch.device):
    if not enabled or device.type not in ("cuda", "mps"):
        return nullcontext()
    kwargs = {"device_type": device.type, "enabled": True}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return torch.amp.autocast(**kwargs)


def describe_device(device: torch.device, amp: bool, amp_dtype: torch.dtype | None) -> str:
    if not amp or amp_dtype is None:
        precision = "fp32"
    elif amp_dtype == torch.bfloat16:
        precision = "amp-bf16"
    elif amp_dtype == torch.float16:
        precision = "amp-fp16"
    else:
        precision = f"amp-{amp_dtype}"
    return f"{device.type} {precision}"
