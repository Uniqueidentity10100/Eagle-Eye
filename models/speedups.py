"""Opt-in training speedups. Defaults leave Phase 4 math unchanged.

channels_last and torch.compile wrap the module after it is built. The
reference configs omit both flags. torch.compile on torch 2.5.1 can
graph-break at scatter_add and at the fp32 geometry autocast block, and
the first step includes compile time.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def apply_channels_last(model: nn.Module, images: torch.Tensor | None = None):
    """Move 4-D convolution weights, and optionally a 4-D or 5-D image batch, to NHWC."""
    model = model.to(memory_format=torch.channels_last)
    if images is None:
        return model, None
    if images.ndim == 4:
        return model, images.contiguous(memory_format=torch.channels_last)
    if images.ndim == 5:
        batch, cameras, channels, height, width = images.shape
        flat = images.reshape(batch * cameras, channels, height, width)
        flat = flat.contiguous(memory_format=torch.channels_last)
        return model, flat.view(batch, cameras, channels, height, width)
    raise ValueError(f"channels_last expects 4-D or 5-D images, got {tuple(images.shape)}")


def maybe_compile(model: nn.Module, enabled: bool, backend: str | None = None) -> nn.Module:
    """Compile when asked. torch 2.5.1 may graph-break; the first step is slow.

    The default inductor backend needs a working C++ compiler. Tests can pass
    backend="eager" so the suite does not depend on that toolchain.
    """
    if not enabled:
        return model
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile is not available in this PyTorch")
    if backend:
        return torch.compile(model, backend=backend)
    return torch.compile(model)


def speedup_flags(cfg: dict) -> dict:
    model_cfg = cfg.get("model") or {}
    train_cfg = cfg.get("train") or {}
    return {
        "splat": str(model_cfg.get("splat", "scatter_add")),
        "cache_frustum_grid": bool(model_cfg.get("cache_frustum_grid", False)),
        "fused_lift": bool(model_cfg.get("fused_lift", False)),
        "channels_last": bool(train_cfg.get("channels_last", False) or model_cfg.get("channels_last", False)),
        "compile": bool(train_cfg.get("compile", False) or model_cfg.get("compile", False)),
    }
