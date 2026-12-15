"""Cosine learning rate with a linear warmup, stepped once per optimizer step."""

from __future__ import annotations

import math


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    """LR for the step that is about to run. step is zero-based."""
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if min_lr < 0 or base_lr <= 0:
        raise ValueError("learning rates must be positive")
    clamped = min(int(step), int(total_steps))
    if warmup_steps > 0 and clamped < warmup_steps:
        return base_lr * float(clamped + 1) / float(warmup_steps)
    span = max(1, int(total_steps) - int(warmup_steps))
    progress = (clamped - int(warmup_steps)) / float(span)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
