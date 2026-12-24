"""Cosine learning rate with a linear warmup, stepped once per optimizer step.

Full trainval runs warm up for 500 steps to 2e-4, then cosine-decay to
1e-6 at step 35180 (20 epochs, batch 16, 1,759 steps per epoch).
"""

from __future__ import annotations

import math


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    """LR for the step that is about to run. step is zero-based.

    Warmup is linear in ``(step + 1) / warmup_steps``, so step 0 is already
    a fraction of ``base_lr`` and the last warmup step reaches ``base_lr``.
    After warmup the rate follows a half-cosine from ``base_lr`` down to
    ``min_lr``. ``step`` is clamped to ``total_steps`` so a finished run
    reports the floor rather than extrapolating the cosine.

    Args:
        step (int): Zero-based optimizer step about to run.
        total_steps (int): Schedule horizon. Full trainval uses 35180.
        warmup_steps (int): Linear warmup length. Full trainval uses 500.
        base_lr (float): Peak rate after warmup. Full trainval uses 2e-4.
        min_lr (float): Cosine floor. Full trainval uses 1e-6.

    Returns:
        float: Learning rate for this step.
    """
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
