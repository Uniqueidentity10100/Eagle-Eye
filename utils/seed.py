"""Fixed seeds for torch, numpy, and the Python random module.

A resumed run restores the captured RNG from ``last.pt`` after this
initial seed, so the first ``set_seed`` only has to put a fresh process
into a known state.
"""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and torch, and freeze cuDNN algorithm choice.

    Deterministic cuDNN matters because a walltime resume has to match an
    uninterrupted run. Benchmark mode would pick kernels from timing.

    Args:
        seed (int): Shared seed for every RNG this process owns.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
