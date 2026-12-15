"""Lift image features into a depth frustum.

A 1x1 convolution predicts a categorical depth distribution at each feature
pixel, and a second 1x1 predicts a context vector. The context is multiplied
by the depth probabilities, so every pixel becomes a ray of 3D features.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Lift(nn.Module):
    def __init__(self, in_channels: int, context_channels: int, depth_bins: int) -> None:
        super().__init__()
        if depth_bins < 1:
            raise ValueError("depth_bins must be positive")
        self.depth_bins = depth_bins
        self.depth_head = nn.Conv2d(in_channels, depth_bins, kernel_size=1)
        self.context_head = nn.Conv2d(in_channels, context_channels, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(f"lift expected (B, C, H, W), got {tuple(features.shape)}")
        depth_prob = F.softmax(self.depth_head(features), dim=1)
        context = self.context_head(features)
        return context.unsqueeze(2) * depth_prob.unsqueeze(1)
