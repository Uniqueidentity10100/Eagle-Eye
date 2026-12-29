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
    def __init__(
        self,
        in_channels: int,
        context_channels: int,
        depth_bins: int,
        fused: bool = False,
    ) -> None:
        super().__init__()
        if depth_bins < 1:
            raise ValueError("depth_bins must be positive")
        self.depth_bins = depth_bins
        self.context_channels = context_channels
        self.fused = bool(fused)
        self.depth_head = nn.Conv2d(in_channels, depth_bins, kernel_size=1)
        self.context_head = nn.Conv2d(in_channels, context_channels, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(f"lift expected (B, C, H, W), got {tuple(features.shape)}")
        if self.fused:
            # One 1x1 convolution instead of two. Weights stay the two heads,
            # so a checkpoint trained with the default lift still loads.
            weight = torch.cat([self.depth_head.weight, self.context_head.weight], dim=0)
            bias = torch.cat([self.depth_head.bias, self.context_head.bias], dim=0)
            packed = F.conv2d(features, weight, bias)
            depth_logits, context = packed.split([self.depth_bins, self.context_channels], dim=1)
        else:
            depth_logits = self.depth_head(features)
            context = self.context_head(features)
        depth_prob = F.softmax(depth_logits, dim=1)
        return context.unsqueeze(2) * depth_prob.unsqueeze(1)
