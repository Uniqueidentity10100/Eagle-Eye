"""Shared camera encoder for Lift-Splat-Shoot.

Each surround image is reduced by three stride-2 convolutions (8x) into a
feature map. The same weights run on every camera. Nothing here is
pretrained: Phase 1 starts from the fixed seed and learns context from scratch.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import conv_gn_relu


class Backbone(nn.Module):
    def __init__(self, out_channels: int = 64) -> None:
        super().__init__()
        if out_channels < 8:
            raise ValueError("backbone channels must be at least 8")
        self.out_channels = out_channels
        self.net = nn.Sequential(
            conv_gn_relu(3, 32, stride=2),
            conv_gn_relu(32, out_channels, stride=2),
            conv_gn_relu(out_channels, out_channels, stride=2),
            conv_gn_relu(out_channels, out_channels, stride=1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"backbone expected (B, 3, H, W), got {tuple(images.shape)}")
        return self.net(images)
