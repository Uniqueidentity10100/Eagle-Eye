"""BEV segmentation head.

A small fully convolutional stack reads the BEV tensor and emits per-cell
logits. Normalization is GroupNorm, not BatchNorm, so a training step and
eval see the same head. Channel 0 is vehicle and channel 1 is drivable area.
The spatial size is the BEV grid, 200 by 200 in the default config.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import conv_gn_relu


class BEVHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int = 2) -> None:
        super().__init__()
        if num_classes != 2:
            raise ValueError("Phase 1 head emits exactly 2 classes: vehicle and drivable")
        self.net = nn.Sequential(
            conv_gn_relu(in_channels, in_channels, stride=1),
            conv_gn_relu(in_channels, in_channels, stride=1),
            nn.Conv2d(in_channels, num_classes, kernel_size=1),
        )

    def forward(self, bev: torch.Tensor) -> torch.Tensor:
        if bev.ndim != 4:
            raise ValueError(f"BEV head expected (B, C, H, W), got {tuple(bev.shape)}")
        return self.net(bev)
