"""Small convolutional blocks shared by the camera backbone and the BEV head."""

from __future__ import annotations

import torch.nn as nn


def group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


def conv_gn_relu(in_channels: int, out_channels: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(group_count(out_channels), out_channels),
        nn.ReLU(inplace=True),
    )
