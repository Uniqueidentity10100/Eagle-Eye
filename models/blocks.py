"""Small convolutional blocks shared by the camera backbone and the BEV head.

Phase 1's tiny encoder and every later BEV decoder use GroupNorm rather
than BatchNorm. Overfit batches of size 2 made BatchNorm running
statistics noisy, and IPM eval IoU collapsed from 0.277 in train mode to
0.002 in eval. GroupNorm is independent of batch size, so a training
step and eval.py see the same decoder.
"""

from __future__ import annotations

import torch.nn as nn


def group_count(channels: int) -> int:
    """Largest GroupNorm group count in {8, 4, 2, 1} that divides channels.

    GroupNorm requires channels % groups == 0. Preferring 8 groups keeps
    the 64-channel Phase 3 tensors at 8 channels per group, matching the
    usual GroupNorm default, while still accepting the 32-channel first
    backbone stage and any smaller debug width.

    Args:
        channels (int): Feature width of the tensor being normalized.
            Must be at least 1 for a positive group count.

    Returns:
        int: Group count in {8, 4, 2, 1}. Falls back to 1 if channels is
        not divisible by 2, 4, or 8.
    """
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


def conv_gn_relu(in_channels: int, out_channels: int, stride: int = 1) -> nn.Sequential:
    """3x3 convolution, GroupNorm, and ReLU used by the tiny CNN and BEV head.

    Bias is omitted because GroupNorm already has a learned affine scale
    and bias. Padding 1 keeps spatial size when stride is 1. The Phase 1
    backbone uses stride 2 three times to reach the stride-8 feature map
    (224x480 -> 28x60). The BEV head uses stride 1 so the 200x200 grid
    is unchanged.

    Args:
        in_channels (int): Input feature width.
        out_channels (int): Output feature width. GroupNorm groups are
            chosen from this width.
        stride (int): Convolution stride. 1 keeps H and W; 2 halves them.

    Returns:
        nn.Sequential: Conv2d, GroupNorm, and inplace ReLU. Input
        (B, in_channels, H, W) becomes (B, out_channels, H/stride, W/stride).
    """
    return nn.Sequential(
        # bias=False: GroupNorm's affine already shifts each channel.
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(group_count(out_channels), out_channels),
        nn.ReLU(inplace=True),
    )
