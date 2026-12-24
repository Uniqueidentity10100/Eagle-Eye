"""BEV segmentation head.

A small fully convolutional stack reads the BEV tensor and emits per-cell
logits. Normalization is GroupNorm, not BatchNorm, so a training step and
eval see the same head. Channel 0 is vehicle and channel 1 is drivable
area. The spatial size is the BEV grid, 200 by 200 in the default config.

GroupNorm is required here because overfit batches of size 2 made
BatchNorm stats noisy: IPM eval IoU fell from 0.277 in train mode to
0.002 in eval. Stored BEV layout is row increasing with ego forward
(+x) and column increasing with ego left (+y). Viewers flip that layout
for display; this head does not.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import conv_gn_relu


class BEVHead(nn.Module):
    """Fully convolutional decoder from BEV features to vehicle/drivable logits.

    Shared by Lift-Splat-Shoot, backward IPM, forward IPM, and the view
    transformer so every phase is scored on the same 200x200 grid. Two
    3x3 GroupNorm layers give a 5x5 receptive field, enough to fill
    neighboring cells around a sparse splat hit without changing the
    stored BEV indexing.
    """

    def __init__(self, in_channels: int, num_classes: int = 2) -> None:
        """Build the two-class BEV decoder.

        Args:
            in_channels (int): BEV feature width. Phase 3 uses 64, matching
                context_channels after the splat.
            num_classes (int): Must be 2. Channel 0 is vehicle, channel 1
                is drivable area.

        Raises:
            ValueError: If num_classes is not 2.
        """
        super().__init__()
        if num_classes != 2:
            raise ValueError("Phase 1 head emits exactly 2 classes: vehicle and drivable")
        self.net = nn.Sequential(
            # Stride-1 3x3: (B, C, 200, 200) -> (B, C, 200, 200).
            conv_gn_relu(in_channels, in_channels, stride=1),
            # Second 3x3 grows the receptive field to 5x5 on the BEV grid.
            conv_gn_relu(in_channels, in_channels, stride=1),
            # 1x1 projection to raw logits. No sigmoid: BCEWithLogitsLoss
            # is applied outside this module.
            nn.Conv2d(in_channels, num_classes, kernel_size=1),
        )

    def forward(self, bev: torch.Tensor) -> torch.Tensor:
        """Decode BEV features into per-cell class logits.

        Args:
            bev (torch.Tensor): BEV features, shape (B, C, H, W). Default
                grid is (B, 64, 200, 200). Row increases with ego forward
                (+x), column increases with ego left (+y). Cells that
                no camera wrote are zero before this head.

        Returns:
            torch.Tensor: Logits of shape (B, 2, H, W), same spatial
            layout as bev. Channel 0 is vehicle, channel 1 is drivable.

        Raises:
            ValueError: If bev is not rank 4.
        """
        if bev.ndim != 4:
            raise ValueError(f"BEV head expected (B, C, H, W), got {tuple(bev.shape)}")
        return self.net(bev)
