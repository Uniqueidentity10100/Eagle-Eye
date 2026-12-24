"""Shared camera encoder for Lift-Splat-Shoot.

Each surround image is reduced by three stride-2 convolutions (8x) into a
feature map. The same weights run on every camera. Nothing here is
pretrained: Phase 1 starts from the fixed seed and learns context from
scratch. Phase 3 configs replace this tiny CNN with the frozen ImageNet
Encoder in models.encoder; this module remains the GroupNorm fallback
when model.backbone is omitted.

Phase 3 images are 224x480, so the stride-8 map is 28x60. Default
out_channels is 64. Normalization is GroupNorm, not BatchNorm: overfit
batches of size 2 made BatchNorm stats noisy and IPM eval IoU fell from
0.277 to 0.002. Camera pixels arrive in [0, 1]; this backbone does not
apply ImageNet mean and std.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import conv_gn_relu


class Backbone(nn.Module):
    """Stride-8 GroupNorm CNN that encodes one camera image at a time.

    Used by Phase 1 Lift-Splat-Shoot and by Encoder when name is tiny.
    The same weights are applied independently to every surround camera
    after the caller flattens (B, N_cams, 3, H, W) to (B*N_cams, 3, H, W).
    """

    def __init__(self, out_channels: int = 64) -> None:
        """Build the four-block stride-8 encoder.

        Args:
            out_channels (int): Width of the feature map. Default 64,
                matching Phase 3 channels. Must be at least 8 so
                GroupNorm can use several groups.

        Raises:
            ValueError: If out_channels is less than 8.
        """
        super().__init__()
        if out_channels < 8:
            raise ValueError("backbone channels must be at least 8")
        self.out_channels = out_channels
        self.net = nn.Sequential(
            # 3 -> 32, stride 2: (B, 3, H, W) -> (B, 32, H/2, W/2).
            conv_gn_relu(3, 32, stride=2),
            # 32 -> C, stride 2: (B, 32, H/2, W/2) -> (B, C, H/4, W/4).
            conv_gn_relu(32, out_channels, stride=2),
            # Third stride-2 conv reaches the stride-8 map used by lift
            # and IPM. Phase 3: (B, C, 56, 120) -> (B, C, 28, 60).
            conv_gn_relu(out_channels, out_channels, stride=2),
            # Stride-1 mix so the 28x60 map has a slightly larger
            # receptive field without changing the splat pixel grid.
            conv_gn_relu(out_channels, out_channels, stride=1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode a batch of RGB images into stride-8 features.

        Args:
            images (torch.Tensor): Camera pixels, shape (B, 3, H, W),
                float in [0, 1] before any ImageNet norm. H and W should
                be divisible by 8. Phase 3 uses H=224, W=480. When LSS
                packs six cameras, B here is B_batch * N_cams.

        Returns:
            torch.Tensor: Features of shape (B, out_channels, H/8, W/8).
            Phase 3 with C=64: (B, 64, 28, 60).

        Raises:
            ValueError: If images is not (B, 3, H, W).
        """
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"backbone expected (B, 3, H, W), got {tuple(images.shape)}")
        return self.net(images)
