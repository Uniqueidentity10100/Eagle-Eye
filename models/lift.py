"""Lift image features into a depth frustum.

A 1x1 convolution predicts a categorical depth distribution at each feature
pixel, and a second 1x1 predicts a context vector. The context is multiplied
by the depth probabilities, so every pixel becomes a ray of 3D features.

This is the Lift in Lift-Splat-Shoot: without a depth distribution the
splat would not know which BEV cell a pixel occupies. Phase 3 uses
d_bound 1-45 m step 1, so there are 44 bins with centers 1.5 .. 44.5 m.
Context width is 64. Input features are stride-8, Phase 3 shape
(B*N_cams, 64, 28, 60).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Lift(nn.Module):
    """Per-pixel depth distribution times context, producing a frustum of features.

    The outer product is the LSS design: a pixel does not pick one depth.
    Each bin receives the same context scaled by that bin's probability,
    and the later splat sums those weighted features into BEV cells.
    """

    def __init__(self, in_channels: int, context_channels: int, depth_bins: int) -> None:
        """Build the depth and context 1x1 heads.

        Args:
            in_channels (int): Backbone feature width. Phase 3: 64.
            context_channels (int): Width of the lifted context. Phase 3: 64.
            depth_bins (int): Number of categorical depth bins. Phase 3:
                44 for d_bound (1, 45, 1).

        Raises:
            ValueError: If depth_bins is less than 1.
        """
        super().__init__()
        if depth_bins < 1:
            raise ValueError("depth_bins must be positive")
        self.depth_bins = depth_bins
        # Logits over D bins at each stride-8 pixel. Softmax is in forward.
        self.depth_head = nn.Conv2d(in_channels, depth_bins, kernel_size=1)
        # Context is independent of depth; the product happens after softmax.
        self.context_head = nn.Conv2d(in_channels, context_channels, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Lift a feature map into a depth-weighted frustum.

        Args:
            features (torch.Tensor): Backbone features, shape (B, C, H, W).
                LSS packs cameras, so B is B_batch * N_cams. Phase 3:
                (B*6, 64, 28, 60).

        Returns:
            torch.Tensor: Frustum features of shape (B, context_channels,
            depth_bins, H, W). Phase 3: (B*6, 64, 44, 28, 60). Each
            spatial site is context * depth_prob along the bin axis.

        Raises:
            ValueError: If features is not rank 4.
        """
        if features.ndim != 4:
            raise ValueError(f"lift expected (B, C, H, W), got {tuple(features.shape)}")
        # Softmax over the bin axis so each pixel's depths sum to 1.
        depth_prob = F.softmax(self.depth_head(features), dim=1)
        context = self.context_head(features)
        # LSS: depth distribution times context.
        # context (B, C, H, W) -> (B, C, 1, H, W);
        # depth_prob (B, D, H, W) -> (B, 1, D, H, W);
        # product (B, C, D, H, W).
        return context.unsqueeze(2) * depth_prob.unsqueeze(1)
