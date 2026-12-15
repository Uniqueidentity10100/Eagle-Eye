"""Vehicle and drivable losses for the BEV baselines.

pos_weight is applied only on the vehicle channel, because empty cells
dominate that map. The two class means are then scaled by configurable
weights. Focal loss, when enabled, multiplies the same per-cell BCE by
(1 - p_t)^gamma. pos_weight is shaped (1, 2, 1, 1): a vector of length 2
would line up with the width dimension, not the class dimension.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BEVLoss(nn.Module):
    def __init__(
        self,
        pos_weight_vehicle: float = 5.0,
        vehicle_weight: float = 1.0,
        drivable_weight: float = 1.0,
        focal: bool = False,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        if pos_weight_vehicle <= 0 or vehicle_weight < 0 or drivable_weight < 0:
            raise ValueError("loss weights must be non-negative, and vehicle pos_weight must be positive")
        if focal_gamma < 0:
            raise ValueError("focal_gamma must be non-negative")
        self.pos_weight_vehicle = float(pos_weight_vehicle)
        self.vehicle_weight = float(vehicle_weight)
        self.drivable_weight = float(drivable_weight)
        self.focal = bool(focal)
        self.focal_gamma = float(focal_gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.shape != target.shape or logits.shape[1] != 2:
            raise ValueError(f"expected matching (B, 2, H, W) tensors, got {tuple(logits.shape)} and {tuple(target.shape)}")
        pos_weight = logits.new_tensor([self.pos_weight_vehicle, 1.0]).view(1, 2, 1, 1)
        per_cell = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight, reduction="none")
        if self.focal:
            probability = torch.sigmoid(logits)
            p_t = torch.where(target >= 0.5, probability, 1.0 - probability)
            per_cell = per_cell * (1.0 - p_t).pow(self.focal_gamma)
        per_class = per_cell.mean(dim=(0, 2, 3))
        weights = logits.new_tensor([self.vehicle_weight, self.drivable_weight])
        return (per_class * weights).sum()
