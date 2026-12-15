"""Binary IoU for the vehicle and drivable channels."""

from __future__ import annotations

import torch


def binary_counts(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersection and union per class, summed over the batch and the grid."""
    if logits.shape != target.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and target {tuple(target.shape)} differ")
    prediction = torch.sigmoid(logits.detach().float()) >= threshold
    ground_truth = target.detach().float() >= 0.5
    intersection = (prediction & ground_truth).flatten(2).sum(dim=(0, 2)).to(torch.float64)
    union = (prediction | ground_truth).flatten(2).sum(dim=(0, 2)).to(torch.float64)
    return intersection, union


def iou_from_counts(intersection: torch.Tensor, union: torch.Tensor) -> torch.Tensor:
    """IoU per class. A class with an empty union (no positives and no predictions) is 1."""
    scores = torch.ones_like(union)
    present = union > 0
    scores[present] = intersection[present] / union[present]
    return scores


def format_iou(classes: list[str], scores: torch.Tensor) -> str:
    return "\n".join(f"{name}_iou {float(value):.6f}" for name, value in zip(classes, scores))
