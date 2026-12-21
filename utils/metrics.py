"""Binary IoU for the vehicle and drivable channels."""

from __future__ import annotations

import torch


def binary_counts(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersection and union per class.

    mask is (H, W) or (B, H, W). A (B, H, W) mask is applied per sample and
    broadcasts over classes. Cells outside the mask are ignored.
    """
    if logits.shape != target.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and target {tuple(target.shape)} differ")
    prediction = torch.sigmoid(logits.detach().float()) >= threshold
    ground_truth = target.detach().float() >= 0.5
    if mask is not None:
        spatial = mask.to(device=prediction.device, dtype=torch.bool)
        grid = prediction.shape[-2:]
        if spatial.shape == grid:
            spatial = spatial.view(1, 1, *grid)
        elif spatial.shape == (prediction.shape[0], *grid):
            spatial = spatial.unsqueeze(1)
        else:
            raise ValueError(
                f"mask {tuple(spatial.shape)} does not match grid {grid} or batch {prediction.shape[0]}"
            )
        prediction = prediction & spatial
        ground_truth = ground_truth & spatial
    # MPS has no float64. Count on the device, then keep the totals on CPU.
    intersection = (prediction & ground_truth).flatten(2).sum(dim=(0, 2)).cpu().to(torch.float64)
    union = (prediction | ground_truth).flatten(2).sum(dim=(0, 2)).cpu().to(torch.float64)
    return intersection, union


def distance_masks(x_bound, y_bound, device=None) -> dict[str, torch.Tensor]:
    """Radial ego-distance bands. Corners past 50 m are in none of the bands."""
    x_min, x_max, dx = (float(value) for value in x_bound)
    y_min, y_max, dy = (float(value) for value in y_bound)
    rows = int(round((x_max - x_min) / dx))
    cols = int(round((y_max - y_min) / dy))
    x = x_min + (torch.arange(rows, device=device) + 0.5) * dx
    y = y_min + (torch.arange(cols, device=device) + 0.5) * dy
    # Row is ego x, column is ego y.
    xx = x.view(rows, 1).expand(rows, cols)
    yy = y.view(1, cols).expand(rows, cols)
    radius = torch.hypot(xx, yy)
    return {
        "0-20": radius < 20.0,
        "20-35": (radius >= 20.0) & (radius < 35.0),
        "35-50": (radius >= 35.0) & (radius <= 50.0),
    }


def iou_from_counts(intersection: torch.Tensor, union: torch.Tensor) -> torch.Tensor:
    """IoU per class. A class with an empty union (no positives and no predictions) is 1."""
    scores = torch.ones_like(union)
    present = union > 0
    scores[present] = intersection[present] / union[present]
    return scores


def format_iou(classes: list[str], scores: torch.Tensor) -> str:
    return "\n".join(f"{name}_iou {float(value):.6f}" for name, value in zip(classes, scores))
