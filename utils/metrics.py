"""Binary IoU for the vehicle and drivable channels.

Headline scores threshold sigmoid probabilities at 0.5 and count the full
BEV grid. A visible-region mask, when supplied, is a companion metric.
Distance bands split the same full grid by ego radius. An empty union
(no positives and no predictions) scores IoU 1 so a vacant slice does
not look like a miss.
"""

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

    The default threshold 0.5 is the headline cutoff. Counts sum over the
    batch and the spatial grid, so a later IoU is a dataset-level ratio
    rather than a mean of per-sample IoUs.

    Args:
        logits (torch.Tensor): Raw scores of shape ``(B, 2, H, W)``.
        target (torch.Tensor): Labels of shape ``(B, 2, H, W)``.
        threshold (float): Probability cutoff after sigmoid. Default 0.5.
        mask (torch.Tensor | None): Optional visible or slice mask of shape
            ``(rows, cols)`` or ``(B, rows, cols)``. ``None`` scores the
            full grid.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Intersection and union, each of
        shape ``(2,)`` and dtype float64, vehicle then drivable.
    """
    if logits.shape != target.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and target {tuple(target.shape)} differ")
    # Detach so a training-step IoU cannot leak into the backward graph.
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
    intersection = (prediction & ground_truth).flatten(2).sum(dim=(0, 2)).to(torch.float64)
    union = (prediction | ground_truth).flatten(2).sum(dim=(0, 2)).to(torch.float64)
    return intersection, union


def distance_masks(x_bound, y_bound, device=None) -> dict[str, torch.Tensor]:
    """Radial ego-distance bands. Corners past 50 m are in none of the bands.

    Bands are 0-20 m, 20-35 m, and 35-50 m from the ego origin, measured at
    cell centers. The square grid extends past 50 m at the corners; those
    cells stay out of every band so a far-corner miss is not mixed into
    the 35-50 m score.

    Args:
        x_bound: ``[min, max, step]`` along ego forward, in meters.
        y_bound: ``[min, max, step]`` along ego left, in meters.
        device: Optional torch device for the returned masks.

    Returns:
        dict[str, torch.Tensor]: Boolean masks keyed ``0-20``, ``20-35``,
        and ``35-50``, each of shape ``(rows, cols)``.
    """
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
    """IoU per class. A class with an empty union (no positives and no predictions) is 1.

    Empty-union IoU is defined as 1 so a slice with no vehicles and no
    vehicle predictions is treated as a perfect match rather than 0/0.

    Args:
        intersection (torch.Tensor): Per-class intersection counts, shape ``(2,)``.
        union (torch.Tensor): Per-class union counts, shape ``(2,)``.

    Returns:
        torch.Tensor: Per-class IoU of shape ``(2,)``, same dtype as ``union``.
    """
    scores = torch.ones_like(union)
    present = union > 0
    scores[present] = intersection[present] / union[present]
    return scores


def format_iou(classes: list[str], scores: torch.Tensor) -> str:
    """Format per-class IoU as the two Phase 1 print lines.

    Dummy eval and the val printer both use this so the headline numbers
    stay in one parseable layout.

    Args:
        classes (list[str]): Channel names, vehicle then drivable.
        scores (torch.Tensor): Per-class IoU of shape ``(2,)``.

    Returns:
        str: Two lines, ``vehicle_iou ...`` and ``drivable_iou ...``.
    """
    return "\n".join(f"{name}_iou {float(value):.6f}" for name, value in zip(classes, scores))
