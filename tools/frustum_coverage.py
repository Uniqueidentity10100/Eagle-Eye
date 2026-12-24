"""Fraction of ground-truth BEV cells that receive at least one frustum point.

Lift-Splat-Shoot places a feature at every camera pixel and depth bin, then
keeps the points whose ego x/y fall inside the grid. A ground-truth vehicle or
drivable cell with no such point cannot be written by the splat, even if the
network is perfect. Coverage is that fraction of labeled cells that receive
at least one splat point. Depth bins run from d_bound, here 1 m to 45 m, while
the grid extends to ±50 m, so cells beyond 45 m are covered less often.
Stored BEV uses row for ego forward and column for ego left; this tool does
not flip the grid.

    python tools/frustum_coverage.py --config configs/phase3_overfit.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import NuScenesBEVDataset
from data.geometry import grid_size
from models.lss import depth_bin_centers
from models.splat import frustum_points
from utils.config import load_config


def occupancy_mask(
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    depth_bins: torch.Tensor,
    image_hw: tuple[int, int],
    stride: int,
    x_bound,
    y_bound,
) -> np.ndarray:
    """Boolean (rows, cols) of cells hit by at least one frustum point.

    Unprojects every stride-aligned feature pixel at every depth bin, then
    bins ego x/y the same way the splat does: row grows with ego forward,
    column with ego left. Points outside the grid are dropped.

    Args:
        intrinsics: Camera matrices, shape (N, 3, 3).
        extrinsics: ego_from_camera, shape (N, 4, 4).
        depth_bins: Depth-bin centers in meters, shape (D,).
        image_hw: Resized image (H, W). Must be divisible by stride.
        stride: Backbone stride. Feature size is (H/stride, W/stride).
        x_bound: Ego-x (min, max, cell_size) in meters.
        y_bound: Ego-y (min, max, cell_size) in meters.

    Returns:
        Boolean array of shape (rows, cols). True where any frustum point landed.

    Raises:
        ValueError: If image_hw is not divisible by stride.
    """
    image_h, image_w = image_hw
    if image_h % stride or image_w % stride:
        raise ValueError(f"image {image_hw} is not divisible by stride {stride}")
    feat_hw = (image_h // stride, image_w // stride)
    points = frustum_points(
        intrinsics.unsqueeze(0),
        extrinsics.unsqueeze(0),
        depth_bins,
        feat_hw,
        image_hw,
    )[0]
    rows, cols = grid_size(x_bound, y_bound)
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    row = torch.floor((points[..., 0] - x_min) / dx).long()
    col = torch.floor((points[..., 1] - y_min) / dy).long()
    valid = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    hit = np.zeros((rows, cols), dtype=bool)
    hit[row[valid].cpu().numpy(), col[valid].cpu().numpy()] = True
    return hit


def coverage_fraction(target: np.ndarray, hit: np.ndarray) -> float | None:
    """Fraction of positive label cells that also received a frustum point.

    Args:
        target: One BEV channel, shape (rows, cols). Values above 0.5 count
            as labeled.
        hit: Boolean occupancy from occupancy_mask, same shape.

    Returns:
        Hit labeled cells divided by labeled cells, or None when the channel
        has no positive cells.
    """
    positive = target > 0.5
    count = int(positive.sum())
    if count == 0:
        return None
    return float((positive & hit).sum() / count)


def main() -> None:
    """Print per-sample and mean frustum coverage for one dataset split.

    Loads each sample's intrinsics, extrinsics, and stored BEV target. Depth
    bins come from the config d_bound (typically 1–45 m) while the grid is
    ±50 m. Means skip samples whose class has no labeled cells.

    Returns:
        None. Prints one line per sample and two mean lines.
    """
    parser = argparse.ArgumentParser(description="Measure frustum coverage of BEV labels")
    parser.add_argument("--config", default="configs/phase3_overfit.yaml")
    parser.add_argument("--split", default="train")
    parser.add_argument("--stride", type=int, default=8)
    args = parser.parse_args()
    cfg = load_config(args.config)
    labels = cfg.get("labels") or {}
    dataset = NuScenesBEVDataset(
        root=cfg["data"]["root"],
        version=cfg["data"]["version"],
        split=args.split,
        cameras=cfg["data"]["cameras"],
        image_size=tuple(cfg["data"]["image_size"]),
        x_bound=tuple(cfg["bev"]["x_bound"]),
        y_bound=tuple(cfg["bev"]["y_bound"]),
        vehicle_categories=tuple(labels["categories"]) if labels.get("categories") else None,
        min_visibility=labels.get("min_visibility"),
        cache_dir=labels.get("cache_dir"),
        max_samples=cfg["data"].get("max_samples"),
    )
    depth_bins = depth_bin_centers(cfg["bev"]["d_bound"])
    image_hw = (int(cfg["data"]["image_size"][0]), int(cfg["data"]["image_size"][1]))
    print(
        f"samples {len(dataset)} image {image_hw} stride {args.stride} "
        f"d_bound {tuple(cfg['bev']['d_bound'])} grid ±50 m"
    )
    vehicle_hits = []
    drivable_hits = []
    for index in range(len(dataset)):
        sample = dataset[index]
        hit = occupancy_mask(
            sample["intrinsics"],
            sample["extrinsics"],
            depth_bins,
            image_hw,
            args.stride,
            cfg["bev"]["x_bound"],
            cfg["bev"]["y_bound"],
        )
        target = sample["target"].numpy()
        vehicle = coverage_fraction(target[0], hit)
        drivable = coverage_fraction(target[1], hit)
        vehicle_hits.append(vehicle)
        drivable_hits.append(drivable)
        print(
            f"{sample['sample_token']} "
            f"vehicle {vehicle if vehicle is not None else 'n/a'} "
            f"drivable {drivable if drivable is not None else 'n/a'} "
            f"cells_hit {int(hit.sum())}"
        )

    def mean(values: list[float | None]) -> str:
        """Mean of the defined coverage values, formatted to four decimals.

        Args:
            values: Per-sample fractions. None entries are samples with no
                labeled cells in that class.

        Returns:
            Formatted mean, or ``n/a`` when every sample was None.
        """
        kept = [value for value in values if value is not None]
        if not kept:
            return "n/a"
        return f"{sum(kept) / len(kept):.4f}"

    print(f"mean vehicle coverage {mean(vehicle_hits)}")
    print(f"mean drivable coverage {mean(drivable_hits)}")


if __name__ == "__main__":
    main()
