"""Fraction of ground-truth BEV cells that receive at least one frustum point.

Lift-Splat-Shoot places a feature at every camera pixel and depth bin, then
keeps the points whose ego x/y fall inside the grid. A ground-truth vehicle or
drivable cell with no such point cannot be written by the splat, even if the
network is perfect. Depth bins run from d_bound, here 1 m to 45 m, while the
grid extends to ±50 m.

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
    """Boolean (rows, cols) of cells hit by at least one frustum point."""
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
    positive = target > 0.5
    count = int(positive.sum())
    if count == 0:
        return None
    return float((positive & hit).sum() / count)


def main() -> None:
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
        raster=str(labels.get("raster") or "round"),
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
        kept = [value for value in values if value is not None]
        if not kept:
            return "n/a"
        return f"{sum(kept) / len(kept):.4f}"

    print(f"mean vehicle coverage {mean(vehicle_hits)}")
    print(f"mean drivable coverage {mean(drivable_hits)}")


if __name__ == "__main__":
    main()
