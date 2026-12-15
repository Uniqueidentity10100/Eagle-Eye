"""Front camera beside the BEV target, with the ego box and the ground frustum.

The picture has forward up and ego left on the left, matching the photo.
The wedge is the front camera's view of z = 0: the left and right image
borders, from the near ground hit out to the edge of the grid. The rectangle
at the origin is a schematic ego vehicle (4 m long, 1.8 m wide), not a
calibrated body mesh. If the wedge opens backward, or a vehicle on the left
of the photo sits on the right of the map, the extrinsic or the BEV axis is
wrong. The npz itself is not flipped; only this drawing is.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import NuScenesBEVDataset
from models.ipm import pixels_to_ground
from utils.bev_vis import bev_color, ego_xy_to_display
from utils.config import load_config


def _ground_border(
    u: float,
    height: int,
    intrinsic: torch.Tensor,
    extrinsic: torch.Tensor,
    x_bound,
    y_bound,
) -> np.ndarray:
    """Ground hits along one image column, from the bottom of the image toward the horizon.

    Sampling stops at the first ray that misses z = 0 or leaves the BEV square,
    so the polyline is the part of that image edge a person can see on the grid.
    """
    steps = 96
    rows = torch.linspace(float(height - 1), 0.0, steps)
    cols = torch.full((steps,), float(u))
    xy, valid = pixels_to_ground(torch.stack((cols, rows), dim=-1), intrinsic, extrinsic)
    points = xy.detach().cpu().numpy()
    ok = valid.detach().cpu().numpy()
    x_min, x_max, _dx = (float(value) for value in x_bound)
    y_min, y_max, _dy = (float(value) for value in y_bound)
    kept: list[np.ndarray] = []
    started = False
    for point, hit in zip(points, ok):
        inside = bool(hit) and x_min <= point[0] <= x_max and y_min <= point[1] <= y_max
        if inside:
            kept.append(point)
            started = True
        elif started:
            break
    if not kept:
        return np.zeros((0, 2), dtype=np.float64)
    return np.stack(kept, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check front-camera / BEV alignment on one keyframe")
    parser.add_argument("--config", default="configs/phase2_overfit.yaml")
    parser.add_argument("--root", default=None)
    parser.add_argument("--split", default="train", choices=("train", "val"))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.root:
        cfg["data"]["root"] = args.root
    labels = cfg.get("labels") or {}
    categories = labels.get("categories")
    dataset = NuScenesBEVDataset(
        root=cfg["data"]["root"],
        version=cfg["data"]["version"],
        split=args.split,
        cameras=cfg["data"]["cameras"],
        image_size=tuple(cfg["data"]["image_size"]),
        x_bound=tuple(cfg["bev"]["x_bound"]),
        y_bound=tuple(cfg["bev"]["y_bound"]),
        vehicle_categories=tuple(categories) if categories else None,
        min_visibility=labels.get("min_visibility"),
        cache_dir=labels.get("cache_dir"),
        max_samples=cfg["data"].get("max_samples"),
        augment=None,
    )
    if dataset.cameras != ("CAM_FRONT",):
        raise ValueError("visualize_alignment expects a CAM_FRONT config")
    sample = dataset[args.index]
    image = np.transpose(sample["images"][0].numpy(), (1, 2, 0))
    target = sample["target"].numpy()
    intrinsic = sample["intrinsics"][0].numpy()
    extrinsic = sample["extrinsics"][0].numpy()
    height, width = image.shape[:2]
    intrinsic_t = torch.from_numpy(intrinsic).float()
    extrinsic_t = torch.from_numpy(extrinsic).float()
    x_bound = tuple(cfg["bev"]["x_bound"])
    y_bound = tuple(cfg["bev"]["y_bound"])
    # u = 0 is image left, which is ego left once the extrinsic is right.
    left_edge = _ground_border(0.0, height, intrinsic_t, extrinsic_t, x_bound, y_bound)
    right_edge = _ground_border(float(width - 1), height, intrinsic_t, extrinsic_t, x_bound, y_bound)
    camera_xy = extrinsic[:2, 3]
    args.output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(np.clip(image, 0.0, 1.0))
    axes[0].set_title("CAM_FRONT")
    axes[0].axis("off")
    rgb = bev_color(target)
    axes[1].imshow(rgb, origin="upper")
    rows, cols = rgb.shape[:2]
    ego = np.array(
        [[2.0, 0.9], [2.0, -0.9], [-2.0, -0.9], [-2.0, 0.9], [2.0, 0.9]],
        dtype=np.float64,
    )
    ego_disp = ego_xy_to_display(ego, x_bound, y_bound)
    axes[1].plot(ego_disp[:, 0], ego_disp[:, 1], color="white", linewidth=1.5, label="ego")
    if len(left_edge) >= 2 and len(right_edge) >= 2:
        wedge = np.concatenate(
            [camera_xy.reshape(1, 2), left_edge, right_edge[::-1], camera_xy.reshape(1, 2)],
            axis=0,
        )
        wedge_disp = ego_xy_to_display(wedge, x_bound, y_bound)
        axes[1].plot(wedge_disp[:, 0], wedge_disp[:, 1], color="cyan", linewidth=1.5, label="frustum")
    else:
        axes[1].set_xlabel("frustum rays missed the ground plane")
    axes[1].set_xlim(-0.5, cols - 0.5)
    axes[1].set_ylim(rows - 0.5, -0.5)
    axes[1].set_title("GT BEV: forward is up, ego left is left\ncyan = front-camera ground wedge")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle(sample["sample_token"])
    fig.tight_layout()
    path = args.output / "alignment.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
