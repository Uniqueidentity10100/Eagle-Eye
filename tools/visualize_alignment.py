"""Front camera beside the BEV target, with the ego box and the ground frustum.

Forward is up. The wedge is the front camera's view of z = 0: the left and
right edges of the image, from the camera mount out to where those rays meet
the ground. The rectangle at the origin is a schematic ego vehicle
(4 m long, 1.8 m wide), not a calibrated body mesh. If the wedge opens
backward, or the road in the photo sits outside it, the extrinsic or the
BEV axis is wrong.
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
from data.geometry import grid_size
from models.ipm import pixels_to_ground
from utils.bev_vis import bev_color
from utils.config import load_config


def _display_xy(points_xy: np.ndarray, x_bound, y_bound) -> np.ndarray:
    """Ego xy → imshow x,y after the forward-up flip. x is column, y is row."""
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    rows, _cols = grid_size(x_bound, y_bound)
    col = (points_xy[:, 1] - y_min) / dy
    row = (points_xy[:, 0] - x_min) / dx
    display_row = (rows - 1) - row
    return np.stack([col, display_row], axis=1)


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
    # Bottom corners of the image look down at the ground. u is column, v is row.
    pixels = torch.tensor([[0.0, height - 1.0], [width - 1.0, height - 1.0]], dtype=torch.float32)
    xy, valid = pixels_to_ground(
        pixels,
        torch.from_numpy(intrinsic).float(),
        torch.from_numpy(extrinsic).float(),
    )
    camera_xy = extrinsic[:2, 3]
    args.output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(np.clip(image, 0.0, 1.0))
    axes[0].set_title("CAM_FRONT")
    axes[0].axis("off")
    rgb = bev_color(target)
    axes[1].imshow(rgb, origin="upper")
    x_bound = tuple(cfg["bev"]["x_bound"])
    y_bound = tuple(cfg["bev"]["y_bound"])
    ego = np.array(
        [[2.0, 0.9], [2.0, -0.9], [-2.0, -0.9], [-2.0, 0.9], [2.0, 0.9]],
        dtype=np.float64,
    )
    ego_disp = _display_xy(ego, x_bound, y_bound)
    axes[1].plot(ego_disp[:, 0], ego_disp[:, 1], color="white", linewidth=1.5, label="ego")
    if bool(valid.all()):
        wedge = np.stack([camera_xy, xy[0].numpy(), xy[1].numpy(), camera_xy], axis=0)
        wedge_disp = _display_xy(wedge, x_bound, y_bound)
        axes[1].plot(wedge_disp[:, 0], wedge_disp[:, 1], color="cyan", linewidth=1.5, label="frustum")
    else:
        axes[1].set_xlabel("frustum rays missed the ground plane")
    axes[1].set_title("GT BEV: forward is up\ncyan = front-camera ground wedge")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle(sample["sample_token"])
    fig.tight_layout()
    path = args.output / "alignment.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
