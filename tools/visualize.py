"""Write a 6-camera contact sheet and the BEV target for one keyframe.

Images are the resized training tensors, not the raw 1600x900 frames. The BEV
PNG is flipped so ego forward is up and ego left is image left. Red is
vehicle, green is drivable, yellow is both. The stored target is not flipped:
row still increases with ego forward and column with ego left.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Write PNGs on a compute node with no display.
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import NuScenesBEVDataset
from utils.bev_vis import bev_color
from utils.config import load_config


def main() -> None:
    """Save cameras.png and bev_target.png for one dataset index.

    The contact sheet is the resized CHW tensors in camera order. bev_color
    applies the display flip so the PNG matches the camera photo. Requires
    nuScenes metadata and map expansion under the chosen root.
    """
    parser = argparse.ArgumentParser(description="Save a camera contact sheet and a BEV target PNG")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--root", default=None, help="nuScenes dataroot. Overrides the config and NUSCENES_ROOT")
    parser.add_argument("--version", default=None)
    parser.add_argument("--split", default="train", choices=("train", "val"))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True, help="Directory for cameras.png and bev_target.png")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.root:
        cfg["data"]["root"] = args.root
    if args.version:
        cfg["data"]["version"] = args.version
    dataset = NuScenesBEVDataset(
        root=cfg["data"]["root"],
        version=cfg["data"]["version"],
        split=args.split,
        cameras=cfg["data"]["cameras"],
        image_size=tuple(cfg["data"]["image_size"]),
        x_bound=tuple(cfg["bev"]["x_bound"]),
        y_bound=tuple(cfg["bev"]["y_bound"]),
    )
    sample = dataset[args.index]
    images = sample["images"].numpy()
    target = sample["target"].numpy()
    cameras = list(cfg["data"]["cameras"])
    args.output.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, image, name in zip(axes.ravel(), images, cameras):
        axis.imshow(np.transpose(image, (1, 2, 0)))
        axis.set_title(name)
        axis.axis("off")
    fig.suptitle(f"{sample['sample_token']} resized inputs")
    fig.tight_layout()
    cameras_path = args.output / "cameras.png"
    fig.savefig(cameras_path, dpi=120)
    plt.close(fig)

    rgb = bev_color(target)
    fig, axis = plt.subplots(figsize=(6, 6))
    axis.imshow(rgb, origin="upper")
    axis.set_title("BEV target: forward is up, ego left is image left\nred vehicle, green drivable")
    axis.set_xlabel("ego +y is left")
    axis.set_ylabel("ego +x is up")
    fig.tight_layout()
    bev_path = args.output / "bev_target.png"
    fig.savefig(bev_path, dpi=120)
    plt.close(fig)
    print(f"wrote {cameras_path}")
    print(f"wrote {bev_path}")


if __name__ == "__main__":
    main()
