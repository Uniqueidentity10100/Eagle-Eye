"""Write cached BEV targets for one split.

The npz files land under labels.cache_dir/{version}/{split}/ on scratch.
Training then loads them instead of walking the map expansion every step.
Run train and val before the matching training job. Mini and trainval do
not share a directory, because the version is part of the path.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import NuScenesBEVDataset
from utils.config import load_config

log = logging.getLogger("precompute")


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute vehicle and drivable BEV labels")
    parser.add_argument("--config", default="configs/phase2_front.yaml")
    parser.add_argument("--split", required=True, choices=("train", "val"))
    parser.add_argument("--root", default=None, help="Overrides data.root and NUSCENES_ROOT")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.root:
        cfg["data"]["root"] = args.root
    labels = cfg.get("labels") or {}
    if not labels.get("cache_dir"):
        raise ValueError(f"{args.config} has no labels.cache_dir")
    if not labels.get("categories") or labels.get("min_visibility") is None:
        raise ValueError("labels.categories and labels.min_visibility are required to precompute")
    dataset = NuScenesBEVDataset(
        root=cfg["data"]["root"],
        version=cfg["data"]["version"],
        split=args.split,
        cameras=cfg["data"]["cameras"],
        image_size=tuple(cfg["data"]["image_size"]),
        x_bound=tuple(cfg["bev"]["x_bound"]),
        y_bound=tuple(cfg["bev"]["y_bound"]),
        vehicle_categories=tuple(labels["categories"]),
        min_visibility=int(labels["min_visibility"]),
        cache_dir=labels["cache_dir"],
        augment=None,
    )
    written = dataset.write_cache()
    log.info("cached %d %s samples for %s", written, args.split, cfg["data"]["version"])


if __name__ == "__main__":
    main()
