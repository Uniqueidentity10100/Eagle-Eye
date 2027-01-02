"""Compare the compact-index loader with the NuScenes devkit path.

Uses one fixed sample index and a fixed RNG seed. Does not train.

  python tools/check_compact_index.py --config configs/phase4_lss.yaml --index 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.bev import RASTER_ROUND
from data.dataset import NuScenesBEVDataset
from utils.config import load_config
from utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check compact-index samples against the devkit path")
    parser.add_argument("--config", default="configs/phase4_lss.yaml")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", default=None, help="nuScenes dataroot. Overrides the config")
    parser.add_argument("--version", default=None, help="v1.0-mini or v1.0-trainval. Overrides the config")
    parser.add_argument("--cache-dir", default=None, help="Label cache. Overrides labels.cache_dir")
    return parser.parse_args()


def build_dataset(
    cfg: dict,
    split: str,
    root: str | None,
    cache_dir: str | None,
    version: str | None = None,
) -> NuScenesBEVDataset:
    labels = cfg.get("labels") or {}
    categories = labels.get("categories")
    data_cfg = cfg["data"]
    return NuScenesBEVDataset(
        root=root or data_cfg["root"],
        version=version or data_cfg["version"],
        split=split,
        cameras=data_cfg["cameras"],
        image_size=tuple(data_cfg["image_size"]),
        x_bound=tuple(cfg["bev"]["x_bound"]),
        y_bound=tuple(cfg["bev"]["y_bound"]),
        vehicle_categories=tuple(categories) if categories else None,
        min_visibility=labels.get("min_visibility"),
        cache_dir=(None if cache_dir == "" else cache_dir) if cache_dir is not None else labels.get("cache_dir"),
        max_samples=data_cfg.get("max_samples"),
        augment=cfg.get("augment") if split == "train" else None,
        raster=str(labels.get("raster") or RASTER_ROUND),
        require_cache=bool(labels.get("require_cache") or (cfg.get("eval") or {}).get("require_complete_cache")),
        jpeg_decode=str(data_cfg.get("jpeg_decode") or "full"),
    )


def assert_same(left: dict, right: dict) -> None:
    for key in ("images", "intrinsics", "extrinsics", "target"):
        torch.testing.assert_close(left[key], right[key], rtol=0.0, atol=0.0)
    if left["sample_token"] != right["sample_token"]:
        raise SystemExit(f"token mismatch: {left['sample_token']} vs {right['sample_token']}")
    if left["scene_description"] != right["scene_description"]:
        raise SystemExit("scene description mismatch")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    dataset = build_dataset(cfg, args.split, args.root, args.cache_dir, args.version)
    if args.index < 0 or args.index >= len(dataset):
        raise SystemExit(f"index {args.index} outside 0..{len(dataset) - 1}")
    set_seed(args.seed)
    reference = dataset.getitem_from_devkit(args.index)
    set_seed(args.seed)
    compact = dataset[args.index]
    assert_same(reference, compact)
    cache_path = dataset.sample_index.cache_paths[args.index]
    if cache_path and Path(cache_path).is_file():
        dataset.release_devkit()
        if dataset.nusc is not None:
            raise SystemExit("release_devkit left the NuScenes object in place")
        set_seed(args.seed)
        worker = dataset[args.index]
        assert_same(reference, worker)
        worker_note = "worker path without NuScenes also matched"
    else:
        worker_note = "worker path skipped: no label-cache file for this sample"
    print(
        f"compact index matches the devkit path for {args.split} index {args.index} "
        f"token {reference['sample_token']} seed {args.seed}"
    )
    print(worker_note)
    print(f"samples {len(dataset)} cameras {len(dataset.cameras)} cache {dataset.cache_dir}")


if __name__ == "__main__":
    main()
