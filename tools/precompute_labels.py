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

from data.dataset import dataset_from_config
from utils.config import load_config

log = logging.getLogger("precompute")


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute vehicle and drivable BEV labels")
    parser.add_argument("--config", default="configs/phase2_front.yaml")
    parser.add_argument("--split", required=True, choices=("train", "val"))
    parser.add_argument("--root", default=None, help="Overrides data.root and NUSCENES_ROOT")
    parser.add_argument("--shard-index", type=int, default=0, help="This array task's shard")
    parser.add_argument("--num-shards", type=int, default=1, help="How many array tasks share the split")
    args = parser.parse_args()
    if args.num_shards < 1 or args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(
            f"shard-index {args.shard_index} is outside 0..{args.num_shards - 1}"
        )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.root:
        cfg["data"]["root"] = args.root
    labels = cfg.get("labels") or {}
    if not labels.get("cache_dir"):
        raise ValueError(f"{args.config} has no labels.cache_dir")
    if not labels.get("categories") or labels.get("min_visibility") is None:
        raise ValueError("labels.categories and labels.min_visibility are required to precompute")
    dataset = dataset_from_config(cfg, args.split, for_cache=True)
    written = dataset.write_cache(shard_index=args.shard_index, num_shards=args.num_shards)
    log.info(
        "cached %d new %s samples for %s (shard %d/%d)",
        written,
        args.split,
        cfg["data"]["version"],
        args.shard_index,
        args.num_shards,
    )


if __name__ == "__main__":
    main()
