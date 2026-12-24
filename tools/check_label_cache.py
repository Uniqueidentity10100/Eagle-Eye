"""Exit 0 when the Phase 2 label manifest matches this config.

This reads one JSON file. It does not open nuScenes, rasterize maps, or
train. The launcher runs it on the login node to decide whether to skip
the cache array. A passing check means every trainval sample hits the
cache; a complete mini cache does not satisfy a trainval config because
the version is part of the path.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.cache import label_spec, manifest_status
from utils.config import load_config


def main() -> None:
    """Compare the on-disk label manifest with this config's train and val specs.

    Builds the same label_spec the cache writer stored: version, split, BEV
    bounds, vehicle categories, and min_visibility. Exit 0 means the manifest
    is complete and both specs match. Exit 2 means the cache is not finalized.
    Exit 1 means the manifest disagrees with the config.

    Raises:
        SystemExit: With the manifest_status code, or 1 if the config lacks
            labels.cache_dir, labels.categories, or labels.min_visibility.
    """
    parser = argparse.ArgumentParser(description="Check the Phase 2 label-cache manifest")
    parser.add_argument("--config", default="configs/phase2_front.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    labels = cfg.get("labels") or {}
    cache_dir = labels.get("cache_dir")
    if not cache_dir:
        print(f"{args.config} has no labels.cache_dir", file=sys.stderr)
        raise SystemExit(1)
    categories = tuple(labels.get("categories") or ())
    if not categories or labels.get("min_visibility") is None:
        print(f"{args.config} needs labels.categories and labels.min_visibility", file=sys.stderr)
        raise SystemExit(1)
    specs = {
        split: label_spec(
            cfg["data"]["version"],
            split,
            cfg["bev"]["x_bound"],
            cfg["bev"]["y_bound"],
            categories,
            int(labels["min_visibility"]),
        )
        for split in ("train", "val")
    }
    code, message = manifest_status(cache_dir, cfg["data"]["version"], specs)
    print(message)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
