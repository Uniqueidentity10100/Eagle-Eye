"""Exit 0 when the Phase 2 label manifest matches this config.

This reads one JSON file. It does not open nuScenes, rasterize maps, or
train. The launcher runs it on the login node to decide whether to skip
the cache array.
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
            raster=None if not labels.get("raster") or labels.get("raster") == "round" else str(labels["raster"]),
        )
        for split in ("train", "val")
    }
    code, message = manifest_status(cache_dir, cfg["data"]["version"], specs)
    print(message)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
