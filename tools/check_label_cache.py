"""Exit 0 when the label manifest matches this config and the npz counts.

This reads the YAML config, manifest.json, and directory listings. It
does not import torch, nuScenes, or the dataset. The launcher runs it
on the login node to decide whether to skip the cache array.

Exit codes:
  0  manifest complete, specs match, npz counts match
  1  manifest disagrees with this config, or the config is unusable
  2  cache is incomplete (missing manifest, not marked complete, or
     npz count does not match the manifest)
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
    parser = argparse.ArgumentParser(description="Check the label-cache manifest")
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
