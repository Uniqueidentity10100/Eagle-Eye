"""Write the label-cache manifest after every shard has finished.

Run this on a compute node. It lists tokens and checks that each npz
exists. It does not rasterize. The manifest is written only when both
splits are complete and the meta.json spec matches the config. Mini and
trainval caches live under different version directories, so a complete
mini cache cannot finalize a trainval run.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.cache import label_spec, read_meta, sample_path, write_manifest
from data.dataset import NuScenesBEVDataset
from utils.config import load_config

log = logging.getLogger("finalize-cache")


def main() -> None:
    """Verify train and val caches, then write a complete manifest.

    For each split the meta.json spec must equal the config's label_spec.
    Every dataset token must have an npz. The dataset is built so the token
    list matches training, including the versioned cache path.

    Raises:
        SystemExit: If meta.json disagrees with the config, or any npz is
            missing. The first five missing tokens are printed.
    """
    parser = argparse.ArgumentParser(description="Finalize the Phase 2 BEV label cache")
    parser.add_argument("--config", default="configs/phase2_front.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    labels = cfg["labels"]
    cache_dir = labels["cache_dir"]
    version = cfg["data"]["version"]
    categories = tuple(labels["categories"])
    min_visibility = int(labels["min_visibility"])
    splits = {}
    for split in ("train", "val"):
        spec = label_spec(
            version,
            split,
            cfg["bev"]["x_bound"],
            cfg["bev"]["y_bound"],
            categories,
            min_visibility,
        )
        found = read_meta(cache_dir, version, split)
        if found != spec:
            raise SystemExit(
                f"{split} meta.json does not match this config.\ncache: {found}\nconfig: {spec}"
            )
        dataset = NuScenesBEVDataset(
            root=cfg["data"]["root"],
            version=version,
            split=split,
            cameras=cfg["data"]["cameras"],
            image_size=tuple(cfg["data"]["image_size"]),
            x_bound=tuple(cfg["bev"]["x_bound"]),
            y_bound=tuple(cfg["bev"]["y_bound"]),
            vehicle_categories=categories,
            min_visibility=min_visibility,
            cache_dir=cache_dir,
            augment=None,
        )
        missing = [
            token
            for token in dataset.tokens
            if not sample_path(cache_dir, version, split, token).is_file()
        ]
        if missing:
            preview = ", ".join(missing[:5])
            raise SystemExit(f"{split} is missing {len(missing)} npz files. First: {preview}")
        splits[split] = {"count": len(dataset.tokens), "spec": spec}
        log.info("%s cache has %d npz files", split, len(dataset.tokens))
    path = write_manifest(
        cache_dir,
        version,
        {"complete": True, "version": version, "splits": splits},
    )
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
