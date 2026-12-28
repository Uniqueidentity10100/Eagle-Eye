"""Time the six-camera loader. Does not train.

Reports decode time for one sample and DataLoader throughput for a list of
worker counts. pin_memory follows CUDA availability, same as training.

    python tools/profile_loader.py --config configs/phase3_lss.yaml --batches 8
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import NuScenesBEVDataset, build_dataloader
from utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile the BEV training loader")
    parser.add_argument("--config", default="configs/phase3_lss.yaml")
    parser.add_argument("--batches", type=int, default=8, help="Timed batches after one warmup batch")
    parser.add_argument("--workers", default="0,2,4,6", help="Comma-separated worker counts")
    parser.add_argument("--samples", type=int, default=32, help="Decode samples timed in the main process")
    parser.add_argument("--root", default=None, help="nuScenes dataroot. Overrides the config")
    parser.add_argument("--version", default=None, help="v1.0-mini or v1.0-trainval. Overrides the config")
    parser.add_argument("--cache-dir", default=None, help="Label cache. Overrides labels.cache_dir")
    parser.add_argument("--batch-size", type=int, default=None, help="Overrides train.batch_size")
    return parser.parse_args()


def time_decode(cfg: dict, samples: int) -> None:
    labels = cfg.get("labels") or {}
    categories = labels.get("categories")
    dataset = NuScenesBEVDataset(
        root=cfg["data"]["root"],
        version=cfg["data"]["version"],
        split="train",
        cameras=cfg["data"]["cameras"],
        image_size=tuple(cfg["data"]["image_size"]),
        x_bound=tuple(cfg["bev"]["x_bound"]),
        y_bound=tuple(cfg["bev"]["y_bound"]),
        vehicle_categories=tuple(categories) if categories else None,
        min_visibility=labels.get("min_visibility"),
        cache_dir=labels.get("cache_dir"),
        max_samples=cfg["data"].get("max_samples"),
        augment=cfg.get("augment"),
        raster=str(labels.get("raster") or "round"),
    )
    count = min(samples, len(dataset))
    # First sample pays NuScenes and map startup. Time the rest.
    dataset[0]
    started = time.perf_counter()
    for index in range(1, count):
        dataset[index]
    elapsed = time.perf_counter() - started
    per_sample = elapsed / max(count - 1, 1)
    print(
        f"decode samples {count - 1} image {tuple(cfg['data']['image_size'])} "
        f"cameras {len(cfg['data']['cameras'])} sec_per_sample {per_sample:.4f}"
    )


def time_loader(cfg: dict, workers: int, batches: int) -> None:
    cfg = dict(cfg)
    cfg["data"] = dict(cfg["data"])
    cfg["data"]["num_workers"] = workers
    loader = build_dataloader(cfg, "train", shuffle=False)
    iterator = iter(loader)
    next(iterator)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    seen = 0
    for _ in range(batches):
        batch = next(iterator)
        seen += int(batch["images"].shape[0])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    print(
        f"loader workers {workers} pin_memory {torch.cuda.is_available()} "
        f"batches {batches} batch {cfg['train']['batch_size']} "
        f"sec_per_batch {elapsed / batches:.4f} samples_per_sec {seen / elapsed:.2f}"
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.root:
        cfg["data"]["root"] = args.root
    if args.version:
        cfg["data"]["version"] = args.version
    if args.cache_dir:
        cfg["labels"]["cache_dir"] = args.cache_dir
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    print(
        f"config {args.config} version {cfg['data']['version']} "
        f"cuda {torch.cuda.is_available()} cpus {torch.get_num_threads()}"
    )
    time_decode(cfg, args.samples)
    for text in args.workers.split(","):
        time_loader(cfg, int(text), args.batches)


if __name__ == "__main__":
    main()
