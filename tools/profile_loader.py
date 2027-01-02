"""Time the six-camera loader. Does not train.

Builds the nuScenes dataset once, then measures steady-state DataLoader
throughput after the prefetch queue is full. Also times host-to-device
copies with and without pin_memory, and a half-resolution JPEG decode.
Training defaults stay unchanged: this tool does not write configs.

    python tools/profile_loader.py --config configs/phase3_lss.yaml --batches 40
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.bev import RASTER_ROUND
from data.dataset import NuScenesBEVDataset, release_worker_devkit
from utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile the BEV training loader")
    parser.add_argument("--config", default="configs/phase3_lss.yaml")
    parser.add_argument("--batches", type=int, default=40, help="Timed batches after warmup")
    parser.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="Warmup batches before timing. 0 means prefetch_factor * workers + 2",
    )
    parser.add_argument("--workers", default="0,2,4,6,8", help="Comma-separated worker counts")
    parser.add_argument("--samples", type=int, default=32, help="Decode samples timed in the main process")
    parser.add_argument("--root", default=None, help="nuScenes dataroot. Overrides the config")
    parser.add_argument("--version", default=None, help="v1.0-mini or v1.0-trainval. Overrides the config")
    parser.add_argument("--cache-dir", default=None, help="Label cache. Overrides labels.cache_dir")
    parser.add_argument("--batch-size", type=int, default=None, help="Overrides train.batch_size")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap the split. For a bounded local preview")
    parser.add_argument("--skip-h2d", action="store_true", help="Skip host-to-device copy timing")
    return parser.parse_args()


def build_dataset(cfg: dict, jpeg_decode: str = "full") -> NuScenesBEVDataset:
    labels = cfg.get("labels") or {}
    categories = labels.get("categories")
    data_cfg = cfg["data"]
    return NuScenesBEVDataset(
        root=data_cfg["root"],
        version=data_cfg["version"],
        split="train",
        cameras=data_cfg["cameras"],
        image_size=tuple(data_cfg["image_size"]),
        x_bound=tuple(cfg["bev"]["x_bound"]),
        y_bound=tuple(cfg["bev"]["y_bound"]),
        vehicle_categories=tuple(categories) if categories else None,
        min_visibility=labels.get("min_visibility"),
        cache_dir=labels.get("cache_dir"),
        max_samples=data_cfg.get("max_samples"),
        augment=cfg.get("augment"),
        raster=str(labels.get("raster") or RASTER_ROUND),
        jpeg_decode=jpeg_decode,
    )


def make_loader(dataset: NuScenesBEVDataset, batch_size: int, workers: int, pin_memory: bool) -> DataLoader:
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": workers,
        "pin_memory": pin_memory,
    }
    if workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
        loader_kwargs["worker_init_fn"] = release_worker_devkit
    return DataLoader(dataset, **loader_kwargs)


def warmup_count(workers: int, requested: int) -> int:
    if requested > 0:
        return requested
    if workers <= 0:
        return 2
    # prefetch_factor is 2, same as training. Fill that queue, then one extra batch.
    return 2 * workers + 2


def time_decode(dataset: NuScenesBEVDataset, samples: int, label: str) -> float:
    count = min(samples, len(dataset))
    dataset[0]
    started = time.perf_counter()
    for index in range(1, count):
        dataset[index]
    elapsed = time.perf_counter() - started
    timed = max(count - 1, 1)
    per_sample = elapsed / timed
    print(
        f"decode {label} samples {timed} image {dataset.image_size} "
        f"cameras {len(dataset.cameras)} sec_per_sample {per_sample:.4f}"
    )
    return per_sample


def next_batch(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def time_loader(
    dataset: NuScenesBEVDataset,
    batch_size: int,
    workers: int,
    batches: int,
    warmup: int,
    pin_memory: bool,
) -> None:
    loader = make_loader(dataset, batch_size, workers, pin_memory)
    iterator = iter(loader)
    warm = warmup_count(workers, warmup)
    for _ in range(warm):
        _batch, iterator = next_batch(iterator, loader)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    seen = 0
    for _ in range(batches):
        batch, iterator = next_batch(iterator, loader)
        seen += int(batch["images"].shape[0])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    print(
        f"loader workers {workers} pin_memory {pin_memory} warmup {warm} "
        f"batches {batches} batch {batch_size} "
        f"sec_per_batch {elapsed / batches:.4f} samples_per_sec {seen / elapsed:.2f}"
    )
    del iterator
    del loader


def time_h2d(dataset: NuScenesBEVDataset, batch_size: int, workers: int, batches: int, pin_memory: bool) -> None:
    if not torch.cuda.is_available():
        print(f"h2d pin_memory {pin_memory} skipped cuda unavailable")
        return
    device = torch.device("cuda")
    loader = make_loader(dataset, batch_size, workers, pin_memory)
    iterator = iter(loader)
    warm = warmup_count(workers, 0)
    for _ in range(warm):
        _batch, iterator = next_batch(iterator, loader)
    torch.cuda.synchronize()
    started = time.perf_counter()
    seen = 0
    for _ in range(batches):
        batch, iterator = next_batch(iterator, loader)
        images = batch["images"].to(device, non_blocking=True)
        intrinsics = batch["intrinsics"].to(device, non_blocking=True)
        extrinsics = batch["extrinsics"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        seen += int(images.shape[0])
        del images, intrinsics, extrinsics, target
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    print(
        f"h2d workers {workers} pin_memory {pin_memory} warmup {warm} "
        f"batches {batches} batch {batch_size} "
        f"sec_per_batch {elapsed / batches:.4f} samples_per_sec {seen / elapsed:.2f}"
    )
    del iterator
    del loader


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
    if args.max_samples:
        cfg["data"]["max_samples"] = args.max_samples
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK", "")
    print(
        f"config {args.config} version {cfg['data']['version']} "
        f"cuda {torch.cuda.is_available()} torch_threads {torch.get_num_threads()} "
        f"slurm_cpus {slurm_cpus or 'unset'} samples_cap {cfg['data'].get('max_samples')}"
    )
    dataset = build_dataset(cfg, jpeg_decode="full")
    time_decode(dataset, args.samples, "full")
    reduced = build_dataset(cfg, jpeg_decode="reduced")
    time_decode(reduced, args.samples, "reduced")
    del reduced
    batch_size = int(cfg["train"]["batch_size"])
    pin_default = torch.cuda.is_available()
    for text in args.workers.split(","):
        time_loader(dataset, batch_size, int(text), args.batches, args.warmup, pin_default)
    if not args.skip_h2d:
        train_workers = int(cfg["data"]["num_workers"])
        time_h2d(dataset, batch_size, train_workers, args.batches, True)
        time_h2d(dataset, batch_size, train_workers, args.batches, False)


if __name__ == "__main__":
    main()
