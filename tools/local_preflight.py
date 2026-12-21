"""Print disk, memory, device, and which local samples are present.

Used by scripts/run_phase2_local.sh before any cache or training starts.
Does not train. Opens nuScenes only when the metadata tables are present.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.layout import missing_metadata
from data.subset import parse_blobs, subset_name
from utils.config import load_config
from utils.device import amp_settings, describe_device, select_device


def _gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.1f} GB"


def _memory_bytes() -> int | None:
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        if page > 0 and pages > 0:
            return int(page) * int(pages)
    except (ValueError, OSError, AttributeError):
        return None
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Phase 2 disk and data preflight")
    parser.add_argument("--config", default="configs/phase2_local.yaml")
    parser.add_argument("--root", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.root:
        cfg["data"]["root"] = args.root
    root = Path(cfg["data"]["root"])
    version = cfg["data"]["version"]
    usage = shutil.disk_usage(root if root.exists() else Path.cwd())
    print(f"disk free: {_gb(usage.free)} of {_gb(usage.total)} on {root if root.exists() else Path.cwd()}")
    memory = _memory_bytes()
    if memory is not None:
        print(f"memory: {_gb(memory)}")
    device = select_device()
    amp, amp_dtype = amp_settings(cfg, device)
    print(f"device: {describe_device(device, amp, amp_dtype)}")
    print(f"data root: {root}")
    print(f"subset: {subset_name(cfg)}")
    blobs = parse_blobs(cfg["data"].get("blobs"))
    if blobs:
        print("requested trainval blobs: " + ", ".join(str(item) for item in blobs))
        print("blob ids are not stored in the metadata; samples without keyframe files are skipped.")
    if usage.free < 2 * 1024 ** 3:
        print("less than 2 GB free. Free space before caching labels or writing checkpoints.", file=sys.stderr)
        return 1
    missing = missing_metadata(root, version)
    if missing:
        print(f"missing {version} metadata under {root}:", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        return 1
    maps = root / "maps" / "expansion"
    if not maps.is_dir():
        print(f"missing map expansion at {maps}", file=sys.stderr)
        return 1
    from data.dataset import dataset_from_config

    for split in ("train", "val"):
        dataset = dataset_from_config(cfg, split, for_cache=True)
        print(f"{split} samples present: {len(dataset)}")
        if split == "val" and cfg["data"].get("max_val_samples") is not None:
            cap = int(cfg["data"]["max_val_samples"])
            print(f"val eval cap: {min(cap, len(dataset))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
