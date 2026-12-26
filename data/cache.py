"""On-disk BEV targets so training does not rasterize maps every step.

One npz per sample lives under {cache_dir}/{version}/{split}/{token}.npz.
meta.json records the bounds, vehicle categories, and visibility floor.
A cache written for a different spec is refused rather than silently reused.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def cache_dir_for(cache_root: str, version: str, split: str) -> Path:
    return Path(cache_root) / version / split


def meta_path(cache_root: str, version: str, split: str) -> Path:
    return cache_dir_for(cache_root, version, split) / "meta.json"


def sample_path(cache_root: str, version: str, split: str, token: str) -> Path:
    return cache_dir_for(cache_root, version, split) / f"{token}.npz"


def label_spec(version: str, split: str, x_bound, y_bound, categories, min_visibility: int, raster: str | None = None) -> dict:
    spec = {
        "version": version,
        "split": split,
        "x_bound": [float(value) for value in x_bound],
        "y_bound": [float(value) for value in y_bound],
        "categories": list(categories),
        "min_visibility": int(min_visibility),
    }
    # Old Phase 2/3 meta.json files have no raster key. Omitting it keeps
    # those caches readable. Phase 4 records cell_center so the two caches
    # cannot be mixed.
    if raster:
        spec["raster"] = str(raster)
    return spec


def write_meta(cache_root: str, spec: dict) -> None:
    path = meta_path(cache_root, spec["version"], spec["split"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2) + "\n")


def read_meta(cache_root: str, version: str, split: str) -> dict | None:
    path = meta_path(cache_root, version, split)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def assert_meta(cache_root: str, spec: dict) -> None:
    """Raise when a cache directory was built with a different label spec."""
    found = read_meta(cache_root, spec["version"], spec["split"])
    directory = cache_dir_for(cache_root, spec["version"], spec["split"])
    if found is None:
        if directory.is_dir() and any(directory.glob("*.npz")):
            raise RuntimeError(
                f"BEV cache {directory} has npz files but no meta.json. "
                "Delete that directory and rerun tools/precompute_labels.py."
            )
        return
    if found != spec:
        raise RuntimeError(
            "BEV cache spec does not match this config.\n"
            f"cache: {found}\nconfig: {spec}\n"
            f"Delete {directory} and rerun tools/precompute_labels.py."
        )


def save_target(cache_root: str, version: str, split: str, token: str, target: np.ndarray) -> Path:
    path = sample_path(cache_root, version, split, token)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(target)
    if array.shape[0] != 2:
        raise ValueError(f"target must be (2, H, W), got {array.shape}")
    # uint8 keeps the scratch footprint small. Values are 0 or 1.
    stored = (array > 0.5).astype(np.uint8)
    np.savez_compressed(path, target=stored)
    return path


def belongs_to_shard(index: int, shard_index: int, num_shards: int) -> bool:
    """True when sample ``index`` is owned by this array task.

    Shards partition ``0 .. n-1`` by modulo, so every sample is written once.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be positive, got {num_shards}")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index {shard_index} is outside 0..{num_shards - 1}")
    return int(index) % int(num_shards) == int(shard_index)


def manifest_path(cache_root: str, version: str) -> Path:
    return Path(cache_root) / version / "manifest.json"


def write_manifest(cache_root: str, version: str, payload: dict) -> Path:
    path = manifest_path(cache_root, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def manifest_status(cache_root: str, version: str, specs: dict[str, dict]) -> tuple[int, str]:
    """Return ``(exit_code, message)`` for a login-node cache check.

    0 means the manifest is complete and its train/val specs match. 2 means
    the cache has not been finalized, so the launcher should submit the
    array. 1 means the manifest disagrees with this config.
    """
    path = manifest_path(cache_root, version)
    if not path.is_file():
        return 2, f"no label manifest at {path}"
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        return 1, f"label manifest {path} is not valid JSON ({exc})"
    if data.get("version") != version:
        return 1, f"label manifest version is {data.get('version')!r}, config wants {version!r}"
    if not data.get("complete"):
        return 2, f"label manifest {path} is not marked complete"
    splits = data.get("splits") or {}
    for name, spec in specs.items():
        block = splits.get(name) or {}
        found = block.get("spec")
        if found != spec:
            return 1, (
                f"label manifest spec for {name} does not match this config.\n"
                f"manifest: {found}\nconfig: {spec}\n"
                f"Delete {path.parent} and run bash scripts/run_phase2_full.sh again."
            )
        count = block.get("count")
        if not isinstance(count, int) or count < 1:
            return 1, f"label manifest {name} count is {count!r}"
    counts = ", ".join(f"{name} {splits[name]['count']}" for name in specs)
    return 0, f"label cache complete at {path} ({counts})"


def load_target(cache_root: str, version: str, split: str, token: str) -> np.ndarray | None:
    path = sample_path(cache_root, version, split, token)
    if not path.is_file():
        return None
    with np.load(path) as data:
        target = np.asarray(data["target"], dtype=np.float32)
    if target.ndim != 3 or target.shape[0] != 2:
        raise ValueError(f"{path} target has shape {target.shape}, expected (2, H, W)")
    return target
