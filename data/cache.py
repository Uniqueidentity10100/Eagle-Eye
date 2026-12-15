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


def label_spec(version: str, split: str, x_bound, y_bound, categories, min_visibility: int) -> dict:
    return {
        "version": version,
        "split": split,
        "x_bound": [float(value) for value in x_bound],
        "y_bound": [float(value) for value in y_bound],
        "categories": list(categories),
        "min_visibility": int(min_visibility),
    }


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


def load_target(cache_root: str, version: str, split: str, token: str) -> np.ndarray | None:
    path = sample_path(cache_root, version, split, token)
    if not path.is_file():
        return None
    with np.load(path) as data:
        target = np.asarray(data["target"], dtype=np.float32)
    if target.ndim != 3 or target.shape[0] != 2:
        raise ValueError(f"{path} target has shape {target.shape}, expected (2, H, W)")
    return target
