"""On-disk BEV targets so training does not rasterize maps every step.

One npz per sample lives under {cache_dir}/{version}/{split}/{token}.npz.
meta.json records the bounds, vehicle categories, and visibility floor.
A cache written for a different spec is refused rather than silently reused.

The version directory keeps v1.0-mini and v1.0-trainval from sharing a
folder: the same sample token can exist in both releases, and a mini npz
must not satisfy a trainval load. Each npz stores a (2, rows, cols) mask
(channel 0 vehicle, channel 1 drivable). Load returns float32; save writes
uint8 0/1 to keep the scratch footprint small.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def cache_dir_for(cache_root: str, version: str, split: str) -> Path:
    """Directory that holds one split's npz files and its meta.json.

    Path is ``{cache_root}/{version}/{split}``. Version is in the path so
    mini and trainval caches stay separate even when tokens collide.

    Args:
        cache_root: str. Cache root, typically ``labels.cache_dir``.
        version: str. nuScenes release, ``v1.0-mini`` or ``v1.0-trainval``.
        split: str. ``train`` or ``val``.

    Returns:
        Path. Directory for that version and split. Not created here.
    """
    return Path(cache_root) / version / split


def meta_path(cache_root: str, version: str, split: str) -> Path:
    """Path of the label-spec JSON for one cached split.

    ``assert_meta`` reads this file before training so a grid or category
    change cannot silently reuse old rasters.

    Args:
        cache_root: str. Cache root.
        version: str. nuScenes release name.
        split: str. ``train`` or ``val``.

    Returns:
        Path. ``{cache_root}/{version}/{split}/meta.json``.
    """
    return cache_dir_for(cache_root, version, split) / "meta.json"


def sample_path(cache_root: str, version: str, split: str, token: str) -> Path:
    """Path of one sample's compressed BEV target.

    The file is ``{cache_dir}/{version}/{split}/{token}.npz``. Finalize
    checks existence of this path; the dataset loads ``target`` from it.

    Args:
        cache_root: str. Cache root.
        version: str. nuScenes release name.
        split: str. ``train`` or ``val``.
        token: str. nuScenes sample token, used as the file stem.

    Returns:
        Path. The npz path for that token.
    """
    return cache_dir_for(cache_root, version, split) / f"{token}.npz"


def label_spec(version: str, split: str, x_bound, y_bound, categories, min_visibility: int) -> dict:
    """Canonical dict of everything that changes a cached raster.

    Written to meta.json and compared on load. Bounds are stored as floats
    and categories as a list so JSON round-trips compare equal to a freshly
    built spec. Visibility is the integer floor, 1 through 4.

    Args:
        version: str. nuScenes release name.
        split: str. ``train`` or ``val``.
        x_bound: sequence of float. (x_min, x_max, dx) meters.
        y_bound: sequence of float. (y_min, y_max, dy) meters.
        categories: sequence of str. Vehicle category prefixes kept in
            channel 0, for example ``vehicle.car``.
        min_visibility: int. Minimum nuScenes visibility level, 1..4.

    Returns:
        dict. Keys: version, split, x_bound, y_bound, categories,
        min_visibility.
    """
    return {
        "version": version,
        "split": split,
        "x_bound": [float(value) for value in x_bound],
        "y_bound": [float(value) for value in y_bound],
        "categories": list(categories),
        "min_visibility": int(min_visibility),
    }


def write_meta(cache_root: str, spec: dict) -> None:
    """Write ``spec`` to that split's meta.json, creating parents as needed.

    Precompute calls this before writing npz files so a later training job
    can refuse a cache whose bounds or categories do not match.

    Args:
        cache_root: str. Cache root.
        spec: dict. Output of ``label_spec``. Must contain ``version`` and
            ``split``.

    Returns:
        None. The JSON file is overwritten.
    """
    path = meta_path(cache_root, spec["version"], spec["split"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2) + "\n")


def read_meta(cache_root: str, version: str, split: str) -> dict | None:
    """Load a split's meta.json, or None when the file is absent.

    Finalize compares the returned dict to the config spec. A missing file
    is distinct from a mismatch: the cache may not have been started.

    Args:
        cache_root: str. Cache root.
        version: str. nuScenes release name.
        split: str. ``train`` or ``val``.

    Returns:
        dict or None. Parsed meta.json, or None if the path is not a file.
    """
    path = meta_path(cache_root, version, split)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def assert_meta(cache_root: str, spec: dict) -> None:
    """Raise when a cache directory was built with a different label spec.

    Three cases: no meta and no npz is a cache that has not started, so
    the caller may proceed; npz files without meta.json are refused
    because the rasters cannot be trusted; a meta.json that disagrees
    with ``spec`` is refused so a bound or visibility change cannot reuse
    old labels.

    Args:
        cache_root: str. Cache root.
        spec: dict. Output of ``label_spec`` for this run.

    Returns:
        None. Raises RuntimeError when the on-disk cache is unusable.
    """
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
    """Write one (2, rows, cols) target as a compressed uint8 npz.

    Values above 0.5 become 1, the rest 0. The dataset later loads them
    back as float32. The parent directory is created so a shard can write
    the first file of a split.

    Args:
        cache_root: str. Cache root.
        version: str. nuScenes release name.
        split: str. ``train`` or ``val``.
        token: str. Sample token; becomes the npz stem.
        target: np.ndarray. (2, rows, cols) vehicle/drivable mask. Channel
            0 vehicle, channel 1 drivable.

    Returns:
        Path. The written npz path
        ``{cache_root}/{version}/{split}/{token}.npz``.
    """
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
    Array jobs call this so two tasks never rasterize the same token.

    Args:
        index: int. Sample index in the split, 0-based.
        shard_index: int. This task's shard, in ``0 .. num_shards-1``.
        num_shards: int. Number of array tasks. Must be positive.

    Returns:
        bool. True when ``index % num_shards == shard_index``.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be positive, got {num_shards}")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index {shard_index} is outside 0..{num_shards - 1}")
    return int(index) % int(num_shards) == int(shard_index)


def manifest_path(cache_root: str, version: str) -> Path:
    """Path of the version-level completeness manifest.

    The manifest sits beside the split folders, at
    ``{cache_root}/{version}/manifest.json``, so one login-node check can
    see both train and val.

    Args:
        cache_root: str. Cache root.
        version: str. nuScenes release name.

    Returns:
        Path. Manifest path. Not created here.
    """
    return Path(cache_root) / version / "manifest.json"


def write_manifest(cache_root: str, version: str, payload: dict) -> Path:
    """Write the version manifest JSON and return its path.

    Finalize writes this only after both splits have matching meta.json
    files and every expected npz exists. Training launchers then read it
    through ``manifest_status``.

    Args:
        cache_root: str. Cache root.
        version: str. nuScenes release name.
        payload: dict. JSON-serializable manifest body, typically
            ``complete``, ``version``, and per-split ``spec`` / ``count``.

    Returns:
        Path. The written ``{cache_root}/{version}/manifest.json``.
    """
    path = manifest_path(cache_root, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def manifest_status(cache_root: str, version: str, specs: dict[str, dict]) -> tuple[int, str]:
    """Return ``(exit_code, message)`` for a login-node cache check.

    0 means the manifest is complete and its train/val specs match. 2 means
    the cache has not been finalized, so the launcher should submit the
    array. 1 means the manifest disagrees with this config.

    A missing file, invalid JSON, wrong version, incomplete flag, spec
    mismatch, or a non-positive count each map onto those codes so the
    shell launcher can branch without parsing the cache itself.

    Args:
        cache_root: str. Cache root.
        version: str. nuScenes release name the config asked for.
        specs: dict[str, dict]. Split name to ``label_spec`` dict. Each
            named split must appear in the manifest with a matching spec
            and a count of at least 1.

    Returns:
        tuple[int, str]. Exit code (0, 1, or 2) and a human-readable
        message for the launcher log.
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
    """Load one cached target, or None when that npz is not on disk.

    The stored array is uint8; this cast to float32 so the loss and the
    metrics see the same dtype as an on-the-fly raster. A file whose
    ``target`` is not (2, H, W) is an error: a silent reshape would train
    on the wrong grid.

    Args:
        cache_root: str. Cache root.
        version: str. nuScenes release name.
        split: str. ``train`` or ``val``.
        token: str. Sample token.

    Returns:
        np.ndarray or None. (2, rows, cols) float32, channel 0 vehicle
        and channel 1 drivable, or None on a cache miss.
    """
    path = sample_path(cache_root, version, split, token)
    if not path.is_file():
        return None
    with np.load(path) as data:
        target = np.asarray(data["target"], dtype=np.float32)
    if target.ndim != 3 or target.shape[0] != 2:
        raise ValueError(f"{path} target has shape {target.shape}, expected (2, H, W)")
    return target
