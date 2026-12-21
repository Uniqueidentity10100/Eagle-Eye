"""Config loading. Paths expand ${USER} and optional ${SCRATCH}."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from data.layout import CAMERAS


def expand_path(text: str) -> str:
    user = os.environ.get("USER") or "user"
    scratch = os.environ.get("SCRATCH") or f"/scratch/{user}"
    expanded = text.replace("${USER}", user).replace("$USER", user)
    expanded = expanded.replace("${SCRATCH}", scratch).replace("$SCRATCH", scratch)
    return os.path.expanduser(os.path.expandvars(expanded))


def _expand(value):
    if isinstance(value, str):
        return expand_path(value)
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def load_config(path: str | Path) -> dict:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"config not found: {config_path}")
    with config_path.open() as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"{config_path} did not contain a YAML mapping")
    cfg = _expand(cfg)
    root_override = os.environ.get("NUSCENES_ROOT")
    if root_override:
        cfg["data"]["root"] = expand_path(root_override)
    checkpoint_override = os.environ.get("CHECKPOINT_DIR")
    if checkpoint_override:
        cfg["train"]["checkpoint_dir"] = expand_path(checkpoint_override)
    _apply_local_overrides(cfg)
    _validate(cfg)
    return cfg


def _apply_local_overrides(cfg: dict) -> None:
    """Env overrides used by the Mac launcher. Cluster configs ignore them."""
    run = cfg.get("run") or {}
    if not bool(run.get("local")):
        return
    version = os.environ.get("LSS_LOCAL_VERSION")
    if version:
        cfg["data"]["version"] = version
    blobs = os.environ.get("LSS_LOCAL_BLOBS")
    if blobs:
        from data.subset import parse_blobs

        cfg["data"]["blobs"] = parse_blobs(blobs)
        cfg["data"]["require_present_files"] = True
        cfg["data"]["version"] = "v1.0-trainval"
    max_val = os.environ.get("LSS_MAX_VAL_SAMPLES")
    if max_val:
        cfg["data"]["max_val_samples"] = int(max_val)
    steps = os.environ.get("LSS_LOCAL_STEPS")
    if steps:
        cfg["train"]["steps"] = int(steps)


def _validate(cfg: dict) -> None:
    if cfg.get("classes") != ["vehicle", "drivable"]:
        raise ValueError("classes must be [vehicle, drivable] so channel 0 is vehicle and channel 1 is drivable")
    kind = str(cfg.get("model", {}).get("kind", "lss"))
    cameras = list(cfg["data"]["cameras"])
    if kind == "lss":
        if cameras != list(CAMERAS):
            raise ValueError(f"data.cameras must be {list(CAMERAS)}")
    elif kind in ("ipm", "view_transform"):
        if cameras != ["CAM_FRONT"]:
            raise ValueError("ipm and view_transform use only CAM_FRONT, in that order")
        backbone = str(cfg["model"].get("backbone", "resnet18"))
        if backbone not in ("tiny", "resnet18", "efficientnet_b0"):
            raise ValueError(f"model.backbone must be tiny, resnet18, or efficientnet_b0, got {backbone}")
        if kind == "ipm":
            ipm_mode = str(cfg["model"].get("ipm", "backward"))
            if ipm_mode not in ("backward", "forward"):
                raise ValueError(f"model.ipm must be backward or forward, got {ipm_mode}")
    else:
        raise ValueError(f"model.kind must be lss, ipm, or view_transform, got {kind}")
    image_size = cfg["data"]["image_size"]
    if len(image_size) != 2 or int(image_size[0]) < 8 or int(image_size[1]) < 8:
        raise ValueError(f"data.image_size must be [height, width] of at least 8, got {image_size}")
    for key in ("x_bound", "y_bound", "d_bound"):
        bound = cfg["bev"][key]
        if len(bound) != 3:
            raise ValueError(f"bev.{key} must be [min, max, step]")
    if int(cfg["train"]["batch_size"]) < 1:
        raise ValueError("train.batch_size must be positive")
    if float(cfg["train"]["lr"]) <= 0:
        raise ValueError("train.lr must be positive")
    if int(cfg["train"]["epochs"]) < 1:
        raise ValueError("train.epochs must be positive")
    if cfg["train"].get("steps") is not None and int(cfg["train"]["steps"]) < 1:
        raise ValueError("train.steps must be positive")
    data = cfg["data"]
    if data.get("max_val_samples") is not None and int(data["max_val_samples"]) < 1:
        raise ValueError("data.max_val_samples must be positive")
    if data.get("blobs") not in (None, "", []):
        from data.subset import parse_blobs

        parse_blobs(data.get("blobs"))
        if data.get("version") != "v1.0-trainval":
            raise ValueError("data.blobs is only valid with version v1.0-trainval")
    amp_dtype = str(cfg["train"].get("amp_dtype", "bf16")).lower()
    if amp_dtype not in ("bf16", "bfloat16", "fp16", "float16", "half", "fp32", "float32", "none"):
        raise ValueError(f"train.amp_dtype must be bf16, fp16, or fp32, got {amp_dtype}")
