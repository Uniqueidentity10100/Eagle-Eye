"""Local data subsets: present files, trainval blobs, and a val cap.

nuScenes does not store which blob archive holds a keyframe. A blob subset
therefore means: keep a sample only when its CAM_FRONT and LIDAR_TOP
keyframe files are on disk after those archives were extracted.
"""

from __future__ import annotations

from pathlib import Path


def parse_blobs(value) -> list[int] | None:
    """Return sorted blob ids in 1..10, or None when no subset was requested."""
    if value is None or value == "" or value == []:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        parts: list[str] = []
        for chunk in text.replace(" ", "").split(","):
            if not chunk:
                continue
            if "-" in chunk:
                start_text, end_text = chunk.split("-", 1)
                start, end = int(start_text), int(end_text)
                if end < start:
                    raise ValueError(f"blob range {chunk} is empty")
                parts.extend(str(item) for item in range(start, end + 1))
            else:
                parts.append(chunk)
        value = parts
    blobs = []
    for item in value:
        blob = int(item)
        if blob < 1 or blob > 10:
            raise ValueError(f"trainval blob ids must be 1..10, got {blob}")
        if blob not in blobs:
            blobs.append(blob)
    if not blobs:
        return None
    return sorted(blobs)


def blob_label(blobs: list[int] | None) -> str:
    if not blobs:
        return ""
    return "blobs-" + "-".join(str(item) for item in blobs)


def sample_files_present(nusc, sample: dict, cameras) -> bool:
    """True when every requested camera keyframe and LIDAR_TOP are files."""
    channels = list(cameras) + ["LIDAR_TOP"]
    for channel in channels:
        token = (sample.get("data") or {}).get(channel)
        if not token:
            return False
        path = Path(nusc.get_sample_data_path(token))
        if not path.is_file():
            return False
    return True


def subset_name(cfg: dict) -> str:
    data = cfg.get("data") or {}
    version = str(data.get("version") or "unknown")
    blobs = parse_blobs(data.get("blobs"))
    parts = [version]
    label = blob_label(blobs)
    if label:
        parts.append(label)
    if data.get("max_samples") is not None:
        parts.append(f"train-{int(data['max_samples'])}")
    if data.get("max_val_samples") is not None:
        parts.append(f"val-{int(data['max_val_samples'])}")
    elif data.get("require_present_files") or blobs:
        parts.append("present-files")
    return " ".join(parts)
