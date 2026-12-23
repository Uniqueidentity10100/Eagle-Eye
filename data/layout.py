"""Expected nuScenes dataroot pieces, shared by the dataset and the layout check."""

from __future__ import annotations

from pathlib import Path

CAMERAS: tuple[str, ...] = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)

META_FILES: tuple[str, ...] = (
    "attribute.json",
    "calibrated_sensor.json",
    "category.json",
    "ego_pose.json",
    "instance.json",
    "log.json",
    "map.json",
    "sample.json",
    "sample_annotation.json",
    "sample_data.json",
    "scene.json",
    "sensor.json",
    "visibility.json",
)

MAP_LOCATIONS: tuple[str, ...] = (
    "boston-seaport",
    "singapore-hollandvillage",
    "singapore-onenorth",
    "singapore-queenstown",
)


def missing_metadata(root: Path | str, version: str) -> list[Path]:
    """Return required metadata tables that are not files under root/version."""
    base = Path(root) / version
    return [base / name for name in META_FILES if not (base / name).is_file()]


def require_metadata(root: Path | str, version: str) -> None:
    """Raise FileNotFoundError listing every missing mini/trainval table."""
    missing = missing_metadata(root, version)
    if not missing:
        return
    lines = "\n".join(str(path) for path in missing)
    raise FileNotFoundError(
        f"nuScenes {version} metadata is incomplete under {root}. "
        f"Missing {len(missing)} table(s):\n{lines}\n"
        "Download that split from https://www.nuscenes.org/nuscenes and extract "
        f"it so {version}/*.json sits in the dataroot. This code does not download data."
    )


OPTIONAL_CAMERA_ONLY: tuple[str, ...] = (
    "samples/LIDAR_TOP",
    "sweeps/LIDAR_TOP",
)


def layout_rows(root: Path | str, version: str) -> list[tuple[str, Path, bool]]:
    """Present/missing rows for metadata, sensor folders, and map expansion."""
    base = Path(root)
    rows: list[tuple[str, Path, bool]] = []
    for name in META_FILES:
        path = base / version / name
        rows.append((f"metadata {version}/{name}", path, path.is_file()))
    for camera in CAMERAS:
        path = base / "samples" / camera
        rows.append((f"samples/{camera}", path, path.is_dir()))
    lidar = base / "samples" / "LIDAR_TOP"
    rows.append(("samples/LIDAR_TOP", lidar, lidar.is_dir()))
    sweeps = base / "sweeps" / "LIDAR_TOP"
    rows.append(("sweeps/LIDAR_TOP", sweeps, sweeps.is_dir()))
    for location in MAP_LOCATIONS:
        path = base / "maps" / "expansion" / f"{location}.json"
        rows.append((f"maps/expansion/{location}.json", path, path.is_file()))
    other = "v1.0-trainval" if version != "v1.0-trainval" else "v1.0-mini"
    other_sample = base / other / "sample.json"
    rows.append((f"metadata {other}/sample.json", other_sample, other_sample.is_file()))
    return rows
