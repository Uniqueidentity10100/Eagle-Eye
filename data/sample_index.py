"""Compact per-sample records so loader workers do not hold NuScenes.

The main process walks the split once, then workers read paths, calibration,
ego poses, and label-cache paths. Sample order matches the dataset token list.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data.cache import sample_path
from data.geometry import pose_to_matrix, reference_ego_from_sensor


@dataclass(frozen=True)
class SampleIndex:
    """Numpy tables and path lists for one split. No NuScenes object."""

    tokens: tuple[str, ...]
    scene_descriptions: tuple[str, ...]
    locations: tuple[str, ...]
    cameras: tuple[str, ...]
    image_paths: tuple[tuple[str, ...], ...]
    cache_paths: tuple[str, ...]
    camera_intrinsics: np.ndarray
    camera_ego_from_sensor: np.ndarray
    camera_global_from_ego: np.ndarray
    lidar_global_from_ego: np.ndarray

    def __len__(self) -> int:
        return len(self.tokens)

    def extrinsic(self, index: int, camera_index: int) -> np.ndarray:
        """Lidar-keyframe ego from this camera, same chain as the devkit path."""
        return reference_ego_from_sensor(
            self.camera_ego_from_sensor[index, camera_index],
            self.camera_global_from_ego[index, camera_index],
            self.lidar_global_from_ego[index],
        )


def build_sample_index(
    nusc,
    tokens: list[str],
    cameras: tuple[str, ...],
    cache_dir: str | None,
    version: str,
    split: str,
) -> SampleIndex:
    """Read calibration and poses for ``tokens`` in that exact order."""
    if not tokens:
        raise ValueError("sample index needs at least one token")
    count = len(tokens)
    n_cameras = len(cameras)
    camera_intrinsics = np.zeros((count, n_cameras, 3, 3), dtype=np.float64)
    camera_ego_from_sensor = np.zeros((count, n_cameras, 4, 4), dtype=np.float64)
    camera_global_from_ego = np.zeros((count, n_cameras, 4, 4), dtype=np.float64)
    lidar_global_from_ego = np.zeros((count, 4, 4), dtype=np.float64)
    scene_descriptions: list[str] = []
    locations: list[str] = []
    image_paths: list[tuple[str, ...]] = []
    cache_paths: list[str] = []

    for index, token in enumerate(tokens):
        sample = nusc.get("sample", token)
        if "LIDAR_TOP" not in sample["data"]:
            raise KeyError(f"sample {sample['token']} has no LIDAR_TOP keyframe")
        lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        lidar_pose = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
        lidar_global_from_ego[index] = pose_to_matrix(lidar_pose["translation"], lidar_pose["rotation"])
        scene = nusc.get("scene", sample["scene_token"])
        location = nusc.get("log", scene["log_token"])["location"]
        scene_descriptions.append(str(scene["description"]))
        locations.append(str(location))
        paths = []
        for camera_index, camera in enumerate(cameras):
            if camera not in sample["data"]:
                raise KeyError(f"sample {sample['token']} is missing {camera}")
            sample_data = nusc.get("sample_data", sample["data"][camera])
            calibrated = nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
            ego_pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
            if calibrated["camera_intrinsic"] is None:
                raise ValueError(f"{camera} sample_data {sample_data['token']} has no camera_intrinsic")
            camera_intrinsics[index, camera_index] = np.asarray(
                calibrated["camera_intrinsic"], dtype=np.float64
            )
            camera_ego_from_sensor[index, camera_index] = pose_to_matrix(
                calibrated["translation"], calibrated["rotation"]
            )
            camera_global_from_ego[index, camera_index] = pose_to_matrix(
                ego_pose["translation"], ego_pose["rotation"]
            )
            paths.append(str(nusc.get_sample_data_path(sample_data["token"])))
        image_paths.append(tuple(paths))
        if cache_dir:
            cache_paths.append(str(sample_path(cache_dir, version, split, token)))
        else:
            cache_paths.append("")

    return SampleIndex(
        tokens=tuple(tokens),
        scene_descriptions=tuple(scene_descriptions),
        locations=tuple(locations),
        cameras=tuple(cameras),
        image_paths=tuple(image_paths),
        cache_paths=tuple(cache_paths),
        camera_intrinsics=camera_intrinsics,
        camera_ego_from_sensor=camera_ego_from_sensor,
        camera_global_from_ego=camera_global_from_ego,
        lidar_global_from_ego=lidar_global_from_ego,
    )
