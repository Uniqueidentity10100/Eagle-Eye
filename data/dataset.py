"""nuScenes keyframes as six-camera inputs and a two-channel BEV target.

Each sample loads the six surround images, scales intrinsics to the training
resolution, and expresses every camera in the lidar keyframe ego via
sensor → ego → global. Vehicle boxes and map-expansion drivable polygons
are rasterized in that same ego frame. Missing metadata or maps raise
before any label is invented.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.bev import rasterize_bev
from data.geometry import (
    pose_to_matrix,
    reference_ego_from_sensor,
    scale_intrinsic,
    transform_points,
)
from data.layout import CAMERAS, MAP_LOCATIONS, require_metadata


def _polygon_parts(polygon) -> list:
    if polygon.geom_type == "Polygon":
        return [polygon]
    if polygon.geom_type == "MultiPolygon":
        return list(polygon.geoms)
    raise TypeError(f"map polygon has geometry type {polygon.geom_type}")


class NuScenesBEVDataset(Dataset):
    """Keyframes with images, camera geometry, and vehicle/drivable targets."""

    def __init__(
        self,
        root: str,
        version: str = "v1.0-mini",
        split: str = "train",
        cameras: tuple[str, ...] | list[str] = CAMERAS,
        image_size: tuple[int, int] = (128, 352),
        x_bound: tuple[float, float, float] = (-50.0, 50.0, 0.5),
        y_bound: tuple[float, float, float] = (-50.0, 50.0, 0.5),
    ) -> None:
        if tuple(cameras) != CAMERAS:
            raise ValueError(f"cameras must be {list(CAMERAS)} in that order, got {list(cameras)}")
        if version not in ("v1.0-mini", "v1.0-trainval"):
            raise ValueError(f"unsupported nuScenes version {version}")
        if split not in ("train", "val"):
            raise ValueError(f"split must be train or val, got {split}")
        self.root = str(root)
        self.version = version
        self.split = split
        self.cameras = CAMERAS
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.x_bound = tuple(float(value) for value in x_bound)
        self.y_bound = tuple(float(value) for value in y_bound)
        require_metadata(self.root, version)
        try:
            from nuscenes.nuscenes import NuScenes
            from nuscenes.utils.splits import create_splits_scenes
        except ImportError as exc:
            raise ImportError(
                "nuscenes-devkit is not installed. Create the env from "
                "requirements/environment.yml on a compute node."
            ) from exc
        self.nusc = NuScenes(version=version, dataroot=self.root, verbose=False)
        split_name = ("mini_" if version == "v1.0-mini" else "") + split
        scenes = set(create_splits_scenes()[split_name])
        self.tokens: list[str] = []
        locations: set[str] = set()
        for sample in self.nusc.sample:
            scene = self.nusc.get("scene", sample["scene_token"])
            if scene["name"] not in scenes:
                continue
            self.tokens.append(sample["token"])
            log = self.nusc.get("log", scene["log_token"])
            locations.add(log["location"])
        if not self.tokens:
            raise RuntimeError(f"no {version} samples in split {split_name} under {self.root}")
        unknown = sorted(locations - set(MAP_LOCATIONS))
        if unknown:
            raise RuntimeError(f"nuScenes log locations are not in the map expansion: {unknown}")
        self._require_maps(locations)
        self._maps: dict = {}

    def _require_maps(self, locations: set[str]) -> None:
        missing = []
        for location in sorted(locations):
            path = Path(self.root) / "maps" / "expansion" / f"{location}.json"
            if not path.is_file():
                missing.append(str(path))
        if missing:
            raise FileNotFoundError(
                "nuScenes map expansion is required for drivable-area targets. Missing:\n"
                + "\n".join(missing)
                + "\nDownload Map expansion v1.3 from https://www.nuscenes.org/nuscenes and "
                "extract it so maps/expansion/<location>.json is inside the dataroot."
            )

    def __len__(self) -> int:
        return len(self.tokens)

    def _map(self, location: str):
        if location not in self._maps:
            from nuscenes.map_expansion.map_api import NuScenesMap

            self._maps[location] = NuScenesMap(dataroot=self.root, map_name=location)
        return self._maps[location]

    def _load_image(self, path: str, intrinsic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"camera image missing: {path}")
        src_h, src_w = bgr.shape[:2]
        dst_h, dst_w = self.image_size
        resized = cv2.resize(bgr, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        image = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
        scaled = scale_intrinsic(intrinsic, (src_h, src_w), (dst_h, dst_w))
        return image, scaled

    def _vehicle_polygons(self, sample, ego_from_global: np.ndarray) -> list[np.ndarray]:
        polygons = []
        for ann_token in sample["anns"]:
            ann = self.nusc.get("sample_annotation", ann_token)
            if not ann["category_name"].startswith("vehicle."):
                continue
            box = self.nusc.get_box(ann_token)
            if hasattr(box, "bottom_corners"):
                corners = box.bottom_corners()
            else:
                corners = box.corners()[:, [2, 3, 7, 6]]
            ego = transform_points(corners.T[:, :3], ego_from_global)
            polygons.append(ego[:, :2])
        return polygons

    def _drivable_polygons(self, location: str, ego_translation: np.ndarray, ego_from_global: np.ndarray):
        x_min, x_max, _ = self.x_bound
        y_min, y_max, _ = self.y_bound
        reach = float(np.hypot(max(abs(x_min), abs(x_max)), max(abs(y_min), abs(y_max)))) + 1.0
        ego_x, ego_y = float(ego_translation[0]), float(ego_translation[1])
        patch = (ego_x - reach, ego_y - reach, ego_x + reach, ego_y + reach)
        nusc_map = self._map(location)
        records = nusc_map.get_records_in_patch(patch, layer_names=["drivable_area"], mode="intersect")
        exteriors: list[np.ndarray] = []
        holes: list[list[np.ndarray]] = []
        for token in records["drivable_area"]:
            record = nusc_map.get("drivable_area", token)
            poly_tokens = list(record.get("polygon_tokens") or [])
            if not poly_tokens and record.get("polygon_token"):
                poly_tokens = [record["polygon_token"]]
            for poly_token in poly_tokens:
                geometry = nusc_map.extract_polygon(poly_token)
                for part in _polygon_parts(geometry):
                    exterior_xy = np.asarray(part.exterior.coords, dtype=np.float64)[:, :2]
                    exterior = transform_points(
                        np.column_stack([exterior_xy, np.zeros(len(exterior_xy))]),
                        ego_from_global,
                    )[:, :2]
                    hole_xy = []
                    for interior in part.interiors:
                        coords = np.asarray(interior.coords, dtype=np.float64)[:, :2]
                        hole = transform_points(
                            np.column_stack([coords, np.zeros(len(coords))]),
                            ego_from_global,
                        )[:, :2]
                        hole_xy.append(hole)
                    exteriors.append(exterior)
                    holes.append(hole_xy)
        return exteriors, holes

    def __getitem__(self, index: int) -> dict:
        if index < 0 or index >= len(self.tokens):
            raise IndexError(f"sample index {index} outside 0..{len(self.tokens) - 1}")
        sample = self.nusc.get("sample", self.tokens[index])
        if "LIDAR_TOP" not in sample["data"]:
            raise KeyError(f"sample {sample['token']} has no LIDAR_TOP keyframe")
        lidar_sd = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        lidar_pose = self.nusc.get("ego_pose", lidar_sd["ego_pose_token"])
        global_from_ego = pose_to_matrix(lidar_pose["translation"], lidar_pose["rotation"])
        ego_from_global = np.linalg.inv(global_from_ego)

        images = []
        intrinsics = []
        extrinsics = []
        for camera in self.cameras:
            if camera not in sample["data"]:
                raise KeyError(f"sample {sample['token']} is missing {camera}")
            sd = self.nusc.get("sample_data", sample["data"][camera])
            calibrated = self.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            ego_pose = self.nusc.get("ego_pose", sd["ego_pose_token"])
            if calibrated["camera_intrinsic"] is None:
                raise ValueError(f"{camera} sample_data {sd['token']} has no camera_intrinsic")
            image, intrinsic = self._load_image(
                self.nusc.get_sample_data_path(sd["token"]),
                np.asarray(calibrated["camera_intrinsic"], dtype=np.float64),
            )
            ego_from_sensor = pose_to_matrix(calibrated["translation"], calibrated["rotation"])
            global_from_ego_cam = pose_to_matrix(ego_pose["translation"], ego_pose["rotation"])
            extrinsic = reference_ego_from_sensor(ego_from_sensor, global_from_ego_cam, global_from_ego)
            images.append(image)
            intrinsics.append(intrinsic.astype(np.float32))
            extrinsics.append(extrinsic.astype(np.float32))

        scene = self.nusc.get("scene", sample["scene_token"])
        location = self.nusc.get("log", scene["log_token"])["location"]
        vehicles = self._vehicle_polygons(sample, ego_from_global)
        exteriors, holes = self._drivable_polygons(location, global_from_ego[:3, 3], ego_from_global)
        target = rasterize_bev(vehicles, exteriors, holes, self.x_bound, self.y_bound)
        return {
            "images": torch.from_numpy(np.stack(images, axis=0)),
            "intrinsics": torch.from_numpy(np.stack(intrinsics, axis=0)),
            "extrinsics": torch.from_numpy(np.stack(extrinsics, axis=0)),
            "target": torch.from_numpy(target),
            "sample_token": sample["token"],
        }


def build_dataloader(cfg: dict, split: str, shuffle: bool, generator: torch.Generator | None = None) -> DataLoader:
    """DataLoader for one split. pin_memory is on only when CUDA is available."""
    data_cfg = cfg["data"]
    dataset = NuScenesBEVDataset(
        root=data_cfg["root"],
        version=data_cfg["version"],
        split=split,
        cameras=data_cfg["cameras"],
        image_size=tuple(data_cfg["image_size"]),
        x_bound=tuple(cfg["bev"]["x_bound"]),
        y_bound=tuple(cfg["bev"]["y_bound"]),
    )
    return DataLoader(
        dataset,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=shuffle,
        num_workers=int(data_cfg["num_workers"]),
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
