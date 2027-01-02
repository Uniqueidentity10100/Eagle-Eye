"""nuScenes keyframes as six-camera inputs and a two-channel BEV target.

Each sample loads the six surround images, scales intrinsics to the training
resolution, and expresses every camera in the lidar keyframe ego via
sensor → ego → global. Vehicle boxes and map-expansion drivable polygons
are rasterized in that same ego frame. Missing metadata or maps raise
before any label is invented.
"""

from __future__ import annotations

from pathlib import Path

import logging

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.augment import augment_camera
from data.bev import RASTER_ROUND, rasterize_bev
from data.cache import assert_meta, belongs_to_shard, label_spec, load_target, save_target, write_meta
from data.geometry import (
    grid_size,
    pose_to_matrix,
    reference_ego_from_sensor,
    scale_intrinsic,
    transform_points,
)
from data.layout import CAMERAS, MAP_LOCATIONS, require_metadata
from data.sample_index import SampleIndex, build_sample_index
from data.targets import VEHICLE_CATEGORIES, annotation_kept

log = logging.getLogger(__name__)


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
        vehicle_categories: tuple[str, ...] | None = None,
        min_visibility: int | None = None,
        cache_dir: str | None = None,
        max_samples: int | None = None,
        augment: dict | None = None,
        raster: str = RASTER_ROUND,
        require_cache: bool = False,
        jpeg_decode: str = "full",
    ) -> None:
        allowed = (CAMERAS, ("CAM_FRONT",))
        if tuple(cameras) not in allowed:
            raise ValueError(
                f"cameras must be {list(CAMERAS)} or ['CAM_FRONT'], got {list(cameras)}"
            )
        if version not in ("v1.0-mini", "v1.0-trainval"):
            raise ValueError(f"unsupported nuScenes version {version}")
        if split not in ("train", "val"):
            raise ValueError(f"split must be train or val, got {split}")
        self.root = str(root)
        self.version = version
        self.split = split
        self.cameras = tuple(cameras)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.x_bound = tuple(float(value) for value in x_bound)
        self.y_bound = tuple(float(value) for value in y_bound)
        self.vehicle_categories = None if vehicle_categories is None else tuple(vehicle_categories)
        self.min_visibility = None if min_visibility is None else int(min_visibility)
        self.cache_dir = cache_dir or None
        self.augment = augment
        self.raster = raster
        self.require_cache = bool(require_cache)
        if jpeg_decode not in ("full", "reduced"):
            raise ValueError(f"jpeg_decode must be full or reduced, got {jpeg_decode}")
        self.jpeg_decode = jpeg_decode
        self._cache_miss_warned = False
        if self.require_cache and not self.cache_dir:
            raise ValueError("require_cache needs labels.cache_dir")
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
            log_record = self.nusc.get("log", scene["log_token"])
            locations.add(log_record["location"])
        if max_samples is not None:
            if int(max_samples) < 1:
                raise ValueError("max_samples must be positive")
            self.tokens = self.tokens[: int(max_samples)]
        if not self.tokens:
            raise RuntimeError(f"no {version} samples in split {split_name} under {self.root}")
        unknown = sorted(locations - set(MAP_LOCATIONS))
        if unknown:
            raise RuntimeError(f"nuScenes log locations are not in the map expansion: {unknown}")
        self._require_maps(locations)
        self._maps: dict = {}
        # Built once in this process. Workers read the index and drop nusc.
        self.sample_index: SampleIndex = build_sample_index(
            self.nusc,
            self.tokens,
            self.cameras,
            self.cache_dir,
            self.version,
            self.split,
        )
        if self.cache_dir and self.vehicle_categories is not None and self.min_visibility is not None:
            assert_meta(self.cache_dir, self._spec())

    def release_devkit(self) -> None:
        """Drop the NuScenes tables. The compact index stays."""
        self.nusc = None
        self._maps = {}

    def __getstate__(self) -> dict:
        # Spawn pickles the dataset into each worker. Do not send NuScenes.
        state = self.__dict__.copy()
        state["nusc"] = None
        state["_maps"] = {}
        return state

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
        # Training keeps the full JPEG decode unless data.jpeg_decode is
        # "reduced": decode at half resolution, then resize to image_size.
        # Intrinsics still scale from the original sensor size.
        flag = cv2.IMREAD_REDUCED_COLOR_2 if self.jpeg_decode == "reduced" else cv2.IMREAD_COLOR
        bgr = cv2.imread(path, flag)
        if bgr is None:
            raise FileNotFoundError(f"camera image missing: {path}")
        decoded_h, decoded_w = bgr.shape[:2]
        src_h, src_w = decoded_h, decoded_w
        if self.jpeg_decode == "reduced":
            # Intrinsics scale from the original sensor size, not the half decode.
            src_h, src_w = decoded_h * 2, decoded_w * 2
        dst_h, dst_w = self.image_size
        resized = cv2.resize(bgr, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        image = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
        scaled = scale_intrinsic(intrinsic, (src_h, src_w), (dst_h, dst_w))
        return image, scaled

    def _spec(self) -> dict:
        categories = self.vehicle_categories if self.vehicle_categories is not None else VEHICLE_CATEGORIES
        visibility = 1 if self.min_visibility is None else self.min_visibility
        raster = None if self.raster == RASTER_ROUND else self.raster
        return label_spec(self.version, self.split, self.x_bound, self.y_bound, categories, visibility, raster=raster)

    def _vehicle_polygons(self, sample, ego_from_global: np.ndarray) -> list[np.ndarray]:
        polygons = []
        for ann_token in sample["anns"]:
            ann = self.nusc.get("sample_annotation", ann_token)
            if not annotation_kept(ann, self.vehicle_categories, self.min_visibility, self.nusc):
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
                    # The map expansion is a 2D polygon. Lifting it at global
                    # z = 0 is the nuScenes map convention. Ego pitch moves a
                    # point by about z * pitch: a 1 degree pitch at 50 m is
                    # under 1 m, and the recorded drivable labels already
                    # matched the ego-aligned map at IoU 0.88-0.91.
                    exterior = transform_points(
                        np.column_stack([exterior_xy, np.zeros(len(exterior_xy))]),
                        ego_from_global,
                    )[:, :2]
                    hole_xy = []
                    for interior in part.interiors:
                        coords = np.asarray(interior.coords, dtype=np.float64)[:, :2]
                        hole = transform_points(
                            # Same z = 0 map lift as the exterior. See the comment above.
                            np.column_stack([coords, np.zeros(len(coords))]),
                            ego_from_global,
                        )[:, :2]
                        hole_xy.append(hole)
                    exteriors.append(exterior)
                    holes.append(hole_xy)
        return exteriors, holes

    def compute_target(self, index: int) -> tuple[np.ndarray, str]:
        """Rasterize one sample. Returns the (2, H, W) target and the scene description."""
        sample = self.nusc.get("sample", self.tokens[index])
        if "LIDAR_TOP" not in sample["data"]:
            raise KeyError(f"sample {sample['token']} has no LIDAR_TOP keyframe")
        lidar_sd = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        lidar_pose = self.nusc.get("ego_pose", lidar_sd["ego_pose_token"])
        global_from_ego = pose_to_matrix(lidar_pose["translation"], lidar_pose["rotation"])
        ego_from_global = np.linalg.inv(global_from_ego)
        scene = self.nusc.get("scene", sample["scene_token"])
        location = self.nusc.get("log", scene["log_token"])["location"]
        vehicles = self._vehicle_polygons(sample, ego_from_global)
        exteriors, holes = self._drivable_polygons(location, global_from_ego[:3, 3], ego_from_global)
        target = rasterize_bev(vehicles, exteriors, holes, self.x_bound, self.y_bound, raster=self.raster)
        return target, scene["description"]

    def write_cache(self, shard_index: int = 0, num_shards: int = 1) -> int:
        """Write this shard's targets. Returns the number of new files.

        A sample index belongs to ``shard_index`` when ``index % num_shards``
        matches. An npz that is already present with the right shape is left
        in place, so a timed-out array can be submitted again.
        """
        if not self.cache_dir:
            raise ValueError("cache_dir is not set")
        if self.vehicle_categories is None or self.min_visibility is None:
            raise ValueError("refusing to cache labels without an explicit category list and visibility floor")
        spec = self._spec()
        # Write meta.json only when it is missing. A later shard compares
        # the existing spec and leaves the file untouched.
        write_meta(self.cache_dir, spec)
        from tqdm import tqdm

        chosen = [
            (index, token)
            for index, token in enumerate(self.tokens)
            if belongs_to_shard(index, shard_index, num_shards)
        ]
        expected = (2, *grid_size(self.x_bound, self.y_bound))
        written = 0
        skipped = 0
        for index, token in tqdm(chosen, desc=f"bev {self.split} shard {shard_index}/{num_shards}"):
            current = load_target(self.cache_dir, self.version, self.split, token)
            if current is not None:
                if tuple(current.shape) != expected:
                    raise RuntimeError(
                        f"cached target for {token} has shape {tuple(current.shape)}, expected {expected}. "
                        "The cache was built for a different grid. Delete it and rerun precompute."
                    )
                skipped += 1
                continue
            target, _description = self.compute_target(index)
            save_target(self.cache_dir, self.version, self.split, token, target)
            written += 1
        log.info(
            "wrote %d BEV targets under %s (%d already cached, shard %d/%d)",
            written,
            self.cache_dir,
            skipped,
            shard_index,
            num_shards,
        )
        return written

    def _cached_target(self, token: str) -> np.ndarray | None:
        if not self.cache_dir:
            return None
        target = load_target(self.cache_dir, self.version, self.split, token)
        if target is not None:
            expected = (2, *grid_size(self.x_bound, self.y_bound))
            if tuple(target.shape) != expected:
                raise RuntimeError(
                    f"cached target for {token} has shape {tuple(target.shape)}, expected {expected}. "
                    "The cache was built for a different grid. Rerun tools/precompute_labels.py."
                )
        if target is None and self.require_cache:
            raise RuntimeError(
                f"BEV cache miss for {token} under {self.cache_dir}. "
                "Refusing to rasterize on the fly."
            )
        if target is None and not self._cache_miss_warned:
            log.warning(
                "BEV cache miss for %s under %s. Rasterizing on the fly. "
                "Run tools/precompute_labels.py so training is not map-bound.",
                token,
                self.cache_dir,
            )
            self._cache_miss_warned = True
        return target

    def _assemble_sample(
        self,
        index: int,
        image_paths: list[str] | tuple[str, ...],
        raw_intrinsics: list[np.ndarray],
        extrinsics_in: list[np.ndarray],
        token: str,
        scene_description: str,
        location: str,
        lidar_global_from_ego: np.ndarray,
    ) -> dict:
        images = []
        intrinsics = []
        extrinsics = []
        for camera_index, _camera in enumerate(self.cameras):
            image, intrinsic = self._load_image(image_paths[camera_index], raw_intrinsics[camera_index])
            image_t = torch.from_numpy(image)
            if self.split == "train":
                image_t, intrinsic = augment_camera(image_t, intrinsic, self.augment)
            images.append(image_t.numpy())
            intrinsics.append(np.asarray(intrinsic, dtype=np.float32))
            extrinsics.append(np.asarray(extrinsics_in[camera_index], dtype=np.float32))

        cached = self._cached_target(token)
        if cached is None:
            if self.nusc is None:
                raise RuntimeError(
                    f"BEV cache miss for {token} and this process has no NuScenes object. "
                    "Workers read the compact index only. Build the label cache before training."
                )
            sample = self.nusc.get("sample", token)
            ego_from_global = np.linalg.inv(lidar_global_from_ego)
            vehicles = self._vehicle_polygons(sample, ego_from_global)
            exteriors, holes = self._drivable_polygons(location, lidar_global_from_ego[:3, 3], ego_from_global)
            target = rasterize_bev(vehicles, exteriors, holes, self.x_bound, self.y_bound, raster=self.raster)
        else:
            target = cached
        return {
            "images": torch.from_numpy(np.stack(images, axis=0)),
            "intrinsics": torch.from_numpy(np.stack(intrinsics, axis=0)),
            "extrinsics": torch.from_numpy(np.stack(extrinsics, axis=0)),
            "target": torch.from_numpy(np.asarray(target, dtype=np.float32)),
            "sample_token": token,
            "scene_description": scene_description,
        }

    def getitem_from_devkit(self, index: int) -> dict:
        """Reference sample from the NuScenes tables. Training uses the compact index."""
        if self.nusc is None:
            raise RuntimeError("getitem_from_devkit needs the NuScenes object in this process")
        if index < 0 or index >= len(self.tokens):
            raise IndexError(f"sample index {index} outside 0..{len(self.tokens) - 1}")
        sample = self.nusc.get("sample", self.tokens[index])
        if "LIDAR_TOP" not in sample["data"]:
            raise KeyError(f"sample {sample['token']} has no LIDAR_TOP keyframe")
        lidar_sd = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        lidar_pose = self.nusc.get("ego_pose", lidar_sd["ego_pose_token"])
        global_from_ego = pose_to_matrix(lidar_pose["translation"], lidar_pose["rotation"])
        image_paths = []
        raw_intrinsics = []
        extrinsics = []
        for camera in self.cameras:
            if camera not in sample["data"]:
                raise KeyError(f"sample {sample['token']} is missing {camera}")
            sd = self.nusc.get("sample_data", sample["data"][camera])
            calibrated = self.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            ego_pose = self.nusc.get("ego_pose", sd["ego_pose_token"])
            if calibrated["camera_intrinsic"] is None:
                raise ValueError(f"{camera} sample_data {sd['token']} has no camera_intrinsic")
            image_paths.append(self.nusc.get_sample_data_path(sd["token"]))
            raw_intrinsics.append(np.asarray(calibrated["camera_intrinsic"], dtype=np.float64))
            ego_from_sensor = pose_to_matrix(calibrated["translation"], calibrated["rotation"])
            global_from_ego_cam = pose_to_matrix(ego_pose["translation"], ego_pose["rotation"])
            extrinsics.append(reference_ego_from_sensor(ego_from_sensor, global_from_ego_cam, global_from_ego))
        scene = self.nusc.get("scene", sample["scene_token"])
        location = self.nusc.get("log", scene["log_token"])["location"]
        return self._assemble_sample(
            index,
            image_paths,
            raw_intrinsics,
            extrinsics,
            sample["token"],
            scene["description"],
            location,
            global_from_ego,
        )

    def __getitem__(self, index: int) -> dict:
        if index < 0 or index >= len(self.tokens):
            raise IndexError(f"sample index {index} outside 0..{len(self.tokens) - 1}")
        record = self.sample_index
        raw_intrinsics = [record.camera_intrinsics[index, camera_index] for camera_index in range(len(self.cameras))]
        extrinsics = [record.extrinsic(index, camera_index) for camera_index in range(len(self.cameras))]
        return self._assemble_sample(
            index,
            record.image_paths[index],
            raw_intrinsics,
            extrinsics,
            record.tokens[index],
            record.scene_descriptions[index],
            record.locations[index],
            record.lidar_global_from_ego[index],
        )


def release_worker_devkit(_worker_id: int) -> None:
    """Drop NuScenes in a forked worker. The compact index is enough to load."""
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    release = getattr(info.dataset, "release_devkit", None)
    if callable(release):
        release()


def build_dataloader(cfg: dict, split: str, shuffle: bool, generator: torch.Generator | None = None) -> DataLoader:
    """DataLoader for one split. pin_memory is on only when CUDA is available."""
    data_cfg = cfg["data"]
    labels = cfg.get("labels") or {}
    categories = labels.get("categories")
    dataset = NuScenesBEVDataset(
        root=data_cfg["root"],
        version=data_cfg["version"],
        split=split,
        cameras=data_cfg["cameras"],
        image_size=tuple(data_cfg["image_size"]),
        x_bound=tuple(cfg["bev"]["x_bound"]),
        y_bound=tuple(cfg["bev"]["y_bound"]),
        vehicle_categories=tuple(categories) if categories else None,
        min_visibility=labels.get("min_visibility"),
        cache_dir=labels.get("cache_dir"),
        max_samples=data_cfg.get("max_samples"),
        augment=cfg.get("augment") if split == "train" else None,
        raster=str(labels.get("raster") or RASTER_ROUND),
        require_cache=bool(labels.get("require_cache") or (cfg.get("eval") or {}).get("require_complete_cache")),
        jpeg_decode=str(data_cfg.get("jpeg_decode") or "full"),
    )
    workers = int(data_cfg["num_workers"])
    pin_memory = data_cfg["pin_memory"] if "pin_memory" in data_cfg else torch.cuda.is_available()
    loader_kwargs = {
        "batch_size": int(cfg["train"]["batch_size"]),
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": bool(pin_memory),
        "generator": generator,
    }
    # Persistent workers and a small prefetch keep the GPU fed after the
    # first batches. Both arguments are invalid when the loader is in-process.
    if workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
        loader_kwargs["worker_init_fn"] = release_worker_devkit
    return DataLoader(dataset, **loader_kwargs)
