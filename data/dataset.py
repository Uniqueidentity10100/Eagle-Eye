"""nuScenes keyframes as six-camera inputs and a two-channel BEV target.

Each sample loads the six surround images, scales intrinsics to the training
resolution, and expresses every camera in the lidar keyframe ego via
sensor → ego → global. Vehicle boxes and map-expansion drivable polygons
are rasterized in that same ego frame. Missing metadata or maps raise
before any label is invented.

After load, each image is (3, H, W) float in [0, 1], RGB. Intrinsics are
3x3 pixels. Extrinsics returned to the model are 4x4 ego_from_camera in
the lidar keyframe ego. The camera chain is sensor → ego → global →
keyframe-ego, because each camera sample_data has its own ego pose.
Resize scales fx and cx with width and fy and cy with height. Targets are
(2, rows, cols) float, channel 0 vehicle, channel 1 drivable. Stored BEV
row increases with ego forward (+x) and column with ego left (+y). Cache
files live at {cache_dir}/{version}/{split}/{token}.npz, so mini and
trainval do not share a directory.
"""

from __future__ import annotations

from pathlib import Path

import logging

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.augment import augment_camera
from data.bev import rasterize_bev
from data.cache import assert_meta, belongs_to_shard, label_spec, load_target, save_target, write_meta
from data.geometry import (
    grid_size,
    pose_to_matrix,
    reference_ego_from_sensor,
    scale_intrinsic,
    transform_points,
)
from data.layout import CAMERAS, MAP_LOCATIONS, require_metadata
from data.targets import VEHICLE_CATEGORIES, annotation_kept

log = logging.getLogger(__name__)


def _polygon_parts(polygon) -> list:
    """Split a map geometry into simple polygons.

    ``NuScenesMap.extract_polygon`` can return a Polygon or a MultiPolygon.
    Rasterize fills one ring at a time, so a MultiPolygon is unpacked and
    any other geometry type is rejected rather than silently dropped.

    Args:
        polygon: shapely geometry. A drivable-area polygon from the map
            expansion, in global meters.

    Returns:
        list. One shapely Polygon, or the parts of a MultiPolygon.
    """
    if polygon.geom_type == "Polygon":
        return [polygon]
    if polygon.geom_type == "MultiPolygon":
        return list(polygon.geoms)
    raise TypeError(f"map polygon has geometry type {polygon.geom_type}")


class NuScenesBEVDataset(Dataset):
    """Keyframes with images, camera geometry, and vehicle/drivable targets.

    One index is one nuScenes sample (a keyframe). ``__getitem__`` returns
    stacked cameras, scaled intrinsics, keyframe-ego extrinsics, and the
    two-channel BEV target. Maps are opened lazily per location. When
    ``cache_dir`` is set, targets are read from
    ``{cache_dir}/{version}/{split}/{token}.npz`` and rasterized only on a
    miss.
    """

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
    ) -> None:
        """Open one nuScenes split and collect keyframe tokens.

        Cameras must be the full surround tuple or CAM_FRONT alone, matching
        the Phase 3 and Phase 2 configs. Mini split names are ``mini_train``
        and ``mini_val``; trainval uses ``train`` and ``val``. Map expansion
        JSON for every location in the split must already be on disk. When
        cache_dir, categories, and min_visibility are all set, the on-disk
        meta.json must match this label spec.

        Args:
            root: str. nuScenes dataroot.
            version: str. ``v1.0-mini`` or ``v1.0-trainval``.
            split: str. ``train`` or ``val``.
            cameras: tuple or list of str. ``CAMERAS`` or ``("CAM_FRONT",)``.
            image_size: tuple[int, int]. Training (height, width) in pixels.
            x_bound: tuple of float. (x_min, x_max, dx) meters. Default
                +/-50 m at 0.5 m, 200 rows.
            y_bound: tuple of float. (y_min, y_max, dy) meters. Default
                +/-50 m at 0.5 m, 200 columns.
            vehicle_categories: tuple of str, or None. Category prefixes
                kept in channel 0. None uses the targets-module default
                inside ``_spec`` and keeps every ``vehicle.*`` at filter
                time when the dataset itself stores None.
            min_visibility: int or None. Visibility floor 1..4. None keeps
                every level at filter time.
            cache_dir: str or None. Label cache root. None rasterizes every
                sample.
            max_samples: int or None. If set, keep only the first N tokens
                of this split.
            augment: dict or None. Train-time color jitter and crop config.
                Ignored unless ``split == "train"`` at getitem.

        Returns:
            None.
        """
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
        self._cache_miss_warned = False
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
        if self.cache_dir and self.vehicle_categories is not None and self.min_visibility is not None:
            assert_meta(self.cache_dir, self._spec())

    def _require_maps(self, locations: set[str]) -> None:
        """Raise if any split location is missing its map-expansion JSON.

        Drivable targets come from ``maps/expansion/<location>.json``. A
        missing file would otherwise surface later as an empty raster, so
        construction fails with the download hint instead.

        Args:
            locations: set[str]. Log locations present in this split.

        Returns:
            None. Raises FileNotFoundError listing every missing path.
        """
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
        """Number of keyframes in this split after ``max_samples`` truncation.

        Returns:
            int. Length of ``self.tokens``.
        """
        return len(self.tokens)

    def _map(self, location: str):
        """Return a cached NuScenesMap for one log location.

        Map objects are expensive to construct, so the first request for a
        location opens the expansion and later samples reuse it.

        Args:
            location: str. Map name, one of ``MAP_LOCATIONS``.

        Returns:
            NuScenesMap. The expansion API for that location.
        """
        if location not in self._maps:
            from nuscenes.map_expansion.map_api import NuScenesMap

            self._maps[location] = NuScenesMap(dataroot=self.root, map_name=location)
        return self._maps[location]

    def _load_image(self, path: str, intrinsic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Read one camera JPEG, resize it, and scale the intrinsic.

        OpenCV loads BGR. The network wants RGB, CHW, float in [0, 1].
        ``cv2.resize`` takes (width, height). The intrinsic is scaled from
        the source (H, W) to ``self.image_size`` so fx, cx follow width and
        fy, cy follow height.

        Args:
            path: str. Filesystem path of the camera image.
            intrinsic: np.ndarray. 3x3 pinhole matrix in pixels of the
                original image.

        Returns:
            tuple[np.ndarray, np.ndarray]. Image (3, H, W) float32 in
            [0, 1], RGB, and the scaled 3x3 intrinsic in pixels of that
            resized image.
        """
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"camera image missing: {path}")
        src_h, src_w = bgr.shape[:2]
        dst_h, dst_w = self.image_size
        # OpenCV resize size is (width, height), opposite of the (H, W) tuple.
        resized = cv2.resize(bgr, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        image = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
        scaled = scale_intrinsic(intrinsic, (src_h, src_w), (dst_h, dst_w))
        return image, scaled

    def _spec(self) -> dict:
        """Label spec for cache meta.json, filling dataset defaults.

        When categories were omitted, the spec records ``VEHICLE_CATEGORIES``.
        When min_visibility was omitted, the spec records 1. Cache writes
        refuse those omissions, so this fallback is for the in-memory spec
        helper.

        Returns:
            dict. Output of ``label_spec`` for this version, split, bounds,
            categories, and visibility floor.
        """
        categories = self.vehicle_categories if self.vehicle_categories is not None else VEHICLE_CATEGORIES
        visibility = 1 if self.min_visibility is None else self.min_visibility
        return label_spec(self.version, self.split, self.x_bound, self.y_bound, categories, visibility)

    def _vehicle_polygons(self, sample, ego_from_global: np.ndarray) -> list[np.ndarray]:
        """Bottom-face polygons of kept vehicles, in the keyframe ego.

        Each kept annotation is a nuScenes box in the global frame. The
        bottom four corners (devkit ``bottom_corners``, or the same indices
        ``[2, 3, 7, 6]`` on ``corners()``) are transformed global → ego and
        the z coordinate is dropped. Those (4, 2) rings, meters, are what
        rasterize fills on channel 0.

        Args:
            sample: dict. nuScenes sample record with ``anns``.
            ego_from_global: np.ndarray. (4, 4) keyframe ego from global.

        Returns:
            list[np.ndarray]. Each item is (4, 2) ego xy, meters.
        """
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
        """Drivable exteriors and holes near the ego, in the keyframe ego.

        The map query is a square in global xy whose half-side is the BEV
        diagonal plus 1 m, so a rotated ego window still sits inside the
        patch. Each polygon ring is lifted with z = 0 (maps are 2-D),
        transformed global → ego, and stored as xy meters. Exteriors and
        holes stay paired so rasterize can punch holes after filling.

        Args:
            location: str. Map-expansion location for this sample's log.
            ego_translation: np.ndarray. (3,) or longer global xyz of the
                keyframe ego, meters. Only x and y center the patch.
            ego_from_global: np.ndarray. (4, 4) keyframe ego from global.

        Returns:
            tuple[list[np.ndarray], list[list[np.ndarray]]]. Exteriors,
            each (N, 2) ego meters, and a parallel list of hole rings.
        """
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

    def compute_target(self, index: int) -> tuple[np.ndarray, str]:
        """Rasterize one sample. Returns the (2, H, W) target and the scene description.

        The keyframe ego is the LIDAR_TOP ego pose. Boxes and map polygons
        are transformed into that frame, then filled on the configured
        grid. Precompute calls this; training calls it only on a cache miss.

        Args:
            index: int. Sample index in ``self.tokens``.

        Returns:
            tuple[np.ndarray, str]. Target (2, rows, cols) float32, channel
            0 vehicle and channel 1 drivable, and the scene description
            string.
        """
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
        target = rasterize_bev(vehicles, exteriors, holes, self.x_bound, self.y_bound)
        return target, scene["description"]

    def write_cache(self, shard_index: int = 0, num_shards: int = 1) -> int:
        """Write this shard's targets. Returns the number of new files.

        A sample index belongs to ``shard_index`` when ``index % num_shards``
        matches. An npz that is already present with the right shape is left
        in place, so a timed-out array can be submitted again.

        Files land at ``{cache_dir}/{version}/{split}/{token}.npz``. Mini
        and trainval therefore occupy different directories. Categories and
        min_visibility must be explicit so meta.json records the same spec
        training will later assert.

        Args:
            shard_index: int. This array task's shard, default 0.
            num_shards: int. Number of shards sharing the split, default 1.

        Returns:
            int. Count of npz files written on this call, not counting
            samples that were already cached.
        """
        if not self.cache_dir:
            raise ValueError("cache_dir is not set")
        if self.vehicle_categories is None or self.min_visibility is None:
            raise ValueError("refusing to cache labels without an explicit category list and visibility floor")
        spec = self._spec()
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
        """Load a cached target, or None so the caller rasterizes.

        A hit with the wrong (2, rows, cols) shape means the cache was
        built for another grid and is refused. The first miss logs one
        warning; later misses stay quiet so a long epoch does not flood
        the log.

        Args:
            token: str. nuScenes sample token.

        Returns:
            np.ndarray or None. (2, rows, cols) float32 target, or None
            when cache_dir is unset or the npz is missing.
        """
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
        if target is None and not self._cache_miss_warned:
            log.warning(
                "BEV cache miss for %s under %s. Rasterizing on the fly. "
                "Run tools/precompute_labels.py so training is not map-bound.",
                token,
                self.cache_dir,
            )
            self._cache_miss_warned = True
        return target

    def __getitem__(self, index: int) -> dict:
        """Load one keyframe: cameras, geometry, and the BEV target.

        The reference ego is the LIDAR_TOP pose. Each camera image is
        resized to ``image_size`` and its intrinsic scaled. The extrinsic
        is 4x4 ego_from_camera after sensor → camera-ego → global →
        keyframe-ego. Train split may crop and jitter, which updates the
        intrinsic only. The target comes from the cache when present.

        Args:
            index: int. Sample index in ``0 .. len-1``.

        Returns:
            dict. ``images`` (Ncam, 3, H, W) float, ``intrinsics``
            (Ncam, 3, 3) pixels, ``extrinsics`` (Ncam, 4, 4)
            ego_from_camera in the lidar keyframe ego, ``target``
            (2, rows, cols) float32, ``sample_token``, and
            ``scene_description``.
        """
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
            # sensor → this camera's ego → global → lidar keyframe ego.
            extrinsic = reference_ego_from_sensor(ego_from_sensor, global_from_ego_cam, global_from_ego)
            image_t = torch.from_numpy(image)
            if self.split == "train":
                image_t, intrinsic = augment_camera(image_t, intrinsic, self.augment)
            images.append(image_t.numpy())
            intrinsics.append(np.asarray(intrinsic, dtype=np.float32))
            extrinsics.append(extrinsic.astype(np.float32))

        scene = self.nusc.get("scene", sample["scene_token"])
        cached = self._cached_target(sample["token"])
        if cached is None:
            location = self.nusc.get("log", scene["log_token"])["location"]
            vehicles = self._vehicle_polygons(sample, ego_from_global)
            exteriors, holes = self._drivable_polygons(location, global_from_ego[:3, 3], ego_from_global)
            target = rasterize_bev(vehicles, exteriors, holes, self.x_bound, self.y_bound)
        else:
            target = cached
        return {
            "images": torch.from_numpy(np.stack(images, axis=0)),
            "intrinsics": torch.from_numpy(np.stack(intrinsics, axis=0)),
            "extrinsics": torch.from_numpy(np.stack(extrinsics, axis=0)),
            "target": torch.from_numpy(np.asarray(target, dtype=np.float32)),
            "sample_token": sample["token"],
            "scene_description": scene["description"],
        }


def build_dataloader(cfg: dict, split: str, shuffle: bool, generator: torch.Generator | None = None) -> DataLoader:
    """DataLoader for one split. pin_memory is on only when CUDA is available.

    Builds ``NuScenesBEVDataset`` from the config's data, bev, labels, and
    (train-only) augment blocks. Batch size comes from ``train.batch_size``
    even for val. Worker processes stay alive across epochs when
    ``num_workers > 0``; those two kwargs are invalid for an in-process
    loader, so they are set only when workers are requested.

    Args:
        cfg: dict. Full run config with ``data``, ``bev``, ``train``, and
            optional ``labels`` and ``augment``.
        split: str. ``train`` or ``val``. Augment is attached only for
            train.
        shuffle: bool. Whether the loader shuffles sample order.
        generator: torch.Generator or None. Optional RNG for shuffle, so a
            resumed run can restore order.

    Returns:
        DataLoader. Yields batches of the dict from ``__getitem__``, with
        tensors stacked on a new batch axis.
    """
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
    )
    workers = int(data_cfg["num_workers"])
    loader_kwargs = {
        "batch_size": int(cfg["train"]["batch_size"]),
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "generator": generator,
    }
    # Persistent workers and a small prefetch keep the GPU fed after the
    # first batches. Both arguments are invalid when the loader is in-process.
    if workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **loader_kwargs)
