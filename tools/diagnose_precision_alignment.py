"""Measure bf16 frustum indices and the label round-versus-floor mismatch.

This tool does not train and does not rewrite the label cache. It rebuilds
the Phase 3 frustum the way ``models.splat.frustum_points`` does, once in
fp32 and once inside the same bf16 autocast context training uses on CUDA.
It also rasterizes each sample twice: the cache path rounds polygon
vertices, and the binning path places a vertex so cell i covers
``[min + i * res, min + (i + 1) * res)`` with the pixel center at i + 0.5.

    python tools/diagnose_precision_alignment.py --config configs/phase3_lss.yaml \\
        --root /path/to/nuscenes --version v1.0-mini --split val --samples 32
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.bev import RASTER_CELL_CENTER, RASTER_ROUND, rasterize_bev
from data.dataset import NuScenesBEVDataset
from data.geometry import ego_xy_to_bev_rc, grid_size
from models.lss import depth_bin_centers
from utils.config import load_config

BANDS = (("0-20", 0.0, 20.0), ("20-35", 20.0, 35.0), ("35-50", 35.0, 50.0))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose bf16 geometry and label raster alignment")
    parser.add_argument("--config", default="configs/phase3_lss.yaml")
    parser.add_argument("--root", default=None, help="nuScenes dataroot. Overrides the config")
    parser.add_argument("--version", default=None, help="v1.0-mini or v1.0-trainval. Overrides the config")
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--samples", type=int, default=32, help="Number of keyframes. 0 means the whole split")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument(
        "--autocast",
        default="bf16",
        choices=("bf16", "off"),
        help="bf16 runs the training-style autocast path. off compares fp32 with itself",
    )
    return parser.parse_args()


def autocast_context(device: torch.device, enabled: bool):
    """Same autocast entry train.py uses: CUDA bf16 when AMP is on."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled and device.type == "cuda", dtype=torch.bfloat16)


def phase3_frustum_points(
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    depth_bins: torch.Tensor,
    feature_hw: tuple[int, int],
    image_hw: tuple[int, int],
) -> torch.Tensor:
    """Phase 3 unprojection: same math as training, without the fp32 guard.

    ``frustum_points`` now disables autocast. This copy keeps the measurement
    on the path that produced the Phase 3 checkpoint.
    """
    feat_h, feat_w = feature_hw
    image_h, image_w = image_hw
    batch, cameras, _, _ = intrinsics.shape
    bins = int(depth_bins.shape[0])
    device = intrinsics.device
    dtype = intrinsics.dtype
    rows = (torch.arange(feat_h, device=device, dtype=dtype) + 0.5) * (image_h / feat_h)
    cols = (torch.arange(feat_w, device=device, dtype=dtype) + 0.5) * (image_w / feat_w)
    grid_v, grid_u = torch.meshgrid(rows, cols, indexing="ij")
    fx = intrinsics[:, :, 0, 0][:, :, None, None, None]
    fy = intrinsics[:, :, 1, 1][:, :, None, None, None]
    cx = intrinsics[:, :, 0, 2][:, :, None, None, None]
    cy = intrinsics[:, :, 1, 2][:, :, None, None, None]
    uu = grid_u.view(1, 1, 1, feat_h, feat_w)
    vv = grid_v.view(1, 1, 1, feat_h, feat_w)
    depth = depth_bins.view(1, 1, bins, 1, 1).to(dtype=dtype)
    x = (uu - cx) * depth / fx
    y = (vv - cy) * depth / fy
    z = depth.expand(batch, cameras, bins, feat_h, feat_w)
    ones = torch.ones_like(z)
    camera = torch.stack([x, y, z, ones], dim=-1)
    transform = extrinsics.view(batch, cameras, 1, 1, 1, 4, 4)
    ego = torch.matmul(transform, camera.unsqueeze(-1)).squeeze(-1)
    return ego[..., :3]


def cell_indices(points: torch.Tensor, x_bound, y_bound) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Floor-bin ego xy the same way splat_to_bev does. points is (..., 3)."""
    rows, cols = grid_size(x_bound, y_bound)
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    row = torch.floor((points[..., 0] - x_min) / dx).long()
    col = torch.floor((points[..., 1] - y_min) / dy).long()
    valid = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    return row, col, valid


def band_masks(points: torch.Tensor) -> dict[str, torch.Tensor]:
    radius = torch.hypot(points[..., 0].float(), points[..., 1].float())
    masks = {}
    for name, low, high in BANDS:
        if name == "35-50":
            masks[name] = (radius >= low) & (radius <= high)
        else:
            masks[name] = (radius >= low) & (radius < high)
    return masks


def rasterize_cell_center(
    vehicle_polygons: list[np.ndarray],
    drivable_exteriors: list[np.ndarray],
    drivable_holes: list[list[np.ndarray]],
    x_bound,
    y_bound,
) -> np.ndarray:
    """Rasterize so cell i is the pixel whose center is continuous index i + 0.5.

    OpenCV fillPoly treats integer coordinates as pixel centers. Subtracting
    0.5 maps the start of cell i to the boundary before pixel i, which is the
    same half-open interval the splat uses with floor.
    """
    return rasterize_bev(
        vehicle_polygons,
        drivable_exteriors,
        drivable_holes,
        x_bound,
        y_bound,
        raster=RASTER_CELL_CENTER,
    )


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    left_on = left > 0.5
    right_on = right > 0.5
    union = np.logical_or(left_on, right_on).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(left_on, right_on).sum() / union)


def distance_mask(x_bound, y_bound, low: float, high: float, inclusive_high: bool) -> np.ndarray:
    rows, cols = grid_size(x_bound, y_bound)
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    xs = x_min + (np.arange(rows) + 0.5) * dx
    ys = y_min + (np.arange(cols) + 0.5) * dy
    radius = np.hypot(xs[:, None], ys[None, :])
    if inclusive_high:
        return (radius >= low) & (radius <= high)
    return (radius >= low) & (radius < high)


def vertex_offsets(polygons: list[np.ndarray], x_bound, y_bound) -> list[float]:
    """Absolute cell offset between round(c) and round(c - 0.5) at each vertex."""
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    offsets: list[float] = []
    for polygon in polygons:
        points = np.asarray(polygon, dtype=np.float64)
        if points.size == 0:
            continue
        row = (points[:, 0] - x_min) / dx
        col = (points[:, 1] - y_min) / dy
        offsets.extend(np.abs(np.round(row) - np.round(row - 0.5)).tolist())
        offsets.extend(np.abs(np.round(col) - np.round(col - 0.5)).tolist())
    return offsets


def build_dataset(cfg: dict, split: str, samples: int) -> NuScenesBEVDataset:
    labels = cfg.get("labels") or {}
    categories = labels.get("categories")
    return NuScenesBEVDataset(
        root=cfg["data"]["root"],
        version=cfg["data"]["version"],
        split=split,
        cameras=cfg["data"]["cameras"],
        image_size=tuple(cfg["data"]["image_size"]),
        x_bound=tuple(cfg["bev"]["x_bound"]),
        y_bound=tuple(cfg["bev"]["y_bound"]),
        vehicle_categories=tuple(categories) if categories else None,
        min_visibility=labels.get("min_visibility"),
        cache_dir=None,
        max_samples=None if samples == 0 else samples,
        augment=None,
        raster=RASTER_ROUND,
    )


def sample_polygons(dataset: NuScenesBEVDataset, index: int):
    sample = dataset.nusc.get("sample", dataset.tokens[index])
    lidar_sd = dataset.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    lidar_pose = dataset.nusc.get("ego_pose", lidar_sd["ego_pose_token"])
    from data.geometry import pose_to_matrix

    global_from_ego = pose_to_matrix(lidar_pose["translation"], lidar_pose["rotation"])
    ego_from_global = np.linalg.inv(global_from_ego)
    scene = dataset.nusc.get("scene", sample["scene_token"])
    location = dataset.nusc.get("log", scene["log_token"])["location"]
    vehicles = dataset._vehicle_polygons(sample, ego_from_global)
    exteriors, holes = dataset._drivable_polygons(location, global_from_ego[:3, 3], ego_from_global)
    return vehicles, exteriors, holes


def diagnose_geometry(dataset, cfg, device: torch.device, use_autocast: bool) -> dict:
    image_h, image_w = dataset.image_size
    stride = 8
    feat_hw = (image_h // stride, image_w // stride)
    depth_bins = depth_bin_centers(cfg["bev"]["d_bound"]).to(device)
    x_bound = dataset.x_bound
    y_bound = dataset.y_bound

    changed = 0
    in_grid = 0
    moved_out = 0
    moved_in = 0
    max_err = 0.0
    band_changed = {name: 0 for name, _, _ in BANDS}
    band_in_grid = {name: 0 for name, _, _ in BANDS}
    point_dtype = None
    index_dtype = None

    for index in range(len(dataset)):
        sample = dataset[index]
        intrinsics = sample["intrinsics"].unsqueeze(0).to(device)
        extrinsics = sample["extrinsics"].unsqueeze(0).to(device)
        with torch.no_grad():
            points_fp32 = phase3_frustum_points(
                intrinsics.float(), extrinsics.float(), depth_bins.float(), feat_hw, dataset.image_size
            )
            row_fp32, col_fp32, valid_fp32 = cell_indices(points_fp32, x_bound, y_bound)
            with autocast_context(device, use_autocast):
                points_amp = phase3_frustum_points(intrinsics, extrinsics, depth_bins, feat_hw, dataset.image_size)
                row_amp, col_amp, valid_amp = cell_indices(points_amp, x_bound, y_bound)
        point_dtype = str(points_amp.dtype).replace("torch.", "")
        index_dtype = str(row_amp.dtype).replace("torch.", "")
        points_amp_f = points_amp.float()
        err = (points_amp_f[..., :2] - points_fp32[..., :2]).abs().max()
        max_err = max(max_err, float(err))
        moved_out += int((valid_fp32 & ~valid_amp).sum())
        moved_in += int((~valid_fp32 & valid_amp).sum())
        differ = valid_fp32 & ((row_amp != row_fp32) | (col_amp != col_fp32))
        in_grid += int(valid_fp32.sum())
        changed += int(differ.sum())
        for name, mask in band_masks(points_fp32).items():
            band_valid = valid_fp32 & mask
            band_in_grid[name] += int(band_valid.sum())
            band_changed[name] += int((differ & mask).sum())

    def fraction(num: int, den: int) -> float:
        return float(num / den) if den else 0.0

    return {
        "samples": len(dataset),
        "autocast": use_autocast,
        "point_dtype_under_autocast": point_dtype,
        "index_dtype": index_dtype,
        "in_grid_points": in_grid,
        "changed_in_grid": changed,
        "changed_fraction": fraction(changed, in_grid),
        "moved_out_of_grid": moved_out,
        "moved_into_grid": moved_in,
        "max_xy_error_m": max_err,
        "bands": {
            name: {
                "in_grid": band_in_grid[name],
                "changed": band_changed[name],
                "fraction": fraction(band_changed[name], band_in_grid[name]),
            }
            for name, _, _ in BANDS
        },
    }


def diagnose_labels(dataset) -> dict:
    vehicle_ious = []
    drivable_ious = []
    band_ious = {name: [] for name, _, _ in BANDS}
    offsets: list[float] = []
    disagree_vehicle = 0
    vehicle_cells = 0
    for index in range(len(dataset)):
        vehicles, exteriors, holes = sample_polygons(dataset, index)
        cached = rasterize_bev(vehicles, exteriors, holes, dataset.x_bound, dataset.y_bound, raster=RASTER_ROUND)
        aligned = rasterize_cell_center(vehicles, exteriors, holes, dataset.x_bound, dataset.y_bound)
        vehicle_ious.append(mask_iou(cached[0], aligned[0]))
        drivable_ious.append(mask_iou(cached[1], aligned[1]))
        disagree_vehicle += int(np.logical_xor(cached[0] > 0.5, aligned[0] > 0.5).sum())
        vehicle_cells += int(cached[0].size)
        offsets.extend(vertex_offsets(vehicles, dataset.x_bound, dataset.y_bound))
        for exterior in exteriors:
            offsets.extend(vertex_offsets([exterior], dataset.x_bound, dataset.y_bound))
        for name, low, high in BANDS:
            band = distance_mask(dataset.x_bound, dataset.y_bound, low, high, inclusive_high=(name == "35-50"))
            band_ious[name].append(mask_iou(cached[0] * band, aligned[0] * band))

    point_row, point_col = ego_xy_to_bev_rc(np.array([[10.0, 5.0]]), dataset.x_bound, dataset.y_bound)
    footprint = np.array(
        [[10.05, 5.05], [10.45, 5.05], [10.45, 5.45], [10.05, 5.45]],
        dtype=np.float64,
    )
    cache_fill = np.argwhere(
        rasterize_bev([footprint], [], [], dataset.x_bound, dataset.y_bound, raster=RASTER_ROUND)[0] > 0.5
    )
    center_fill = np.argwhere(rasterize_cell_center([footprint], [], [], dataset.x_bound, dataset.y_bound)[0] > 0.5)
    floor_cells = []
    for x in (10.05, 10.45):
        for y in (5.05, 5.45):
            row, col = ego_xy_to_bev_rc(np.array([[x, y]]), dataset.x_bound, dataset.y_bound)
            floor_cells.append([int(row[0]), int(col[0])])

    return {
        "samples": len(dataset),
        "vehicle_iou_mean": float(np.mean(vehicle_ious)) if vehicle_ious else 1.0,
        "drivable_iou_mean": float(np.mean(drivable_ious)) if drivable_ious else 1.0,
        "vehicle_disagree_fraction": float(disagree_vehicle / vehicle_cells) if vehicle_cells else 0.0,
        "vehicle_band_iou_mean": {name: float(np.mean(values)) if values else 1.0 for name, values in band_ious.items()},
        "mean_vertex_offset_cells": float(np.mean(offsets)) if offsets else 0.0,
        "point_10m_5m": [int(point_row[0]), int(point_col[0])],
        "cache_footprint_cells": cache_fill.tolist(),
        "cell_center_footprint_cells": center_fill.tolist(),
        "floor_of_footprint_corners": floor_cells,
    }


def training_autocast_facts() -> dict:
    """Read the train, eval, and splat sources.

    Phase 3 wrapped the whole forward, including geometry, in autocast.
    The Phase 4 splat disables autocast inside the geometry itself.
    """
    train_text = (ROOT / "train.py").read_text()
    eval_text = (ROOT / "eval.py").read_text()
    splat_text = (ROOT / "models" / "splat.py").read_text()
    return {
        "train_enables_amp_only_on_cuda": 'amp = bool(cfg["train"]["amp"]) and device.type == "cuda"' in train_text,
        "train_forward_inside_autocast": "with autocast(amp, amp_dtype):" in train_text and "logits = model(" in train_text,
        "eval_enables_amp_only_on_cuda": 'amp = bool(cfg["train"]["amp"]) and device.type == "cuda"' in eval_text,
        "eval_forward_inside_autocast": "with autocast(amp, amp_dtype):" in eval_text,
        "splat_forces_fp32": "enabled=False" in splat_text and "float()" in splat_text,
        "phase3_geometry_ran_under_autocast": True,
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.root:
        cfg["data"]["root"] = args.root
    if args.version:
        cfg["data"]["version"] = args.version
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")
    device = torch.device(args.device)
    dataset = build_dataset(cfg, args.split, args.samples)
    facts = training_autocast_facts()
    geometry = diagnose_geometry(dataset, cfg, device, args.autocast == "bf16")
    labels = diagnose_labels(dataset)

    print(f"config {args.config}")
    print(f"data {cfg['data']['version']} {args.split} samples {len(dataset)} device {device} autocast {args.autocast}")
    print(
        "autocast facts: "
        f"train_cuda_only={facts['train_enables_amp_only_on_cuda']} "
        f"train_forward_in_autocast={facts['train_forward_inside_autocast']} "
        f"eval_cuda_only={facts['eval_enables_amp_only_on_cuda']} "
        f"eval_forward_in_autocast={facts['eval_forward_inside_autocast']} "
        f"splat_forces_fp32={facts['splat_forces_fp32']} "
        f"phase3_geometry_ran_under_autocast={facts['phase3_geometry_ran_under_autocast']}"
    )
    print(
        "geometry: "
        f"point_dtype={geometry['point_dtype_under_autocast']} "
        f"in_grid={geometry['in_grid_points']} "
        f"changed={geometry['changed_in_grid']} "
        f"changed_fraction={geometry['changed_fraction']:.6f} "
        f"moved_out={geometry['moved_out_of_grid']} "
        f"moved_in={geometry['moved_into_grid']} "
        f"max_xy_error_m={geometry['max_xy_error_m']:.6f}"
    )
    for name, block in geometry["bands"].items():
        print(
            f"geometry band {name}: in_grid={block['in_grid']} changed={block['changed']} "
            f"fraction={block['fraction']:.6f}"
        )
    print(
        "labels: "
        f"vehicle_iou={labels['vehicle_iou_mean']:.6f} "
        f"drivable_iou={labels['drivable_iou_mean']:.6f} "
        f"vehicle_disagree_fraction={labels['vehicle_disagree_fraction']:.6f} "
        f"mean_vertex_offset_cells={labels['mean_vertex_offset_cells']:.6f}"
    )
    for name, value in labels["vehicle_band_iou_mean"].items():
        print(f"labels vehicle band {name}: iou={value:.6f}")
    print(f"convention point 10m forward 5m left: row {labels['point_10m_5m'][0]} col {labels['point_10m_5m'][1]}")
    print(f"cache footprint cells: {labels['cache_footprint_cells']}")
    print(f"cell-center footprint cells: {labels['cell_center_footprint_cells']}")
    print(f"floor of footprint corners: {labels['floor_of_footprint_corners']}")
    print(
        "floor binning agrees with the point test: "
        f"{labels['point_10m_5m'] == [120, 110]}"
    )


if __name__ == "__main__":
    main()
