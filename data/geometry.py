"""Rigid transforms between the nuScenes sensor, ego, and global frames.

Camera frames follow OpenCV: x right, y down, z forward. The ego frame is
x forward, y left, z up. Global is the map frame for that log, in meters.
A 4x4 matrix maps homogeneous points as p_dst = T_dst_from_src @ p_src.
compose_sensor_to_global is global_from_ego @ ego_from_sensor.
"""

from __future__ import annotations

import numpy as np

def quat_wxyz_to_rotmat(quaternion: np.ndarray) -> np.ndarray:
    """Rotation matrix for a nuScenes quaternion stored as (w, x, y, z)."""
    q = np.asarray(quaternion, dtype=np.float64).reshape(4)
    norm = np.linalg.norm(q)
    if norm == 0.0:
        raise ValueError("quaternion has zero norm")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose_to_matrix(translation, rotation_wxyz) -> np.ndarray:
    """4x4 pose from a nuScenes translation and (w, x, y, z) quaternion."""
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = quat_wxyz_to_rotmat(np.asarray(rotation_wxyz, dtype=np.float64))
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return matrix


def compose_sensor_to_global(ego_from_sensor: np.ndarray, global_from_ego: np.ndarray) -> np.ndarray:
    """Compose sensor → ego → global. Both inputs are 4x4."""
    sensor = np.asarray(ego_from_sensor, dtype=np.float64)
    ego = np.asarray(global_from_ego, dtype=np.float64)
    if sensor.shape != (4, 4) or ego.shape != (4, 4):
        raise ValueError(
            f"expected 4x4 ego_from_sensor and global_from_ego, got {sensor.shape} and {ego.shape}"
        )
    return ego @ sensor


def reference_ego_from_sensor(
    ego_from_sensor: np.ndarray,
    global_from_ego_sensor: np.ndarray,
    global_from_ego_reference: np.ndarray,
) -> np.ndarray:
    """Map a sensor into the keyframe ego used for the BEV target.

    Each camera has its own ego pose. The chain goes sensor → that ego →
    global, then global → the lidar keyframe ego, so splat and targets share
    one frame.
    """
    global_from_sensor = compose_sensor_to_global(ego_from_sensor, global_from_ego_sensor)
    reference_from_global = np.linalg.inv(np.asarray(global_from_ego_reference, dtype=np.float64))
    return reference_from_global @ global_from_sensor


def transform_points(points_xyz: np.ndarray, transform_4x4: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to points with shape (N, 3)."""
    points = np.asarray(points_xyz, dtype=np.float64)
    transform = np.asarray(transform_4x4, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    if transform.shape != (4, 4):
        raise ValueError(f"transform must be 4x4, got {transform.shape}")
    ones = np.ones((points.shape[0], 1), dtype=np.float64)
    homogeneous = np.concatenate([points, ones], axis=1)
    return (transform @ homogeneous.T).T[:, :3]


def grid_size(x_bound, y_bound) -> tuple[int, int]:
    """Number of BEV rows and columns for (min, max, cell_size) bounds."""
    x_min, x_max, dx = (float(value) for value in x_bound)
    y_min, y_max, dy = (float(value) for value in y_bound)
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError("BEV cell size must be positive")
    nx = int(round((x_max - x_min) / dx))
    ny = int(round((y_max - y_min) / dy))
    if nx <= 0 or ny <= 0:
        raise ValueError(f"BEV bounds produce a non-positive grid {(nx, ny)}")
    if abs((x_max - x_min) - nx * dx) > 1e-6 or abs((y_max - y_min) - ny * dy) > 1e-6:
        raise ValueError(f"BEV bounds {x_bound} {y_bound} are not an integer number of cells")
    return nx, ny


def ego_xy_to_bev_rc(xy: np.ndarray, x_bound, y_bound) -> tuple[np.ndarray, np.ndarray]:
    """Bin ego-frame (x forward, y left) points into BEV row and column.

    Row increases with +x and column increases with +y. Bin i covers
    [min + i * size, min + (i + 1) * size). Callers mask indices that fall
    outside [0, n).
    """
    points = np.asarray(xy, dtype=np.float64)
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    row = np.floor((points[..., 0] - x_min) / dx)
    col = np.floor((points[..., 1] - y_min) / dy)
    return row, col


def scale_intrinsic(intrinsic: np.ndarray, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> np.ndarray:
    """Scale a 3x3 pinhole intrinsic from src (H, W) to dst (H, W)."""
    matrix = np.array(intrinsic, dtype=np.float64, copy=True)
    if matrix.shape != (3, 3):
        raise ValueError(f"intrinsic must be 3x3, got {matrix.shape}")
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    if src_h <= 0 or src_w <= 0:
        raise ValueError(f"source image size must be positive, got {src_hw}")
    matrix[0, 0] *= dst_w / src_w
    matrix[0, 2] *= dst_w / src_w
    matrix[1, 1] *= dst_h / src_h
    matrix[1, 2] *= dst_h / src_h
    return matrix


def project_lidar_to_image(
    points_lidar: np.ndarray,
    global_from_lidar: np.ndarray,
    global_from_camera: np.ndarray,
    intrinsic: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project lidar-frame points into one camera.

    Both 4x4 matrices come from compose_sensor_to_global, each with that
    sensor's own ego pose. Returns pixel coordinates (N, 2), camera-frame
    depth (N,), and a mask of points in front of the camera. Pixels are NaN
    where the mask is false.
    """
    points = np.asarray(points_lidar, dtype=np.float64)
    matrix = np.asarray(intrinsic, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"intrinsic must be 3x3, got {matrix.shape}")
    camera_from_global = np.linalg.inv(np.asarray(global_from_camera, dtype=np.float64))
    points_camera = transform_points(transform_points(points, global_from_lidar), camera_from_global)
    depth = points_camera[:, 2]
    projected = points_camera @ matrix.T
    uv = np.full((points_camera.shape[0], 2), np.nan, dtype=np.float64)
    in_front = depth > 0.1
    uv[in_front] = projected[in_front, :2] / depth[in_front, None]
    return uv, depth, in_front
