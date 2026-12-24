"""Rigid transforms between the nuScenes sensor, ego, and global frames.

Camera frames follow OpenCV: x right, y down, z forward. The ego frame is
x forward, y left, z up. Global is the map frame for that log, in meters.
A 4x4 matrix maps homogeneous points as p_dst = T_dst_from_src @ p_src.
compose_sensor_to_global is global_from_ego @ ego_from_sensor.

nuScenes stores rotations as quaternions in (w, x, y, z) order. The camera
chain used for BEV is sensor → ego → global → keyframe-ego, because each
camera sample has its own ego pose and the target is rasterized in the
lidar keyframe ego. Intrinsics are 3x3 pixels. After a resize, fx and cx
scale with width and fy and cy scale with height. Stored BEV row increases
with ego forward (+x) and column with ego left (+y): 10 m forward, 5 m
left is row 120, column 110 on the +/-50 m, 0.5 m grid.
"""

from __future__ import annotations

import numpy as np

def quat_wxyz_to_rotmat(quaternion: np.ndarray) -> np.ndarray:
    """Rotation matrix for a nuScenes quaternion stored as (w, x, y, z).

    nuScenes writes the scalar part first. The quaternion is normalized
    before the conversion so a slightly un-normalized record still yields
    a proper rotation. The 3x3 result maps a column vector in the source
    frame into the destination frame of that pose.

    Args:
        quaternion: np.ndarray. Length-4 quaternion (w, x, y, z). Need not
            be unit length; a zero norm is rejected.

    Returns:
        np.ndarray. (3, 3) rotation matrix, float64.
    """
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
    """4x4 pose from a nuScenes translation and (w, x, y, z) quaternion.

    Builds the rigid transform that maps source-frame points into the
    parent frame of that record: calibrated_sensor gives ego_from_sensor,
    ego_pose gives global_from_ego. Translation is meters.

    Args:
        translation: sequence of float. Length-3 xyz translation, meters.
        rotation_wxyz: sequence of float. Length-4 quaternion (w, x, y, z).

    Returns:
        np.ndarray. (4, 4) homogeneous transform, float64. Rotation in the
        upper 3x3, translation in the last column.
    """
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = quat_wxyz_to_rotmat(np.asarray(rotation_wxyz, dtype=np.float64))
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return matrix


def compose_sensor_to_global(ego_from_sensor: np.ndarray, global_from_ego: np.ndarray) -> np.ndarray:
    """Compose sensor → ego → global. Both inputs are 4x4.

    The product is ``global_from_ego @ ego_from_sensor``, so a sensor-frame
    point lands in the log's global map frame. Lidar projection uses this
    once per sensor, each with that sample_data's own ego pose.

    Args:
        ego_from_sensor: np.ndarray. (4, 4) transform from the sensor frame
            into the ego frame at that sample_data timestamp.
        global_from_ego: np.ndarray. (4, 4) transform from that ego frame
            into the global map frame.

    Returns:
        np.ndarray. (4, 4) global_from_sensor, float64.
    """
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
    one frame. The returned matrix is 4x4 ego_from_camera in that keyframe
    ego, which is what the model stores as the extrinsic.

    Args:
        ego_from_sensor: np.ndarray. (4, 4) camera (or lidar) to the ego
            pose of that sample_data record.
        global_from_ego_sensor: np.ndarray. (4, 4) that sample_data's ego
            pose in the global frame.
        global_from_ego_reference: np.ndarray. (4, 4) lidar keyframe ego
            pose in the global frame.

    Returns:
        np.ndarray. (4, 4) reference_ego_from_sensor, float64. For a camera
        this is ego_from_camera in the lidar keyframe ego.
    """
    global_from_sensor = compose_sensor_to_global(ego_from_sensor, global_from_ego_sensor)
    reference_from_global = np.linalg.inv(np.asarray(global_from_ego_reference, dtype=np.float64))
    return reference_from_global @ global_from_sensor


def transform_points(points_xyz: np.ndarray, transform_4x4: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to points with shape (N, 3).

    Appends a homogeneous 1, multiplies by the matrix, and drops the last
    coordinate. Used to move box corners and map vertices from global
    meters into the keyframe ego, and to move lidar points through the
    projection chain.

    Args:
        points_xyz: np.ndarray. (N, 3) points, meters, in the source frame.
        transform_4x4: np.ndarray. (4, 4) destination_from_source.

    Returns:
        np.ndarray. (N, 3) points in the destination frame, meters, float64.
    """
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
    """Number of BEV rows and columns for (min, max, cell_size) bounds.

    Rows follow ego x (forward) and columns follow ego y (left). The
    default +/-50 m at 0.5 m is (200, 200). Bounds that are not an integer
    number of cells are rejected so a raster cannot silently crop a
    fractional edge cell.

    Args:
        x_bound: sequence of float. (x_min, x_max, dx) meters. dx must be
            positive and divide (x_max - x_min).
        y_bound: sequence of float. (y_min, y_max, dy) meters. dy must be
            positive and divide (y_max - y_min).

    Returns:
        tuple[int, int]. (rows, cols) = (nx along x, ny along y).
    """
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

    On the +/-50 m, 0.5 m grid, ego (0, 0) is row 100, column 100, and a
    point 10 m forward and 5 m left is row 120, column 110. Indices are
    floats from floor; they are not clipped here.

    Args:
        xy: np.ndarray. (..., 2) ego xy, meters. Last axis is x then y.
        x_bound: sequence of float. (x_min, x_max, dx) meters.
        y_bound: sequence of float. (y_min, y_max, dy) meters.

    Returns:
        tuple[np.ndarray, np.ndarray]. Row and column arrays with the
        leading shape of ``xy``, float64 bin indices from floor.
    """
    points = np.asarray(xy, dtype=np.float64)
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    row = np.floor((points[..., 0] - x_min) / dx)
    col = np.floor((points[..., 1] - y_min) / dy)
    return row, col


def scale_intrinsic(intrinsic: np.ndarray, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> np.ndarray:
    """Scale a 3x3 pinhole intrinsic from src (H, W) to dst (H, W).

    A resize changes pixel units. fx and cx scale by dst_w / src_w; fy and
    cy scale by dst_h / src_h. Skew (K[0, 1]) is left alone. The dataset
    calls this after resizing each camera image to the training resolution
    so projection still matches the pixels the network sees.

    Args:
        intrinsic: np.ndarray. 3x3 pinhole matrix in pixels of the source
            image.
        src_hw: tuple[int, int]. Source (height, width) in pixels. Both
            must be positive.
        dst_hw: tuple[int, int]. Destination (height, width) in pixels.

    Returns:
        np.ndarray. New 3x3 intrinsic in pixels of the destination image,
        float64. The input array is not modified.
    """
    matrix = np.array(intrinsic, dtype=np.float64, copy=True)
    if matrix.shape != (3, 3):
        raise ValueError(f"intrinsic must be 3x3, got {matrix.shape}")
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    if src_h <= 0 or src_w <= 0:
        raise ValueError(f"source image size must be positive, got {src_hw}")
    # Width resize scales the horizontal focal length and principal point.
    matrix[0, 0] *= dst_w / src_w
    matrix[0, 2] *= dst_w / src_w
    # Height resize scales the vertical focal length and principal point.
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

    The chain is lidar → global → camera, then the OpenCV pinhole:
    u = fx * x / z + cx, v = fy * y / z + cy. Depth is camera z in meters.
    Points with z <= 0.1 m are treated as behind the camera so a near-zero
    divide cannot throw a pixel to infinity. The sanity-check notebook uses
    this to overlay lidar on the six photos.

    Args:
        points_lidar: np.ndarray. (N, 3) lidar-frame points, meters.
        global_from_lidar: np.ndarray. (4, 4) lidar to global, from
            compose_sensor_to_global with the lidar ego pose.
        global_from_camera: np.ndarray. (4, 4) camera to global, from
            compose_sensor_to_global with that camera's ego pose.
        intrinsic: np.ndarray. 3x3 pinhole matrix in pixels of the image
            being drawn on.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]. ``uv`` is (N, 2) pixels
        (NaN where not in front), ``depth`` is (N,) camera-z meters, and
        ``in_front`` is (N,) bool, true when depth > 0.1 m.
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
