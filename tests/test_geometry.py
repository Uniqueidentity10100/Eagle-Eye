"""Geometry of the sensor → ego → global chain. No nuScenes files required.

BEV binning uses row for ego forward and column for ego left. Origin (0, 0)
lands in row 100, column 100 on the default ±50 m, 0.5 m grid. The lock that
(10 m forward, 5 m left) is row 120, column 110 lives in tests/test_phase2.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from data.bev import rasterize_bev
from data.geometry import (
    compose_sensor_to_global,
    ego_xy_to_bev_rc,
    grid_size,
    pose_to_matrix,
    project_lidar_to_image,
    quat_wxyz_to_rotmat,
    reference_ego_from_sensor,
    transform_points,
)
from data.layout import missing_metadata, require_metadata

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = (-50.0, 50.0, 0.5)


def test_identity_extrinsics_chain():
    """Identity sensor and ego poses compose to the identity 4x4.

    Checks that compose_sensor_to_global does not insert a hidden rotation
    when both inputs are I. A wrong multiply order would still look like
    identity here, so the translation test covers the order.
    """
    identity = np.eye(4)
    composed = compose_sensor_to_global(identity, identity)
    np.testing.assert_allclose(composed, identity)


def test_known_translation_chain():
    """Sensor +1 m in x and ego +2 m in y send the origin to (1, 2, 0).

    compose_sensor_to_global is global_from_ego @ ego_from_sensor. The origin
    of the sensor frame must land at that summed translation with identity
    rotation.
    """
    ego_from_sensor = np.eye(4)
    ego_from_sensor[:3, 3] = [1.0, 0.0, 0.0]
    global_from_ego = np.eye(4)
    global_from_ego[:3, 3] = [0.0, 2.0, 0.0]
    composed = compose_sensor_to_global(ego_from_sensor, global_from_ego)
    np.testing.assert_allclose(composed[:3, 3], [1.0, 2.0, 0.0])
    np.testing.assert_allclose(composed[:3, :3], np.eye(3))
    mapped = transform_points(np.zeros((1, 3)), composed)
    np.testing.assert_allclose(mapped, [[1.0, 2.0, 0.0]])


def test_reference_ego_known_translation():
    """A sensor origin maps into a reference ego that sits 10 m ahead in global x.

    Each camera has its own ego pose. The chain is sensor → that ego → global
    → lidar keyframe ego. With identity sensor ego and a 10 m reference shift,
    the sensor origin at (1, 0, 0) in its ego lands at (-9, 0, 0) in the
    reference ego, which is the frame used for splat and targets.
    """
    ego_from_sensor = np.eye(4)
    ego_from_sensor[:3, 3] = [1.0, 0.0, 0.0]
    global_from_ego_sensor = np.eye(4)
    global_from_reference = np.eye(4)
    global_from_reference[:3, 3] = [10.0, 0.0, 0.0]
    reference_from_sensor = reference_ego_from_sensor(
        ego_from_sensor,
        global_from_ego_sensor,
        global_from_reference,
    )
    mapped = transform_points(np.zeros((1, 3)), reference_from_sensor)
    np.testing.assert_allclose(mapped, [[-9.0, 0.0, 0.0]])


def test_quaternion_yaw_90_degrees():
    """A 90° yaw about z sends camera +x onto +y.

    nuScenes stores quaternions as (w, x, y, z). The half-angle encoding of
    90° yaw is (√½, 0, 0, √½). pose_to_matrix must apply that same rotation.
    """
    half = float(np.sqrt(0.5))
    rotation = quat_wxyz_to_rotmat([half, 0.0, 0.0, half])
    expected = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(rotation, expected, atol=1e-6)
    mapped = transform_points(np.array([[1.0, 0.0, 0.0]]), pose_to_matrix([0.0, 0.0, 0.0], [half, 0.0, 0.0, half]))
    np.testing.assert_allclose(mapped, [[0.0, 1.0, 0.0]], atol=1e-6)


def test_bev_bin_of_known_points():
    """Default bounds make a 200×200 grid; origin is (100, 100); far corner is 199.

    Row increases with ego forward (+x) and column with ego left (+y). Bin i
    covers [min + i * size, min + (i + 1) * size). 49.9 m is still inside the
    last cell because the max bound is exclusive of the next bin.
    """
    assert grid_size(BOUNDS, BOUNDS) == (200, 200)
    row, col = ego_xy_to_bev_rc(np.array([[0.0, 0.0]]), BOUNDS, BOUNDS)
    assert int(row[0]) == 100 and int(col[0]) == 100
    row, col = ego_xy_to_bev_rc(np.array([[49.9, 49.9]]), BOUNDS, BOUNDS)
    assert int(row[0]) == 199 and int(col[0]) == 199


def test_rasterize_square_and_ignore_outside_polygon():
    """A 10 m square at the origin fills cell (110, 110); a polygon past 50 m does not.

    rasterize_bev returns float32 (2, 200, 200): channel 0 vehicle, channel 1
    drivable. Cell (110, 110) is the bin covering x in [5, 5.5) and y in
    [5, 5.5). The outside square is clipped away, and the empty drivable
    lists leave channel 1 zero.
    """
    square = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=np.float64)
    outside = np.array([[60.0, 60.0], [70.0, 60.0], [70.0, 70.0], [60.0, 70.0]], dtype=np.float64)
    target = rasterize_bev([square, outside], [], [], BOUNDS, BOUNDS)
    assert target.shape == (2, 200, 200)
    assert target[0, 110, 110] == 1.0
    assert target[0, 10, 10] == 0.0
    assert target[1].sum() == 0.0


def test_project_optical_center_and_drop_points_behind_camera():
    """A point on the optical axis hits the principal point; negative depth is dropped.

    With identity lidar and camera poses, (0, 0, 10) projects to (cx, cy) =
    (50, 40) at depth 10. A point at z = -1 is behind the camera, so the
    in-front mask is false.
    """
    intrinsic = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    identity = np.eye(4)
    uv, depth, mask = project_lidar_to_image(np.array([[0.0, 0.0, 10.0]]), identity, identity, intrinsic)
    assert bool(mask[0])
    np.testing.assert_allclose(uv[0], [50.0, 40.0])
    np.testing.assert_allclose(depth[0], 10.0)
    _, _, behind = project_lidar_to_image(np.array([[0.0, 0.0, -1.0]]), identity, identity, intrinsic)
    assert not bool(behind[0])


def test_missing_mini_metadata_is_an_error(tmp_path):
    """An empty dataroot is missing all 13 v1.0-mini tables, and require_metadata raises.

    Args:
        tmp_path: Empty temporary directory used as a fake dataroot.
    """
    missing = missing_metadata(tmp_path, "v1.0-mini")
    assert len(missing) == 13
    with pytest.raises(FileNotFoundError, match="v1.0-mini"):
        require_metadata(tmp_path, "v1.0-mini")


def test_debug_config_bev_is_200():
    """debug.yaml keeps the 200×200 grid, two classes, and six cameras.

    Later phases change the model, not the label grid. This locks the Phase 1
    debug config to that contract.
    """
    from utils.config import load_config

    cfg = load_config(ROOT / "configs" / "debug.yaml")
    assert grid_size(cfg["bev"]["x_bound"], cfg["bev"]["y_bound"]) == (200, 200)
    assert cfg["classes"] == ["vehicle", "drivable"]
    assert len(cfg["data"]["cameras"]) == 6
