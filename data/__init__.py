"""nuScenes geometry, layout checks, and the BEV dataset.

This package loads one nuScenes keyframe as camera images, 3x3 pinhole
intrinsics in pixels, and 4x4 ego_from_camera extrinsics in the lidar
keyframe ego, plus a two-channel BEV target. After load, each image is
(3, H, W) float in [0, 1], RGB. The target is (2, rows, cols) float:
channel 0 vehicle, channel 1 drivable. Points and map vertices are meters.

Stored BEV row increases with ego forward (+x) and column with ego left
(+y). A point 10 m forward and 5 m left is row 120, column 110 on the
+/-50 m, 0.5 m grid. tests/test_phase2.py enforces that layout. Display
flip lives only in viewers; the arrays this package returns stay unflipped.

The names below are the public imports other modules take from `data`.
"""

from data.dataset import NuScenesBEVDataset, build_dataloader
from data.geometry import compose_sensor_to_global, pose_to_matrix, transform_points
from data.layout import CAMERAS

__all__ = [
    "CAMERAS",
    "NuScenesBEVDataset",
    "build_dataloader",
    "compose_sensor_to_global",
    "pose_to_matrix",
    "transform_points",
]
