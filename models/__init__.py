"""Public exports for the nuScenes BEV perception models.

This package holds the camera encoders, inverse-perspective mapping,
Lift-Splat-Shoot lift and splat, and the shared 200x200 BEV head used
across Phase 1 through Phase 3. Front-camera IPM and view-transformer
baselines live in models.front; build_model selects them when
model.kind is ipm or view_transform.

Stored BEV tensors use row increasing with ego forward (+x) and column
increasing with ego left (+y). Display flips happen only in viewers,
never in these models. The camera frame is OpenCV (x right, y down,
z forward). Extrinsics are ego_from_camera.

Exports:
    LiftSplatShoot: six-camera Lift-Splat-Shoot module.
    build_model: config factory for lss, ipm, or view_transform.
"""

from models.lss import LiftSplatShoot, build_model

__all__ = ["LiftSplatShoot", "build_model"]
