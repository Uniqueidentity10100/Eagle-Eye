"""Lift-Splat-Shoot wiring.

Images (B, 6, 3, H, W) go through the shared backbone, the depth lift, the
ego splat, and the BEV head. Intrinsics and extrinsics are optional: omitted
values use a pinhole camera and six surround extrinsics so a dummy batch
runs on CPU. The return value is logits of shape (B, 2, bev_h, bev_w).

Phase 3 is the six-camera model. Images are 224x480, stride 8, feature
map 28x60. d_bound 1-45 m step 1 gives 44 bins with centers 1.5 .. 44.5 m.
The grid is +/-50 m at 0.5 m = 200x200. Channels are 64. Stored BEV
layout is row increasing with ego forward (+x) and column increasing
with ego left (+y). Viewers flip that grid; this module does not.
Camera frame is OpenCV (x right, y down, z forward). Extrinsics are
ego_from_camera into the lidar-keyframe ego. ImageNet backbones freeze
BatchNorm and the decoder uses GroupNorm because batch size 2 made BN
stats noisy (IPM eval IoU 0.277 -> 0.002).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from models.backbone import Backbone
from models.bev_head import BEVHead
from models.encoder import Encoder
from models.lift import Lift
from models.splat import Splat

# Yaw of each camera about ego +z, in the same order as data.layout.CAMERAS.
# OpenCV camera axes are mapped to ego (x forward, y left, z up) before the yaw.
# Order: CAM_FRONT, CAM_FRONT_RIGHT, CAM_FRONT_LEFT, CAM_BACK, CAM_BACK_LEFT,
# CAM_BACK_RIGHT. Negative yaw looks toward ego -y (right).
SURROUND_YAW_DEG: tuple[float, ...] = (0.0, -55.0, 55.0, 180.0, 110.0, -110.0)


def depth_bin_centers(d_bound) -> torch.Tensor:
    """Bin-center depths for a (min, max, step) bound, meters of camera z.

    Phase 3 d_bound (1, 45, 1) yields 44 bins. Bin i covers
    [min + i * step, min + (i+1) * step); the center is min + (i + 0.5) * step,
    so the centers are 1.5, 2.5, ..., 44.5 m. Lift-Splat-Shoot treats these
    as camera-frame z, not Euclidean range.

    Args:
        d_bound: Sequence (d_min, d_max, step) in meters. step must be
            positive and (d_max - d_min) must be an integer number of steps.

    Returns:
        torch.Tensor: Centers of shape (D,), float32. Phase 3: (44,).

    Raises:
        ValueError: If the bound is non-positive or not an integer bin count.
    """
    d_min, d_max, step = (float(value) for value in d_bound)
    if step <= 0.0 or d_max <= d_min:
        raise ValueError(f"invalid d_bound {d_bound}")
    count = int(round((d_max - d_min) / step))
    if count < 1 or abs((d_max - d_min) - count * step) > 1e-6:
        raise ValueError(f"d_bound {d_bound} is not an integer number of bins")
    # Center of bin i, meters. Not the bin edge: the splat places the
    # feature at this z along the camera ray.
    return d_min + (torch.arange(count, dtype=torch.float32) + 0.5) * step


def default_intrinsics(
    batch: int,
    cameras: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Pinhole intrinsics for a resized image, shared by the six cameras.

    Dummy K for omitted geometry on CPU smoke tests. fx = fy = 0.8 * width,
    principal point at the image center. Real training uses the dataset
    intrinsics scaled to the network resolution.

    Args:
        batch (int): Batch size B.
        cameras (int): Camera count N. Front baseline passes 1; LSS passes 6.
        height (int): Resized image height in pixels.
        width (int): Resized image width in pixels.
        device (torch.device): Device of the dummy tensor.
        dtype (torch.dtype): Dtype of the dummy tensor.

    Returns:
        torch.Tensor: K of shape (B, N, 3, 3). Units are pixels of the
        resized image.
    """
    matrix = torch.zeros(batch, cameras, 3, 3, device=device, dtype=dtype)
    matrix[:, :, 0, 0] = 0.8 * width
    matrix[:, :, 1, 1] = 0.8 * width
    matrix[:, :, 0, 2] = width / 2.0
    matrix[:, :, 1, 2] = height / 2.0
    matrix[:, :, 2, 2] = 1.0
    return matrix


def default_extrinsics(batch: int, cameras: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Ego-from-camera for six surround views. Camera +z lands on ego +x before yaw.

    Dummy poses for omitted geometry. The optical matrix maps OpenCV
    (x right, y down, z forward) onto ego (x forward, y left, z up):
    camera +x -> ego -y, camera +y -> ego -z, camera +z -> ego +x.
    Each camera is then yawed about ego +z. Translation is zero, so these
    poses sit at the ego origin; real nuScenes extrinsics include the
    camera lever arm and the lidar-keyframe ego.

    Args:
        batch (int): Batch size B.
        cameras (int): Must be 6, matching SURROUND_YAW_DEG.
        device (torch.device): Device of the dummy tensor.
        dtype (torch.dtype): Dtype of the dummy tensor.

    Returns:
        torch.Tensor: ego_from_camera of shape (B, 6, 4, 4).

    Raises:
        ValueError: If cameras is not 6.
    """
    if cameras != len(SURROUND_YAW_DEG):
        raise ValueError(f"default extrinsics are defined for {len(SURROUND_YAW_DEG)} cameras, got {cameras}")
    optical = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        device=device,
        dtype=dtype,
    )
    poses = []
    for yaw_deg in SURROUND_YAW_DEG:
        yaw = math.radians(yaw_deg)
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        # Right-handed yaw about ego +z. Applied after the optical map.
        rotation = torch.tensor(
            [
                [cos_y, -sin_y, 0.0, 0.0],
                [sin_y, cos_y, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            device=device,
            dtype=dtype,
        )
        poses.append(rotation @ optical)
    # List of (4, 4) -> (6, 4, 4) -> (1, 6, 4, 4) -> (B, 6, 4, 4).
    stacked = torch.stack(poses, dim=0)
    return stacked.unsqueeze(0).expand(batch, -1, -1, -1).contiguous()


class LiftSplatShoot(nn.Module):
    """Six-camera Lift-Splat-Shoot: encode, lift, splat, decode.

    Shared encoder weights run on every camera. Lift turns each stride-8
    pixel into a depth-weighted context ray. Splat unprojects those rays
    with K and ego_from_camera and sums them onto the 200x200 ego grid.
    The GroupNorm head emits vehicle and drivable logits.
    """

    def __init__(
        self,
        x_bound=(-50.0, 50.0, 0.5),
        y_bound=(-50.0, 50.0, 0.5),
        d_bound=(1.0, 45.0, 1.0),
        backbone_channels: int = 64,
        context_channels: int = 64,
        num_classes: int = 2,
        backbone: str = "tiny",
        pretrained: bool = False,
    ) -> None:
        """Build encoder, lift, splat, and BEV head.

        Args:
            x_bound: Ego-x bounds (min, max, cell) meters. Default
                (-50, 50, 0.5) -> 200 rows.
            y_bound: Ego-y bounds (min, max, cell) meters. Default
                (-50, 50, 0.5) -> 200 columns.
            d_bound: Depth bounds (min, max, step) meters of camera z.
                Default (1, 45, 1) -> 44 bins, centers 1.5 .. 44.5.
            backbone_channels (int): Encoder output width. Phase 3: 64.
            context_channels (int): Lifted context width. Phase 3: 64.
            num_classes (int): Must be 2 for the shared head.
            backbone (str): tiny, resnet18, or efficientnet_b0.
            pretrained (bool): ImageNet weights when backbone is not tiny.
        """
        super().__init__()
        centers = depth_bin_centers(d_bound)
        # Phase 1 configs omit model.backbone and keep the tiny GroupNorm CNN.
        # Phase 3 sets resnet18 so the six-camera run uses the same frozen
        # ImageNet encoder as the front-camera baselines.
        if backbone == "tiny":
            self.backbone = Backbone(backbone_channels)
            feature_channels = backbone_channels
        else:
            self.backbone = Encoder(backbone, backbone_channels, pretrained)
            feature_channels = backbone_channels
        self.lift = Lift(feature_channels, context_channels, int(centers.numel()))
        self.splat = Splat(x_bound, y_bound)
        self.head = BEVHead(context_channels, num_classes)
        # Buffer so bin centers move with .to(device) and are not trained.
        self.register_buffer("depth_bins", centers)

    def forward(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None = None,
        extrinsics: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run six-camera Lift-Splat-Shoot and return BEV logits.

        Args:
            images (torch.Tensor): Surround pixels, shape (B, 6, 3, H, W),
                float in [0, 1] before ImageNet norm. Phase 3: H=224, W=480.
                Camera order matches data.layout.CAMERAS.
            intrinsics (torch.Tensor | None): Per-camera K, shape
                (B, 6, 3, 3), pixels of the resized image. None uses the
                dummy pinhole.
            extrinsics (torch.Tensor | None): ego_from_camera, shape
                (B, 6, 4, 4), lidar-keyframe ego, meters. None uses the
                dummy surround yaws.

        Returns:
            torch.Tensor: Logits of shape (B, 2, bev_h, bev_w), default
            (B, 2, 200, 200). Channel 0 vehicle, channel 1 drivable.
            Row increases with ego +x, column with ego +y.

        Raises:
            ValueError: If images, K, or T shapes are not six-camera RGB.
        """
        if images.ndim != 5:
            raise ValueError(f"expected images (B, 6, 3, H, W), got {tuple(images.shape)}")
        batch, cameras, channels, height, width = images.shape
        if cameras != 6 or channels != 3:
            raise ValueError(f"expected 6 RGB cameras, got shape {tuple(images.shape)}")
        if intrinsics is None:
            intrinsics = default_intrinsics(batch, cameras, height, width, images.device, images.dtype)
        if extrinsics is None:
            extrinsics = default_extrinsics(batch, cameras, images.device, images.dtype)
        if intrinsics.shape != (batch, cameras, 3, 3):
            raise ValueError(f"intrinsics must be {(batch, cameras, 3, 3)}, got {tuple(intrinsics.shape)}")
        if extrinsics.shape != (batch, cameras, 4, 4):
            raise ValueError(f"extrinsics must be {(batch, cameras, 4, 4)}, got {tuple(extrinsics.shape)}")
        # Pack cameras so the shared encoder runs once:
        # (B, 6, 3, H, W) -> (B*6, 3, H, W). Phase 3 features: (B*6, 64, 28, 60).
        features = self.backbone(images.reshape(batch * cameras, channels, height, width))
        lifted = self.lift(features)
        _, context, bins, feat_h, feat_w = lifted.shape
        # Unpack cameras: (B*6, C, D, Hf, Wf) -> (B, 6, C, D, Hf, Wf).
        # Phase 3: (B, 6, 64, 44, 28, 60).
        lifted = lifted.view(batch, cameras, context, bins, feat_h, feat_w)
        bev = self.splat(lifted, intrinsics, extrinsics, self.depth_bins, (height, width))
        return self.head(bev)


def build_model(cfg: dict):
    """Construct LSS or a front-camera baseline from a config dict.

    Args:
        cfg (dict): Loaded YAML. model.kind selects lss, ipm, or
            view_transform. LSS also reads model.channels,
            model.context_channels, model.backbone, model.pretrained,
            bev.x_bound, bev.y_bound, bev.d_bound, and classes.

    Returns:
        nn.Module: LiftSplatShoot, or FrontBaseline when kind is ipm or
        view_transform.

    Raises:
        ValueError: If model.kind is not lss, ipm, or view_transform.
    """
    kind = str(cfg.get("model", {}).get("kind", "lss"))
    if kind in ("ipm", "view_transform"):
        from models.front import build_front

        return build_front(cfg)
    if kind != "lss":
        raise ValueError(f"model.kind must be lss, ipm, or view_transform, got {kind}")
    model_cfg = cfg["model"]
    channels = int(model_cfg.get("channels", model_cfg.get("backbone_channels", 64)))
    return LiftSplatShoot(
        x_bound=tuple(cfg["bev"]["x_bound"]),
        y_bound=tuple(cfg["bev"]["y_bound"]),
        d_bound=tuple(cfg["bev"]["d_bound"]),
        backbone_channels=channels,
        context_channels=int(model_cfg.get("context_channels", channels)),
        num_classes=len(cfg["classes"]),
        backbone=str(model_cfg.get("backbone", "tiny")),
        pretrained=bool(model_cfg.get("pretrained", False)),
    )
