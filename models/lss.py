"""Lift-Splat-Shoot wiring.

Images (B, 6, 3, H, W) go through the shared backbone, the depth lift, the
ego splat, and the BEV head. Intrinsics and extrinsics are optional: omitted
values use a pinhole camera and six surround extrinsics so a dummy batch
runs on CPU. The return value is logits of shape (B, 2, bev_h, bev_w).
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
SURROUND_YAW_DEG: tuple[float, ...] = (0.0, -55.0, 55.0, 180.0, 110.0, -110.0)


def depth_bin_centers(d_bound) -> torch.Tensor:
    d_min, d_max, step = (float(value) for value in d_bound)
    if step <= 0.0 or d_max <= d_min:
        raise ValueError(f"invalid d_bound {d_bound}")
    count = int(round((d_max - d_min) / step))
    if count < 1 or abs((d_max - d_min) - count * step) > 1e-6:
        raise ValueError(f"d_bound {d_bound} is not an integer number of bins")
    return d_min + (torch.arange(count, dtype=torch.float32) + 0.5) * step


def default_intrinsics(
    batch: int,
    cameras: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Pinhole intrinsics for a resized image, shared by the six cameras."""
    matrix = torch.zeros(batch, cameras, 3, 3, device=device, dtype=dtype)
    # Dummy K only, for a CPU smoke test with no calibration. fy copies fx
    # even when the image is not square. Training and eval pass the real
    # intrinsic, so this matrix never enters a scored run.
    matrix[:, :, 0, 0] = 0.8 * width
    matrix[:, :, 1, 1] = 0.8 * width
    matrix[:, :, 0, 2] = width / 2.0
    matrix[:, :, 1, 2] = height / 2.0
    matrix[:, :, 2, 2] = 1.0
    return matrix


def default_extrinsics(batch: int, cameras: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Ego-from-camera for six surround views. Camera +z lands on ego +x before yaw."""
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
    stacked = torch.stack(poses, dim=0)
    return stacked.unsqueeze(0).expand(batch, -1, -1, -1).contiguous()


class LiftSplatShoot(nn.Module):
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
        splat_method: str = "scatter_add",
        cache_frustum_grid: bool = False,
        fused_lift: bool = False,
        channels_last: bool = False,
    ) -> None:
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
        self.lift = Lift(feature_channels, context_channels, int(centers.numel()), fused=fused_lift)
        self.splat = Splat(x_bound, y_bound, method=splat_method, cache_frustum_grid=cache_frustum_grid)
        self.head = BEVHead(context_channels, num_classes)
        self.channels_last = bool(channels_last)
        self.register_buffer("depth_bins", centers)
        if self.channels_last:
            self.to(memory_format=torch.channels_last)

    def forward(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None = None,
        extrinsics: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
        flat = images.reshape(batch * cameras, channels, height, width)
        if self.channels_last:
            flat = flat.contiguous(memory_format=torch.channels_last)
        features = self.backbone(flat)
        lifted = self.lift(features)
        _, context, bins, feat_h, feat_w = lifted.shape
        lifted = lifted.view(batch, cameras, context, bins, feat_h, feat_w)
        bev = self.splat(lifted, intrinsics, extrinsics, self.depth_bins, (height, width))
        if self.channels_last:
            bev = bev.contiguous(memory_format=torch.channels_last)
        return self.head(bev)


def build_model(cfg: dict):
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
        splat_method=str(model_cfg.get("splat", "scatter_add")),
        cache_frustum_grid=bool(model_cfg.get("cache_frustum_grid", False)),
        fused_lift=bool(model_cfg.get("fused_lift", False)),
        channels_last=bool(model_cfg.get("channels_last", False)),
    )
