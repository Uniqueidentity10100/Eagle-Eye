"""Front-camera baselines that share one BEV decoder.

ipm projects each BEV cell into the front camera and bilinear-samples the
feature map (model.ipm: backward). model.ipm: forward keeps the older
feature-to-ground splat. view_transform flattens the feature-map height and
learns a map onto BEV rows, then resamples the width. That map is a linear
layer with no BatchNorm; the shared decoder normalizes with GroupNorm.
Image width is flipped first: image left is ego +y, and BEV columns grow
with ego +y, so the left side of the picture has to land on the high column
index. Both heads emit vehicle and drivable logits on the same 200×200 grid.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.geometry import grid_size
from models.bev_head import BEVHead
from models.encoder import Encoder
from models.ipm import ipm_backward, ipm_sample
from models.lss import default_extrinsics, default_intrinsics


class ViewTransformer(nn.Module):
    """MLP from a flattened image column to one BEV column, then a width resize.

    No BatchNorm. The shared BEV decoder applies GroupNorm, so train and eval
    agree on this map.
    """

    def __init__(self, in_channels: int, feat_h: int, bev_h: int, bev_w: int, out_channels: int) -> None:
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.out_channels = out_channels
        self.mlp = nn.Linear(in_channels * feat_h, bev_h * out_channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Image-left is ego +y. Flip width so column 0 of the tensor is ego -y.
        flipped = torch.flip(features, dims=(-1,))
        batch, channels, height, width = flipped.shape
        flat = flipped.permute(0, 3, 1, 2).reshape(batch, width, channels * height)
        mapped = self.mlp(flat).view(batch, width, self.out_channels, self.bev_h)
        mapped = mapped.permute(0, 2, 3, 1).contiguous()
        return F.interpolate(mapped, size=(self.bev_h, self.bev_w), mode="bilinear", align_corners=False)


class FrontBaseline(nn.Module):
    def __init__(
        self,
        variant: str,
        backbone: str,
        pretrained: bool,
        channels: int,
        image_hw: tuple[int, int],
        x_bound=(-50.0, 50.0, 0.5),
        y_bound=(-50.0, 50.0, 0.5),
        num_classes: int = 2,
        ipm: str = "backward",
    ) -> None:
        super().__init__()
        if variant not in ("ipm", "view_transform"):
            raise ValueError(f"variant must be ipm or view_transform, got {variant}")
        if ipm not in ("backward", "forward"):
            raise ValueError(f"ipm must be backward or forward, got {ipm}")
        self.variant = variant
        self.ipm = ipm
        self.x_bound = tuple(float(value) for value in x_bound)
        self.y_bound = tuple(float(value) for value in y_bound)
        self.encoder = Encoder(backbone, channels, pretrained)
        image_h, image_w = (int(image_hw[0]), int(image_hw[1]))
        if image_h % self.encoder.stride or image_w % self.encoder.stride:
            raise ValueError(
                f"image size {(image_h, image_w)} must be divisible by encoder stride {self.encoder.stride}"
            )
        self.image_hw = (image_h, image_w)
        bev_h, bev_w = grid_size(self.x_bound, self.y_bound)
        if variant == "view_transform":
            self.view = ViewTransformer(channels, image_h // self.encoder.stride, bev_h, bev_w, channels)
        else:
            self.view = None
        self.decoder = BEVHead(channels, num_classes)

    def forward(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None = None,
        extrinsics: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if images.ndim != 5:
            raise ValueError(f"expected images (B, 1, 3, H, W), got {tuple(images.shape)}")
        batch, cameras, _, height, width = images.shape
        if cameras != 1:
            raise ValueError(f"front baseline expects 1 camera, got {cameras}")
        if (height, width) != self.image_hw:
            raise ValueError(f"expected image {self.image_hw}, got {(height, width)}")
        features = self.encoder(images[:, 0])
        if self.variant == "ipm":
            if intrinsics is None:
                intrinsics = default_intrinsics(batch, 1, height, width, images.device, images.dtype)
            if extrinsics is None:
                extrinsics = default_extrinsics(batch, 6, images.device, images.dtype)[:, :1]
            if intrinsics.shape != (batch, 1, 3, 3):
                raise ValueError(f"intrinsics must be {(batch, 1, 3, 3)}, got {tuple(intrinsics.shape)}")
            if extrinsics.shape != (batch, 1, 4, 4):
                raise ValueError(f"extrinsics must be {(batch, 1, 4, 4)}, got {tuple(extrinsics.shape)}")
            sample = ipm_backward if self.ipm == "backward" else ipm_sample
            bev = sample(features, intrinsics[:, 0], extrinsics[:, 0], self.image_hw, self.x_bound, self.y_bound)
        else:
            bev = self.view(features)
        return self.decoder(bev)


def build_front(cfg: dict) -> FrontBaseline:
    model_cfg = cfg["model"]
    return FrontBaseline(
        variant=str(model_cfg["kind"]),
        backbone=str(model_cfg.get("backbone", "resnet18")),
        pretrained=bool(model_cfg.get("pretrained", True)),
        channels=int(model_cfg.get("channels", model_cfg.get("context_channels", 64))),
        image_hw=tuple(cfg["data"]["image_size"]),
        x_bound=tuple(cfg["bev"]["x_bound"]),
        y_bound=tuple(cfg["bev"]["y_bound"]),
        num_classes=len(cfg["classes"]),
        ipm=str(model_cfg.get("ipm", "backward")),
    )
