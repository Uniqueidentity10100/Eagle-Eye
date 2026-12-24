"""Front-camera baselines that share one BEV decoder.

ipm projects each BEV cell into the front camera and bilinear-samples the
feature map (model.ipm: backward). model.ipm: forward keeps the older
feature-to-ground splat. view_transform flattens the feature-map height and
learns a map onto BEV rows, then resamples the width. That map is a linear
layer with no BatchNorm; the shared decoder normalizes with GroupNorm.
Image width is flipped first: image left is ego +y, and BEV columns grow
with ego +y, so the left side of the picture has to land on the high column
index. Both heads emit vehicle and drivable logits on the same 200×200 grid.

Backward IPM is the default because the forward splat covered only 54 of
1045 visible vehicle cells on the four-sample overfit, while backward
covers all 1045. The shared decoder uses GroupNorm, and ImageNet
backbones freeze BatchNorm, because batch size 2 made BN stats noisy and
IPM eval IoU fell from 0.277 to 0.002. Stored BEV layout is row
increasing with ego forward (+x) and column increasing with ego left
(+y). Viewers flip that grid; these models do not. Camera frame is
OpenCV. Extrinsics are ego_from_camera. Phase 2 images are 224x480,
stride 8, feature map 28x60, channels 64.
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
    agree on this map. Geometry is not used: the module exists so Phase 3
    has to beat a learned view transform as well as calibrated IPM. It can
    memorize cells the front camera never sees, which is why full-grid
    drivable IoU is a weak headline for this baseline.
    """

    def __init__(self, in_channels: int, feat_h: int, bev_h: int, bev_w: int, out_channels: int) -> None:
        """Build the per-column linear map.

        Args:
            in_channels (int): Encoder width. Phase 2: 64.
            feat_h (int): Feature-map height. Phase 2: 28.
            bev_h (int): BEV rows. Default 200.
            bev_w (int): BEV columns. Default 200. Used only as stored
                size; the forward resize reads bev_w from this field.
            out_channels (int): BEV feature width before the decoder.
                Phase 2: 64.
        """
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.out_channels = out_channels
        # Each image column is C * Hf numbers; the MLP emits one BEV column
        # of height bev_h and width out_channels.
        self.mlp = nn.Linear(in_channels * feat_h, bev_h * out_channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map front-camera features onto the BEV grid without calibration.

        Args:
            features (torch.Tensor): Encoder output, shape (B, C, Hf, Wf).
                Phase 2: (B, 64, 28, 60).

        Returns:
            torch.Tensor: BEV features of shape (B, out_channels, bev_h,
            bev_w). Default (B, 64, 200, 200). Row increases with ego +x,
            column with ego +y.
        """
        # Image-left is ego +y. Flip width so column 0 of the tensor is ego -y.
        flipped = torch.flip(features, dims=(-1,))
        batch, channels, height, width = flipped.shape
        # (B, C, Hf, Wf) -> (B, Wf, C, Hf) -> (B, Wf, C*Hf) so Linear sees one column.
        flat = flipped.permute(0, 3, 1, 2).reshape(batch, width, channels * height)
        # (B, Wf, C*Hf) -> (B, Wf, bev_h * out_channels) -> (B, Wf, out_channels, bev_h).
        mapped = self.mlp(flat).view(batch, width, self.out_channels, self.bev_h)
        # (B, Wf, C, bev_h) -> (B, C, bev_h, Wf). Width is still the feature width.
        mapped = mapped.permute(0, 2, 3, 1).contiguous()
        # Bilinear resize of width only: (B, C, bev_h, Wf) -> (B, C, bev_h, bev_w).
        return F.interpolate(mapped, size=(self.bev_h, self.bev_w), mode="bilinear", align_corners=False)


class FrontBaseline(nn.Module):
    """CAM_FRONT encoder plus IPM or view transform, then the shared BEV head.

    Phase 2 number that Phase 3 Lift-Splat-Shoot has to beat. Only one
    camera is read. IPM uses the stored intrinsic and ego_from_camera;
    the view transformer ignores both.
    """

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
        """Build the encoder, the chosen view module, and the BEV decoder.

        Args:
            variant (str): ipm or view_transform.
            backbone (str): tiny, resnet18, or efficientnet_b0.
            pretrained (bool): ImageNet weights for the named backbone.
            channels (int): Encoder and BEV width. Phase 2: 64.
            image_hw (tuple[int, int]): Resized (H, W). Phase 2: (224, 480).
            x_bound: Ego-x bounds (min, max, cell) meters.
            y_bound: Ego-y bounds (min, max, cell) meters.
            num_classes (int): Must be 2 for the shared head.
            ipm (str): backward (default) or forward. Ignored for
                view_transform.

        Raises:
            ValueError: If variant, ipm, or image size is invalid.
        """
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
        """Run the front-camera baseline and return BEV logits.

        Args:
            images (torch.Tensor): Shape (B, 1, 3, H, W), float in [0, 1]
                before ImageNet norm. Phase 2: H=224, W=480. The camera
                axis must be length 1 (CAM_FRONT).
            intrinsics (torch.Tensor | None): Front K, shape (B, 1, 3, 3).
                Required for a real IPM run; omitted values use the dummy
                pinhole so a CPU smoke test can run.
            extrinsics (torch.Tensor | None): ego_from_camera, shape
                (B, 1, 4, 4). Dummy path builds six surround poses and
                keeps CAM_FRONT.

        Returns:
            torch.Tensor: Logits of shape (B, 2, bev_h, bev_w), default
            (B, 2, 200, 200). Channel 0 vehicle, channel 1 drivable.

        Raises:
            ValueError: If image, K, or T shapes do not match this module.
        """
        if images.ndim != 5:
            raise ValueError(f"expected images (B, 1, 3, H, W), got {tuple(images.shape)}")
        batch, cameras, _, height, width = images.shape
        if cameras != 1:
            raise ValueError(f"front baseline expects 1 camera, got {cameras}")
        if (height, width) != self.image_hw:
            raise ValueError(f"expected image {self.image_hw}, got {(height, width)}")
        # Drop the length-1 camera axis: (B, 1, 3, H, W) -> (B, 3, H, W).
        features = self.encoder(images[:, 0])
        if self.variant == "ipm":
            if intrinsics is None:
                intrinsics = default_intrinsics(batch, 1, height, width, images.device, images.dtype)
            if extrinsics is None:
                # Dummy extrinsics are defined for six cameras; keep yaw 0 (CAM_FRONT).
                extrinsics = default_extrinsics(batch, 6, images.device, images.dtype)[:, :1]
            if intrinsics.shape != (batch, 1, 3, 3):
                raise ValueError(f"intrinsics must be {(batch, 1, 3, 3)}, got {tuple(intrinsics.shape)}")
            if extrinsics.shape != (batch, 1, 4, 4):
                raise ValueError(f"extrinsics must be {(batch, 1, 4, 4)}, got {tuple(extrinsics.shape)}")
            # Default backward: each BEV cell samples the image. Forward is
            # the older splat, kept so the 54/1045 coverage gap can be rerun.
            sample = ipm_backward if self.ipm == "backward" else ipm_sample
            # Drop the camera axis: K (B, 1, 3, 3) -> (B, 3, 3), T similarly.
            bev = sample(features, intrinsics[:, 0], extrinsics[:, 0], self.image_hw, self.x_bound, self.y_bound)
        else:
            bev = self.view(features)
        return self.decoder(bev)


def build_front(cfg: dict) -> FrontBaseline:
    """Construct a FrontBaseline from a Phase 2 config dict.

    Args:
        cfg (dict): Loaded YAML. Reads model.kind, model.backbone,
            model.pretrained, model.channels, model.ipm, data.image_size,
            bev.x_bound, bev.y_bound, and classes.

    Returns:
        FrontBaseline: IPM or view-transformer model ready for train.py.
    """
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
