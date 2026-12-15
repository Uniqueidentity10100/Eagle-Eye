"""Image augmentation that keeps the pinhole model honest.

Color jitter does not move pixels, so the intrinsic stays put. A crop does
move the principal point, and the resize back to the network resolution
scales focal length. Both updates are applied to the 3x3 intrinsic before
the batch is returned. Extrinsics are left alone: the camera did not move.
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F


def update_intrinsic_for_crop(
    intrinsic: np.ndarray,
    left: int,
    top: int,
    crop_w: int,
    crop_h: int,
    dst_w: int,
    dst_h: int,
) -> np.ndarray:
    """Intrinsic after cropping a window and resizing it to (dst_h, dst_w)."""
    matrix = np.array(intrinsic, dtype=np.float64, copy=True)
    if matrix.shape != (3, 3):
        raise ValueError(f"intrinsic must be 3x3, got {matrix.shape}")
    if crop_w <= 0 or crop_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError("crop and destination sizes must be positive")
    matrix[0, 2] -= float(left)
    matrix[1, 2] -= float(top)
    matrix[0, 0] *= dst_w / float(crop_w)
    matrix[0, 2] *= dst_w / float(crop_w)
    matrix[1, 1] *= dst_h / float(crop_h)
    matrix[1, 2] *= dst_h / float(crop_h)
    return matrix


def color_jitter(image: torch.Tensor, brightness: float, contrast: float, saturation: float) -> torch.Tensor:
    """CHW image in [0, 1]. Factors are the half-width of a uniform draw around 1."""
    out = image
    if brightness > 0:
        out = out * (1.0 + random.uniform(-brightness, brightness))
    if contrast > 0:
        mean = out.mean(dim=(1, 2), keepdim=True)
        out = (out - mean) * (1.0 + random.uniform(-contrast, contrast)) + mean
    if saturation > 0:
        gray = out.mean(dim=0, keepdim=True)
        out = (out - gray) * (1.0 + random.uniform(-saturation, saturation)) + gray
    return out.clamp(0.0, 1.0)


def random_resized_crop(
    image: torch.Tensor,
    intrinsic: np.ndarray,
    scale_min: float,
    scale_max: float,
) -> tuple[torch.Tensor, np.ndarray]:
    """Crop a random window and resize it back. Returns the image and the new intrinsic."""
    if not 0.0 < scale_min <= scale_max <= 1.0:
        raise ValueError(f"crop scale must satisfy 0 < min <= max <= 1, got {(scale_min, scale_max)}")
    _, height, width = image.shape
    scale = random.uniform(scale_min, scale_max)
    crop_h = max(8, int(round(height * scale)))
    crop_w = max(8, int(round(width * scale)))
    crop_h = min(crop_h, height)
    crop_w = min(crop_w, width)
    top = random.randint(0, height - crop_h) if height > crop_h else 0
    left = random.randint(0, width - crop_w) if width > crop_w else 0
    cropped = image[:, top : top + crop_h, left : left + crop_w].unsqueeze(0)
    resized = F.interpolate(cropped, size=(height, width), mode="bilinear", align_corners=False).squeeze(0)
    updated = update_intrinsic_for_crop(intrinsic, left, top, crop_w, crop_h, width, height)
    return resized, updated


def augment_camera(
    image: torch.Tensor,
    intrinsic: np.ndarray,
    augment: dict | None,
) -> tuple[torch.Tensor, np.ndarray]:
    """Apply the config's color jitter and crop. None leaves the sample alone."""
    if not augment or not augment.get("enabled", True):
        return image, intrinsic
    scale = augment.get("crop_scale") or [1.0, 1.0]
    image, intrinsic = random_resized_crop(image, intrinsic, float(scale[0]), float(scale[1]))
    image = color_jitter(
        image,
        float(augment.get("brightness", 0.0)),
        float(augment.get("contrast", 0.0)),
        float(augment.get("saturation", 0.0)),
    )
    return image, intrinsic
