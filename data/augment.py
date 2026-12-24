"""Image augmentation that keeps the pinhole model honest.

Color jitter does not move pixels, so the intrinsic stays put. A crop does
move the principal point, and the resize back to the network resolution
scales focal length. Both updates are applied to the 3x3 intrinsic before
the batch is returned. Extrinsics are left alone: the camera did not move.

Images here are (3, H, W) float in [0, 1], RGB. Intrinsics are 3x3 pixels.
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
    """Intrinsic after cropping a window and resizing it to (dst_h, dst_w).

    Cropping shifts the optical axis: a pixel that sat at (left, top) becomes
    the new origin, so cx and cy drop by that offset. The later resize then
    scales fx and cx by dst_w / crop_w, and fy and cy by dst_h / crop_h, so
    a ray that hit a scene point still hits the same scene point after the
    image is stretched back to the network size. The input matrix is copied;
    the caller's array is left unchanged.

    Args:
        intrinsic: np.ndarray. 3x3 pinhole matrix in pixels, matching the
            image that is about to be cropped.
        left: int. Crop origin column, in pixels of that image.
        top: int. Crop origin row, in pixels of that image.
        crop_w: int. Crop width in pixels. Must be positive.
        crop_h: int. Crop height in pixels. Must be positive.
        dst_w: int. Width after the resize, in pixels. Must be positive.
        dst_h: int. Height after the resize, in pixels. Must be positive.

    Returns:
        np.ndarray. New 3x3 intrinsic in pixels of the resized crop, float64.
    """
    matrix = np.array(intrinsic, dtype=np.float64, copy=True)
    if matrix.shape != (3, 3):
        raise ValueError(f"intrinsic must be 3x3, got {matrix.shape}")
    if crop_w <= 0 or crop_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError("crop and destination sizes must be positive")
    # Crop origin becomes the new image origin, so the principal point moves.
    matrix[0, 2] -= float(left)
    matrix[1, 2] -= float(top)
    # Resize back to the network size scales focal length and the principal point.
    matrix[0, 0] *= dst_w / float(crop_w)
    matrix[0, 2] *= dst_w / float(crop_w)
    matrix[1, 1] *= dst_h / float(crop_h)
    matrix[1, 2] *= dst_h / float(crop_h)
    return matrix


def color_jitter(image: torch.Tensor, brightness: float, contrast: float, saturation: float) -> torch.Tensor:
    """CHW image in [0, 1]. Factors are the half-width of a uniform draw around 1.

    Brightness multiplies every pixel. Contrast scales each channel around
    that channel's spatial mean. Saturation scales RGB around the per-pixel
    channel mean (a cheap gray). Each factor of 0 skips that step. The
    result is clamped back to [0, 1] so a later backbone still sees a
    display-range image. Pixel locations do not change, so the caller keeps
    the same intrinsic.

    Args:
        image: torch.Tensor. (3, H, W) float in [0, 1], RGB.
        brightness: float. Half-width of the brightness multiplier around 1.
            0 disables brightness.
        contrast: float. Half-width of the contrast multiplier around 1.
            0 disables contrast.
        saturation: float. Half-width of the saturation multiplier around 1.
            0 disables saturation.

    Returns:
        torch.Tensor. (3, H, W) float in [0, 1], RGB, same spatial size.
    """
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
    """Crop a random window and resize it back. Returns the image and the new intrinsic.

    The window side is a uniform fraction of the current height and width,
    then at least 8 pixels so the bilinear resize still has a 2-D patch.
    The crop is placed uniformly in the leftover margin. After the resize
    the image is again (3, H, W) at the network resolution, and the
    intrinsic is updated for that crop and resize so IPM and the splat
    still project with a matching pinhole.

    Args:
        image: torch.Tensor. (3, H, W) float, RGB. H and W are the network
            resolution after the dataset resize.
        intrinsic: np.ndarray. 3x3 pinhole matrix in pixels of that image.
        scale_min: float. Smallest crop side as a fraction of the image
            side. Must satisfy 0 < scale_min <= scale_max <= 1.
        scale_max: float. Largest crop side as a fraction of the image side.

    Returns:
        tuple[torch.Tensor, np.ndarray]. The resized (3, H, W) image and the
        updated 3x3 intrinsic in pixels of that image.
    """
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
    """Apply the config's color jitter and crop. None leaves the sample alone.

    Training calls this per camera after the dataset resize. Crop runs
    first so the intrinsic update sees the resized training image; jitter
    then changes color only. A missing config, or ``enabled`` false, is a
    no-op so validation and cache jobs can share the same loader path.
    Extrinsics are not an argument: the camera pose did not change.

    Args:
        image: torch.Tensor. (3, H, W) float in [0, 1], RGB.
        intrinsic: np.ndarray. 3x3 pinhole matrix in pixels of that image.
        augment: dict or None. Optional keys: ``enabled`` (default True),
            ``crop_scale`` as [min, max] fractions, ``brightness``,
            ``contrast``, ``saturation``. None or a disabled dict skips
            every transform.

    Returns:
        tuple[torch.Tensor, np.ndarray]. The (possibly) augmented (3, H, W)
        image and the matching 3x3 intrinsic in pixels.
    """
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
