"""Synthetic batches for CUDA smoke tests before nuScenes is on disk.

Images are random noise. Targets are a centered vehicle square and a
larger drivable rectangle so a dummy step still exercises both channels.
The stored grid keeps row as ego forward and column as ego left.
"""

from __future__ import annotations

import torch

from data.geometry import grid_size
from models.lss import default_extrinsics, default_intrinsics


def synthetic_batch(cfg: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build one dummy batch with the same tensor ranks as a real loader batch.

    Args:
        cfg (dict): Loaded config. Uses batch size, image size, camera
            count, and BEV bounds.
        device (torch.device): Device that receives the tensors.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ``images`` of shape ``(B, N, 3, H, W)``, ``intrinsics`` of shape
        ``(B, N, 3, 3)``, ``extrinsics`` of shape ``(B, N, 4, 4)``, and
        ``target`` of shape ``(B, 2, rows, cols)``.
    """
    batch = int(cfg["train"]["batch_size"])
    height, width = (int(value) for value in cfg["data"]["image_size"])
    cameras = len(cfg["data"]["cameras"])
    images = torch.randn(batch, cameras, 3, height, width, device=device)
    intrinsics = default_intrinsics(batch, cameras, height, width, device, images.dtype)
    # Default extrinsics are defined for the six surround cameras. A front-only
    # batch uses the first of those, which is CAM_FRONT (yaw 0).
    extrinsics = default_extrinsics(batch, 6, device, images.dtype)
    if cameras == 1:
        extrinsics = extrinsics[:, :1]
    elif cameras != 6:
        raise ValueError(f"synthetic batches support 1 or 6 cameras, got {cameras}")
    rows, cols = grid_size(cfg["bev"]["x_bound"], cfg["bev"]["y_bound"])
    target = torch.zeros(batch, 2, rows, cols, device=device)
    row0, row1 = rows // 2 - 8, rows // 2 + 8
    col0, col1 = cols // 2 - 8, cols // 2 + 8
    target[:, 0, row0:row1, col0:col1] = 1.0
    target[:, 1, rows // 5 : 4 * rows // 5, cols // 5 : 4 * cols // 5] = 1.0
    return images, intrinsics, extrinsics, target
