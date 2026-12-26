"""Splat frustum features onto an ego-centric BEV grid.

Feature pixels are unprojected with the camera intrinsics and the depth
bins, then mapped into the reference ego frame with the extrinsic. Points
are summed into the configured x/y cells (200 by 200 for the default
bounds). Cells no ray hits stay zero.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from data.geometry import grid_size


def frustum_points(
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    depth_bins: torch.Tensor,
    feature_hw: tuple[int, int],
    image_hw: tuple[int, int],
) -> torch.Tensor:
    """Ego-frame points with shape (B, N, D, H, W, 3)."""
    device = intrinsics.device
    # Geometry stays fp32. CUDA bf16 autocast otherwise rounds the camera
    # matmul, and at 32-64 m the bf16 step is 0.25 m, half a BEV cell.
    device_type = "cuda" if device.type == "cuda" else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        return _frustum_points_fp32(
            intrinsics.float(),
            extrinsics.float(),
            depth_bins.float(),
            feature_hw,
            image_hw,
        )


def _frustum_points_fp32(
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    depth_bins: torch.Tensor,
    feature_hw: tuple[int, int],
    image_hw: tuple[int, int],
) -> torch.Tensor:
    feat_h, feat_w = feature_hw
    image_h, image_w = image_hw
    batch, cameras, _, _ = intrinsics.shape
    bins = int(depth_bins.shape[0])
    device = intrinsics.device
    dtype = torch.float32
    rows = (torch.arange(feat_h, device=device, dtype=dtype) + 0.5) * (image_h / feat_h)
    cols = (torch.arange(feat_w, device=device, dtype=dtype) + 0.5) * (image_w / feat_w)
    grid_v, grid_u = torch.meshgrid(rows, cols, indexing="ij")
    fx = intrinsics[:, :, 0, 0][:, :, None, None, None]
    fy = intrinsics[:, :, 1, 1][:, :, None, None, None]
    cx = intrinsics[:, :, 0, 2][:, :, None, None, None]
    cy = intrinsics[:, :, 1, 2][:, :, None, None, None]
    uu = grid_u.view(1, 1, 1, feat_h, feat_w)
    vv = grid_v.view(1, 1, 1, feat_h, feat_w)
    depth = depth_bins.view(1, 1, bins, 1, 1).to(dtype=dtype)
    x = (uu - cx) * depth / fx
    y = (vv - cy) * depth / fy
    z = depth.expand(batch, cameras, bins, feat_h, feat_w)
    ones = torch.ones_like(z)
    camera = torch.stack([x, y, z, ones], dim=-1)
    transform = extrinsics.view(batch, cameras, 1, 1, 1, 4, 4)
    ego = torch.matmul(transform, camera.unsqueeze(-1)).squeeze(-1)
    return ego[..., :3]


def splat_to_bev(
    features: torch.Tensor,
    points: torch.Tensor,
    x_bound,
    y_bound,
) -> torch.Tensor:
    """Sum features into BEV cells. features is (B, N, C, D, H, W), points (B, N, D, H, W, 3)."""
    batch, cameras, channels, bins, height, width = features.shape
    if points.shape[:5] != (batch, cameras, bins, height, width) or points.shape[-1] != 3:
        raise ValueError(
            f"points shape {tuple(points.shape)} does not match features {tuple(features.shape)}"
        )
    rows, cols = grid_size(x_bound, y_bound)
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    device_type = "cuda" if points.device.type == "cuda" else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        xy = points.float()
        row = torch.floor((xy[..., 0] - x_min) / dx).long()
        col = torch.floor((xy[..., 1] - y_min) / dy).long()
    valid = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    flat = features.permute(0, 2, 1, 3, 4, 5).reshape(batch, channels, -1)
    flat = flat * valid.reshape(batch, 1, -1).to(flat.dtype)
    row = row.reshape(batch, -1).clamp(0, rows - 1)
    col = col.reshape(batch, -1).clamp(0, cols - 1)
    index = (row * cols + col).unsqueeze(1).expand(batch, channels, -1)
    canvas = flat.new_zeros(batch, channels, rows * cols)
    canvas = canvas.scatter_add(2, index, flat)
    return canvas.view(batch, channels, rows, cols)


class Splat(nn.Module):
    def __init__(self, x_bound, y_bound) -> None:
        super().__init__()
        self.x_bound = tuple(float(value) for value in x_bound)
        self.y_bound = tuple(float(value) for value in y_bound)
        rows, cols = grid_size(self.x_bound, self.y_bound)
        self.rows = rows
        self.cols = cols

    def forward(
        self,
        features: torch.Tensor,
        intrinsics: torch.Tensor,
        extrinsics: torch.Tensor,
        depth_bins: torch.Tensor,
        image_hw: tuple[int, int],
    ) -> torch.Tensor:
        _, _, _, _, height, width = features.shape
        points = frustum_points(
            intrinsics,
            extrinsics,
            depth_bins,
            (height, width),
            image_hw,
        )
        return splat_to_bev(features, points, self.x_bound, self.y_bound)
