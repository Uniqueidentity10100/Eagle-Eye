"""Inverse perspective mapping of image features onto the ego ground plane.

Each feature cell is treated as a pinhole pixel at its center. The ray is
expressed in the ego frame with the same extrinsic the dataset stores
(ego_from_camera, OpenCV camera axes). The hit on z = 0 is binned with the
BEV grid: row grows with ego +x, column with ego +y. Rays that never meet
the ground in front of the camera are dropped. Several features in one cell
are averaged so the decoder sees a mean feature, not a sum that depends on
how many pixels landed there.
"""

from __future__ import annotations

import torch

from data.geometry import grid_size


def pixels_to_ground(
    uv: torch.Tensor,
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersect image pixels with the ego ground plane z = 0.

    uv is (..., 2) in pixel coordinates. intrinsics is (..., 3, 3) and
    extrinsics is (..., 4, 4), broadcastable to uv's leading shape.
    Returns ego xy (..., 2) and a boolean mask of hits in front of the camera.
    """
    if uv.shape[-1] != 2:
        raise ValueError(f"uv must end in 2, got {tuple(uv.shape)}")
    # Flatten first. A batched matmul would treat the last two uv dims as a
    # matrix, which silently rotates the wrong axis.
    leading = torch.broadcast_shapes(uv.shape[:-1], intrinsics.shape[:-2], extrinsics.shape[:-2])
    uv = uv.expand(*leading, 2)
    intrinsics = intrinsics.expand(*leading, 3, 3)
    extrinsics = extrinsics.expand(*leading, 4, 4)
    count = uv.numel() // 2
    uv_flat = uv.reshape(count, 2)
    intrinsics_flat = intrinsics.reshape(count, 3, 3)
    extrinsics_flat = extrinsics.reshape(count, 4, 4)
    ones = torch.ones(count, device=uv.device, dtype=uv.dtype)
    direction_camera = torch.stack(
        (
            (uv_flat[:, 0] - intrinsics_flat[:, 0, 2]) / intrinsics_flat[:, 0, 0],
            (uv_flat[:, 1] - intrinsics_flat[:, 1, 2]) / intrinsics_flat[:, 1, 1],
            ones,
        ),
        dim=-1,
    )
    rotation = extrinsics_flat[:, :3, :3]
    origin = extrinsics_flat[:, :3, 3]
    direction_ego = torch.bmm(rotation, direction_camera.unsqueeze(-1)).squeeze(-1)
    downward = direction_ego[:, 2]
    valid = downward < -1e-6
    scale = torch.zeros_like(downward)
    scale = torch.where(valid, -origin[:, 2] / downward, scale)
    valid = valid & (scale > 0)
    point = origin + scale.unsqueeze(-1) * direction_ego
    return point[:, :2].reshape(*leading, 2), valid.reshape(leading)


def feature_pixel_centers(feat_h: int, feat_w: int, image_hw: tuple[int, int], device, dtype) -> torch.Tensor:
    """Pixel centers of a stride-reduced feature map, shape (Hf, Wf, 2) as (u, v)."""
    image_h, image_w = image_hw
    rows = (torch.arange(feat_h, device=device, dtype=dtype) + 0.5) * (image_h / feat_h)
    cols = (torch.arange(feat_w, device=device, dtype=dtype) + 0.5) * (image_w / feat_w)
    grid_v, grid_u = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack((grid_u, grid_v), dim=-1)


def scatter_mean(
    features: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    valid: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    """Average features into BEV cells. features is (B, C, N); row/col/valid are (B, N)."""
    batch, channels, count = features.shape
    if row.shape != (batch, count) or col.shape != row.shape or valid.shape != row.shape:
        raise ValueError("row, col, and valid must be (B, N) matching features")
    flat = row * cols + col
    flat = torch.where(valid, flat, torch.zeros_like(flat))
    weight = valid.to(features.dtype)
    source = features.permute(0, 2, 1).reshape(batch * count, channels) * weight.reshape(batch * count, 1)
    offset = torch.arange(batch, device=features.device).unsqueeze(1) * (rows * cols)
    index = (flat + offset).reshape(-1)
    total = features.new_zeros(batch * rows * cols, channels)
    total.index_add_(0, index, source)
    ones = features.new_zeros(batch * rows * cols, 1)
    ones.index_add_(0, index, weight.reshape(batch * count, 1))
    bev = total.view(batch, rows, cols, channels).permute(0, 3, 1, 2)
    count_map = ones.view(batch, rows, cols, 1).permute(0, 3, 1, 2).clamp(min=1.0)
    return bev / count_map


def ipm_sample(
    features: torch.Tensor,
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    image_hw: tuple[int, int],
    x_bound,
    y_bound,
) -> torch.Tensor:
    """Project (B, C, Hf, Wf) features onto the ground. Geometry is computed in fp32."""
    if features.ndim != 4:
        raise ValueError(f"features must be (B, C, H, W), got {tuple(features.shape)}")
    batch, channels, feat_h, feat_w = features.shape
    if intrinsics.shape != (batch, 3, 3):
        raise ValueError(f"intrinsics must be {(batch, 3, 3)}, got {tuple(intrinsics.shape)}")
    if extrinsics.shape != (batch, 4, 4):
        raise ValueError(f"extrinsics must be {(batch, 4, 4)}, got {tuple(extrinsics.shape)}")
    rows, cols = grid_size(x_bound, y_bound)
    feat = features.float()
    uv = feature_pixel_centers(feat_h, feat_w, image_hw, feat.device, torch.float32)
    uv = uv.unsqueeze(0).expand(batch, -1, -1, -1)
    xy, valid = pixels_to_ground(uv, intrinsics.float().unsqueeze(1).unsqueeze(1), extrinsics.float().unsqueeze(1).unsqueeze(1))
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    row = torch.floor((xy[..., 0] - x_min) / dx)
    col = torch.floor((xy[..., 1] - y_min) / dy)
    inside = valid & (row >= 0) & (col >= 0) & (row < rows) & (col < cols)
    row = row.clamp(0, rows - 1).to(torch.long)
    col = col.clamp(0, cols - 1).to(torch.long)
    flat_feat = feat.reshape(batch, channels, feat_h * feat_w)
    bev = scatter_mean(flat_feat, row.reshape(batch, -1), col.reshape(batch, -1), inside.reshape(batch, -1), rows, cols)
    return bev.to(dtype=features.dtype)
