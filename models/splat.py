"""Splat frustum features onto an ego-centric BEV grid.

Feature pixels are unprojected with the camera intrinsics and the depth
bins, then mapped into the reference ego frame with the extrinsic. Points
are summed into the configured x/y cells (200 by 200 for the default
bounds). Cells no ray hits stay zero.

The default sum is scatter_add. index_add, a sorted cumsum, and a
sort-then-scatter path are opt-in. They write the same cells. Floating
point addition order can differ, so a match is checked with a tolerance.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from data.geometry import grid_size

SPLAT_METHODS = ("scatter_add", "index_add", "cumsum", "sort_scatter")


def feature_pixel_centers(
    feature_hw: tuple[int, int],
    image_hw: tuple[int, int],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Image-plane (v, u) of each feature-pixel center. Shape (H, W)."""
    feat_h, feat_w = feature_hw
    image_h, image_w = image_hw
    rows = (torch.arange(feat_h, device=device, dtype=dtype) + 0.5) * (image_h / feat_h)
    cols = (torch.arange(feat_w, device=device, dtype=dtype) + 0.5) * (image_w / feat_w)
    grid_v, grid_u = torch.meshgrid(rows, cols, indexing="ij")
    return grid_v, grid_u


def frustum_points(
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    depth_bins: torch.Tensor,
    feature_hw: tuple[int, int],
    image_hw: tuple[int, int],
    pixel_grid: tuple[torch.Tensor, torch.Tensor] | None = None,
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
            pixel_grid,
        )


def _frustum_points_fp32(
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    depth_bins: torch.Tensor,
    feature_hw: tuple[int, int],
    image_hw: tuple[int, int],
    pixel_grid: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    feat_h, feat_w = feature_hw
    image_h, image_w = image_hw
    batch, cameras, _, _ = intrinsics.shape
    bins = int(depth_bins.shape[0])
    device = intrinsics.device
    dtype = torch.float32
    if pixel_grid is None:
        grid_v, grid_u = feature_pixel_centers((feat_h, feat_w), (image_h, image_w), device, dtype)
    else:
        grid_v, grid_u = pixel_grid
        if tuple(grid_v.shape) != (feat_h, feat_w) or tuple(grid_u.shape) != (feat_h, feat_w):
            raise ValueError(
                f"pixel grid {tuple(grid_v.shape)} does not match feature size {(feat_h, feat_w)}"
            )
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


def _bev_ranks(
    points: torch.Tensor,
    x_bound,
    y_bound,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    rows, cols = grid_size(x_bound, y_bound)
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    device_type = "cuda" if points.device.type == "cuda" else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        xy = points.float()
        row = torch.floor((xy[..., 0] - x_min) / dx).long()
        col = torch.floor((xy[..., 1] - y_min) / dy).long()
    valid = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    return row, col, valid, rows, cols


def _flat_features(features: torch.Tensor) -> torch.Tensor:
    batch, cameras, channels, bins, height, width = features.shape
    return features.permute(0, 2, 1, 3, 4, 5).reshape(batch, channels, -1)


def splat_scatter_add(
    features: torch.Tensor,
    points: torch.Tensor,
    x_bound,
    y_bound,
) -> torch.Tensor:
    """Default splat. Invalid points are zeroed and clamped onto cell 0."""
    batch, cameras, channels, bins, height, width = features.shape
    row, col, valid, rows, cols = _bev_ranks(points, x_bound, y_bound)
    flat = _flat_features(features)
    flat = flat * valid.reshape(batch, 1, -1).to(flat.dtype)
    row = row.reshape(batch, -1).clamp(0, rows - 1)
    col = col.reshape(batch, -1).clamp(0, cols - 1)
    index = (row * cols + col).unsqueeze(1).expand(batch, channels, -1)
    canvas = flat.new_zeros(batch, channels, rows * cols)
    canvas = canvas.scatter_add(2, index, flat)
    return canvas.view(batch, channels, rows, cols)


def splat_index_add(
    features: torch.Tensor,
    points: torch.Tensor,
    x_bound,
    y_bound,
) -> torch.Tensor:
    """Same sum as scatter_add, written with index_add on a flat canvas."""
    batch, _cameras, channels, _bins, _height, _width = features.shape
    row, col, valid, rows, cols = _bev_ranks(points, x_bound, y_bound)
    flat = _flat_features(features)
    flat = flat * valid.reshape(batch, 1, -1).to(flat.dtype)
    row = row.reshape(batch, -1).clamp(0, rows - 1)
    col = col.reshape(batch, -1).clamp(0, cols - 1)
    cell = row * cols + col
    batch_offset = torch.arange(batch, device=features.device).view(batch, 1) * (rows * cols)
    index = (cell + batch_offset).reshape(-1)
    source = flat.permute(0, 2, 1).reshape(-1, channels)
    canvas = flat.new_zeros(batch * rows * cols, channels)
    canvas.index_add_(0, index, source)
    return canvas.view(batch, rows * cols, channels).permute(0, 2, 1).reshape(batch, channels, rows, cols)


def splat_cumsum(
    features: torch.Tensor,
    points: torch.Tensor,
    x_bound,
    y_bound,
) -> torch.Tensor:
    """Sort by BEV cell, cumsum, then take interval sums.

    This is the Lift-Splat-Shoot prefix-sum trick. Invalid points are
    zeroed and ranked into a dump bin past the last cell, so the path
    never boolean-indexes a variable-length subset. Interval ends use a
    dense write into that extra bin, which is then dropped.
    """
    batch, _cameras, channels, _bins, _height, _width = features.shape
    row, col, valid, rows, cols = _bev_ranks(points, x_bound, y_bound)
    flat = _flat_features(features)
    flat = flat * valid.reshape(batch, 1, -1).to(flat.dtype)
    n_cells = rows * cols
    ranks = (row.clamp(0, rows - 1) * cols + col.clamp(0, cols - 1)).reshape(batch, -1)
    ranks = torch.where(valid.reshape(batch, -1), ranks, ranks.new_full((), n_cells))
    canvases = []
    for batch_index in range(batch):
        order = torch.argsort(ranks[batch_index])
        sorted_ranks = ranks[batch_index, order]
        sorted_feats = flat[batch_index][:, order]
        prefix = torch.cumsum(sorted_feats, dim=1)
        n_points = int(sorted_ranks.shape[0])
        ends = torch.ones(n_points, dtype=torch.bool, device=sorted_ranks.device)
        starts = torch.ones(n_points, dtype=torch.bool, device=sorted_ranks.device)
        if n_points > 1:
            rank_change = sorted_ranks[:-1] != sorted_ranks[1:]
            ends[:-1] = rank_change
            starts[1:] = rank_change
        positions = torch.arange(n_points, device=sorted_ranks.device)
        start_pos = torch.where(starts, positions, torch.zeros_like(positions))
        start_pos = torch.cummax(start_pos, dim=0).values
        prev_index = (start_pos - 1).clamp(min=0)
        prefix_before = prefix[:, prev_index]
        prefix_before = torch.where(start_pos.view(1, -1) > 0, prefix_before, torch.zeros_like(prefix_before))
        interval = prefix - prefix_before
        write = torch.where(ends.view(1, -1), interval, torch.zeros_like(interval))
        canvas = flat.new_zeros(channels, n_cells + 1)
        canvas.scatter_add_(1, sorted_ranks.unsqueeze(0).expand(channels, -1), write)
        canvases.append(canvas[:, :n_cells])
    return torch.stack(canvases, dim=0).view(batch, channels, rows, cols)


def splat_sort_scatter(
    features: torch.Tensor,
    points: torch.Tensor,
    x_bound,
    y_bound,
) -> torch.Tensor:
    """Sort by cell index, then scatter_add. Same cells as the default sum."""
    batch, _cameras, channels, _bins, _height, _width = features.shape
    row, col, valid, rows, cols = _bev_ranks(points, x_bound, y_bound)
    flat = _flat_features(features)
    flat = flat * valid.reshape(batch, 1, -1).to(flat.dtype)
    ranks = (row.reshape(batch, -1).clamp(0, rows - 1) * cols + col.reshape(batch, -1).clamp(0, cols - 1))
    canvas = flat.new_zeros(batch, channels, rows * cols)
    for batch_index in range(batch):
        order = torch.argsort(ranks[batch_index])
        sorted_index = ranks[batch_index, order].unsqueeze(0).expand(channels, -1)
        canvas[batch_index].scatter_add_(1, sorted_index, flat[batch_index][:, order])
    return canvas.view(batch, channels, rows, cols)


def splat_to_bev(
    features: torch.Tensor,
    points: torch.Tensor,
    x_bound,
    y_bound,
    method: str = "scatter_add",
) -> torch.Tensor:
    """Sum features into BEV cells. features is (B, N, C, D, H, W), points (B, N, D, H, W, 3)."""
    batch, cameras, channels, bins, height, width = features.shape
    if points.shape[:5] != (batch, cameras, bins, height, width) or points.shape[-1] != 3:
        raise ValueError(
            f"points shape {tuple(points.shape)} does not match features {tuple(features.shape)}"
        )
    if method not in SPLAT_METHODS:
        raise ValueError(f"splat method must be one of {SPLAT_METHODS}, got {method}")
    if method == "scatter_add":
        return splat_scatter_add(features, points, x_bound, y_bound)
    if method == "index_add":
        return splat_index_add(features, points, x_bound, y_bound)
    if method == "cumsum":
        return splat_cumsum(features, points, x_bound, y_bound)
    return splat_sort_scatter(features, points, x_bound, y_bound)


class Splat(nn.Module):
    def __init__(
        self,
        x_bound,
        y_bound,
        method: str = "scatter_add",
        cache_frustum_grid: bool = False,
    ) -> None:
        super().__init__()
        if method not in SPLAT_METHODS:
            raise ValueError(f"splat method must be one of {SPLAT_METHODS}, got {method}")
        self.x_bound = tuple(float(value) for value in x_bound)
        self.y_bound = tuple(float(value) for value in y_bound)
        rows, cols = grid_size(self.x_bound, self.y_bound)
        self.rows = rows
        self.cols = cols
        self.method = method
        self.cache_frustum_grid = bool(cache_frustum_grid)
        self._pixel_grid_key: tuple | None = None
        self._pixel_grid: tuple[torch.Tensor, torch.Tensor] | None = None

    def _cached_pixel_grid(
        self,
        feature_hw: tuple[int, int],
        image_hw: tuple[int, int],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not self.cache_frustum_grid:
            return None
        key = (feature_hw, image_hw, str(device), "fp32")
        if self._pixel_grid is None or self._pixel_grid_key != key:
            self._pixel_grid = feature_pixel_centers(feature_hw, image_hw, device, torch.float32)
            self._pixel_grid_key = key
        return self._pixel_grid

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
            pixel_grid=self._cached_pixel_grid((height, width), image_hw, features.device),
        )
        return splat_to_bev(features, points, self.x_bound, self.y_bound, method=self.method)
