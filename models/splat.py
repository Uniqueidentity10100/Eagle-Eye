"""Splat frustum features onto an ego-centric BEV grid.

Feature pixels are unprojected with the camera intrinsics and the depth
bins, then mapped into the reference ego frame with the extrinsic. Points
are summed into the configured x/y cells (200 by 200 for the default
bounds). Cells no ray hits stay zero.

This is the Splat in Lift-Splat-Shoot. Unlike forward IPM, LSS sums
rather than averages, because each pixel already distributed its context
across depth bins that sum to 1. Height is discarded after the xy bin:
the BEV is a column collapse. Stored layout is row increasing with ego
forward (+x) and column increasing with ego left (+y). Viewers flip
that grid; this module does not. Camera frame is OpenCV (x right, y
down, z forward). Extrinsics are ego_from_camera into the lidar-keyframe
ego. Phase 3: image 224x480, feature map 28x60, 44 depth bins with
centers 1.5 .. 44.5 m, grid +/-50 m at 0.5 m = 200x200, channels 64.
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
    """Unproject stride-8 pixels at every depth bin into the ego frame.

    Inverse intrinsics place each feature-pixel center on the camera ray
    at camera-frame z equal to the bin center (not Euclidean range).
    ego_from_camera then maps that OpenCV point into the lidar-keyframe
    ego, meters. The same pixel centers as IPM are used so a feature
    cell corresponds to the same image location in both models.

    Args:
        intrinsics (torch.Tensor): Per-camera K, shape (B, N_cams, 3, 3),
            pixels of the resized image.
        extrinsics (torch.Tensor): ego_from_camera, shape
            (B, N_cams, 4, 4). Ego is the lidar keyframe, meters.
        depth_bins (torch.Tensor): Bin centers, shape (D,), meters of
            camera-frame z. Phase 3: 44 values 1.5 .. 44.5.
        feature_hw (tuple[int, int]): Feature map (Hf, Wf). Phase 3: (28, 60).
        image_hw (tuple[int, int]): Resized image (H, W). Phase 3: (224, 480).

    Returns:
        torch.Tensor: Ego-frame points with shape (B, N_cams, D, Hf, Wf, 3),
        meters, x forward, y left, z up. Phase 3 example:
        (B, 6, 44, 28, 60, 3).
    """
    feat_h, feat_w = feature_hw
    image_h, image_w = image_hw
    batch, cameras, _, _ = intrinsics.shape
    bins = int(depth_bins.shape[0])
    device = intrinsics.device
    dtype = intrinsics.dtype
    # Same block-center pixels as feature_pixel_centers. Phase 3 first
    # center is (u, v) = (4, 4) on the 224x480 image.
    rows = (torch.arange(feat_h, device=device, dtype=dtype) + 0.5) * (image_h / feat_h)
    cols = (torch.arange(feat_w, device=device, dtype=dtype) + 0.5) * (image_w / feat_w)
    # rows (Hf,), cols (Wf,) -> grid_v, grid_u each (Hf, Wf).
    grid_v, grid_u = torch.meshgrid(rows, cols, indexing="ij")
    # (B, N) -> (B, N, 1, 1, 1) so fx/fy/cx/cy broadcast over D, Hf, Wf.
    fx = intrinsics[:, :, 0, 0][:, :, None, None, None]
    fy = intrinsics[:, :, 1, 1][:, :, None, None, None]
    cx = intrinsics[:, :, 0, 2][:, :, None, None, None]
    cy = intrinsics[:, :, 1, 2][:, :, None, None, None]
    # (Hf, Wf) -> (1, 1, 1, Hf, Wf).
    uu = grid_u.view(1, 1, 1, feat_h, feat_w)
    vv = grid_v.view(1, 1, 1, feat_h, feat_w)
    # (D,) -> (1, 1, D, 1, 1). Depth is camera-frame z, meters.
    depth = depth_bins.view(1, 1, bins, 1, 1).to(dtype=dtype)
    # Inverse pinhole: X = (u - cx) * Z / fx, Y = (v - cy) * Z / fy.
    # Result x, y broadcast to (B, N, D, Hf, Wf).
    x = (uu - cx) * depth / fx
    y = (vv - cy) * depth / fy
    z = depth.expand(batch, cameras, bins, feat_h, feat_w)
    ones = torch.ones_like(z)
    # Stack OpenCV homogeneous points: (B, N, D, Hf, Wf, 4).
    camera = torch.stack([x, y, z, ones], dim=-1)
    # (B, N, 4, 4) -> (B, N, 1, 1, 1, 4, 4) to broadcast over D, Hf, Wf.
    transform = extrinsics.view(batch, cameras, 1, 1, 1, 4, 4)
    # T @ p: (..., 4, 4) @ (..., 4, 1) -> (..., 4, 1) -> (..., 4).
    ego = torch.matmul(transform, camera.unsqueeze(-1)).squeeze(-1)
    return ego[..., :3]


def splat_to_bev(
    features: torch.Tensor,
    points: torch.Tensor,
    x_bound,
    y_bound,
) -> torch.Tensor:
    """Sum frustum features into BEV cells.

    Each lifted feature is added to the cell that contains its ego xy.
    Out-of-grid points are multiplied by zero and clamped onto a dummy
    index so scatter_add stays in range. Several cameras and depth bins
    that land in one cell add together. Empty cells stay zero.

    Args:
        features (torch.Tensor): Lifted frustum, shape
            (B, N_cams, C, D, Hf, Wf). Phase 3: (B, 6, 64, 44, 28, 60).
        points (torch.Tensor): Ego xyz from frustum_points, shape
            (B, N_cams, D, Hf, Wf, 3), meters.
        x_bound: (x_min, x_max, dx) meters. Default (-50, 50, 0.5).
        y_bound: (y_min, y_max, dy) meters. Default (-50, 50, 0.5).

    Returns:
        torch.Tensor: BEV canvas of shape (B, C, rows, cols). Default
        (B, C, 200, 200). Row increases with ego +x, column with ego +y.

    Raises:
        ValueError: If points spatial shape does not match features.
    """
    batch, cameras, channels, bins, height, width = features.shape
    if points.shape[:5] != (batch, cameras, bins, height, width) or points.shape[-1] != 3:
        raise ValueError(
            f"points shape {tuple(points.shape)} does not match features {tuple(features.shape)}"
        )
    rows, cols = grid_size(x_bound, y_bound)
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    # Bin i covers [min + i * size, min + (i+1) * size). Row from ego x, col from ego y.
    row = torch.floor((points[..., 0] - x_min) / dx).long()
    col = torch.floor((points[..., 1] - y_min) / dy).long()
    valid = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    # (B, N, C, D, H, W) -> (B, C, N, D, H, W) -> (B, C, N*D*H*W).
    flat = features.permute(0, 2, 1, 3, 4, 5).reshape(batch, channels, -1)
    # valid (B, N, D, H, W) -> (B, 1, N*D*H*W). Out-of-grid features become 0.
    flat = flat * valid.reshape(batch, 1, -1).to(flat.dtype)
    # Clamp dummy indices for the zeroed misses so scatter_add stays in range.
    row = row.reshape(batch, -1).clamp(0, rows - 1)
    col = col.reshape(batch, -1).clamp(0, cols - 1)
    # Row-major BEV index, then (B, P) -> (B, 1, P) -> (B, C, P).
    index = (row * cols + col).unsqueeze(1).expand(batch, channels, -1)
    canvas = flat.new_zeros(batch, channels, rows * cols)
    canvas = canvas.scatter_add(2, index, flat)
    # (B, C, rows*cols) -> (B, C, rows, cols).
    return canvas.view(batch, channels, rows, cols)


class Splat(nn.Module):
    """Unproject lifted frustum features and sum them onto the ego BEV grid.

    Holds the x/y bounds so LiftSplatShoot can pass camera geometry at
    forward time. Default bounds produce a 200x200 grid at 0.5 m.
    """

    def __init__(self, x_bound, y_bound) -> None:
        """Store BEV bounds and the resulting row/column counts.

        Args:
            x_bound: (x_min, x_max, dx) meters, ego forward. Default
                (-50.0, 50.0, 0.5) -> 200 rows.
            y_bound: (y_min, y_max, dy) meters, ego left. Default
                (-50.0, 50.0, 0.5) -> 200 columns.
        """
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
        """Splat a multi-camera frustum onto the BEV grid.

        Args:
            features (torch.Tensor): Lifted features, shape
                (B, N_cams, C, D, Hf, Wf). Phase 3: (B, 6, 64, 44, 28, 60).
            intrinsics (torch.Tensor): Shape (B, N_cams, 3, 3).
            extrinsics (torch.Tensor): ego_from_camera, shape
                (B, N_cams, 4, 4), lidar-keyframe ego.
            depth_bins (torch.Tensor): Bin centers, shape (D,), meters.
                Phase 3: 44 centers 1.5 .. 44.5.
            image_hw (tuple[int, int]): Resized image (H, W). Phase 3:
                (224, 480). Needed to place feature pixels in image space.

        Returns:
            torch.Tensor: BEV features of shape (B, C, rows, cols),
            default (B, 64, 200, 200).
        """
        _, _, _, _, height, width = features.shape
        points = frustum_points(
            intrinsics,
            extrinsics,
            depth_bins,
            (height, width),
            image_hw,
        )
        return splat_to_bev(features, points, self.x_bound, self.y_bound)
