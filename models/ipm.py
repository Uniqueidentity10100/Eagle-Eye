"""Inverse perspective mapping of image features onto the ego ground plane.

Backward IPM is the default. Each BEV cell center on z = 0 is projected into
the front camera with the stored ego_from_camera and the intrinsic, and
bilinear sampling reads the feature map there. Cells outside the image or
behind the camera are zero.

Forward IPM is the older splat, kept for comparison. Each feature-cell center
is a pinhole pixel. The ray is expressed in the ego frame with the same
extrinsic (ego_from_camera, OpenCV camera axes). The hit on z = 0 is binned
with the BEV grid: row grows with ego +x, column with ego +y. Rays that never
meet the ground in front of the camera are dropped. Several features in one
cell are averaged so the decoder sees a mean feature, not a sum that depends
on how many pixels landed there.

The forward splat covered only 54 of 1045 visible vehicle cells on the
four-sample overfit; backward IPM covers all 1045, which is why backward is
the default. Display flips of the BEV happen only in viewers, never here.
Camera frame is OpenCV (x right, y down, z forward). Phase 3 / Phase 2
images are 224x480, stride 8, feature map 28x60, grid +/-50 m at 0.5 m
= 200x200.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from data.geometry import grid_size


def pixels_to_ground(
    uv: torch.Tensor,
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersect image pixels with the ego ground plane z = 0.

    Used by forward IPM: each feature-pixel center becomes a camera ray,
    the ray is rotated into the lidar-keyframe ego with ego_from_camera,
    and the hit on z = 0 is returned in meters. Inverse intrinsics are
    applied as (u - cx) / fx and (v - cy) / fy rather than forming K^{-1}.

    Args:
        uv (torch.Tensor): Pixel coordinates (u, v) in the resized image,
            shape (..., 2). u grows right, v grows down, matching OpenCV.
        intrinsics (torch.Tensor): Pinhole K, shape (..., 3, 3),
            broadcastable to uv's leading shape. fx, fy, cx, cy are in
            pixels of the same resized image as uv.
        extrinsics (torch.Tensor): ego_from_camera, shape (..., 4, 4),
            broadcastable to uv. Camera frame is OpenCV; ego is x
            forward, y left, z up, meters.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Ego xy of shape (..., 2) in
        meters on z = 0, and a boolean mask of hits in front of the
        camera with a downward ray.

    Raises:
        ValueError: If uv does not end in 2.
    """
    if uv.shape[-1] != 2:
        raise ValueError(f"uv must end in 2, got {tuple(uv.shape)}")
    # Flatten first. A batched matmul would treat the last two uv dims as a
    # matrix, which silently rotates the wrong axis.
    leading = torch.broadcast_shapes(uv.shape[:-1], intrinsics.shape[:-2], extrinsics.shape[:-2])
    uv = uv.expand(*leading, 2)
    # K (..., 3, 3) and T (..., 4, 4) expand to the same leading shape as uv.
    intrinsics = intrinsics.expand(*leading, 3, 3)
    extrinsics = extrinsics.expand(*leading, 4, 4)
    count = uv.numel() // 2
    # (..., 2) -> (count, 2); (..., 3, 3) -> (count, 3, 3); (..., 4, 4) -> (count, 4, 4).
    uv_flat = uv.reshape(count, 2)
    intrinsics_flat = intrinsics.reshape(count, 3, 3)
    extrinsics_flat = extrinsics.reshape(count, 4, 4)
    ones = torch.ones(count, device=uv.device, dtype=uv.dtype)
    # Inverse pinhole at camera z = 1: x = (u - cx) / fx, y = (v - cy) / fy.
    # OpenCV: x right, y down, z forward. This is K^{-1} [u, v, 1] without
    # building the 3x3 inverse.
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
    # (count, 3, 3) @ (count, 3, 1) -> (count, 3, 1) -> (count, 3). Ray in ego.
    direction_ego = torch.bmm(rotation, direction_camera.unsqueeze(-1)).squeeze(-1)
    downward = direction_ego[:, 2]
    # Ground is below the camera, so a hit needs a downward ego-z component.
    valid = downward < -1e-6
    scale = torch.zeros_like(downward)
    # origin_z + scale * dir_z = 0  =>  scale = -origin_z / dir_z, meters along the ray.
    scale = torch.where(valid, -origin[:, 2] / downward, scale)
    # scale > 0 keeps the intersection in front of the camera, not behind it.
    valid = valid & (scale > 0)
    point = origin + scale.unsqueeze(-1) * direction_ego
    # (count, 2) -> (..., 2); mask (count,) -> leading shape.
    return point[:, :2].reshape(*leading, 2), valid.reshape(leading)


def ground_to_pixels(
    xy: torch.Tensor,
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project ego-ground points into the camera. Inverse of pixels_to_ground.

    xy is (..., 2) on z = 0. intrinsics is (..., 3, 3) and extrinsics is
    (..., 4, 4) ego_from_camera, broadcastable to xy. Returns pixel (u, v)
    and camera-frame depth. Depth is negative behind the camera. Callers that
    pass one extrinsic per point pay one inverse per point; the BEV sampler
    inverts the batch once itself.

    Args:
        xy (torch.Tensor): Ego-ground points, shape (..., 2), meters,
            x forward, y left, z assumed 0.
        intrinsics (torch.Tensor): Pinhole K, shape (..., 3, 3).
        extrinsics (torch.Tensor): ego_from_camera, shape (..., 4, 4).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Pixel (u, v) of shape (..., 2)
        and camera-frame depth z of shape (...), meters. Depth <= 0 is
        behind or on the camera plane.

    Raises:
        ValueError: If xy does not end in 2.
    """
    if xy.shape[-1] != 2:
        raise ValueError(f"xy must end in 2, got {tuple(xy.shape)}")
    leading = torch.broadcast_shapes(xy.shape[:-1], intrinsics.shape[:-2], extrinsics.shape[:-2])
    xy = xy.expand(*leading, 2)
    intrinsics = intrinsics.expand(*leading, 3, 3)
    extrinsics = extrinsics.expand(*leading, 4, 4)
    count = xy.numel() // 2
    # (..., 2) -> (count, 2) so each ground point is one row.
    xy_flat = xy.reshape(count, 2)
    intrinsics_flat = intrinsics.reshape(count, 3, 3)
    extrinsics_flat = extrinsics.reshape(count, 4, 4)
    zeros = torch.zeros(count, device=xy.device, dtype=xy.dtype)
    ones = torch.ones(count, device=xy.device, dtype=xy.dtype)
    # Homogeneous ego point on the ground: (x, y, 0, 1), meters.
    homo = torch.stack((xy_flat[:, 0], xy_flat[:, 1], zeros, ones), dim=-1)
    # Stored extrinsic is ego_from_camera; projection needs the inverse.
    camera_from_ego = torch.linalg.inv(extrinsics_flat)
    # (count, 4, 4) @ (count, 4, 1) -> (count, 4). Point in OpenCV camera.
    cam = torch.bmm(camera_from_ego, homo.unsqueeze(-1)).squeeze(-1)
    depth = cam[:, 2]
    # Near-zero depth would explode the divide; substitute 1 and let the
    # caller reject the point by the signed depth it still receives.
    safe = torch.where(depth.abs() > 1e-8, depth, torch.ones_like(depth))
    # Pinhole: u = fx * X / Z + cx, v = fy * Y / Z + cy.
    u = intrinsics_flat[:, 0, 0] * cam[:, 0] / safe + intrinsics_flat[:, 0, 2]
    v = intrinsics_flat[:, 1, 1] * cam[:, 1] / safe + intrinsics_flat[:, 1, 2]
    return torch.stack((u, v), dim=-1).reshape(*leading, 2), depth.reshape(leading)


def feature_pixel_centers(feat_h: int, feat_w: int, image_hw: tuple[int, int], device, dtype) -> torch.Tensor:
    """Pixel centers of a stride-reduced feature map, shape (Hf, Wf, 2) as (u, v).

    Each stride-8 feature cell covers an 8x8 image block. The sample is
    taken at the block center so forward IPM rays match the pixels that
    backward IPM later reads with grid_sample. Phase 3: Hf=28, Wf=60,
    image 224x480, first center at (u, v) = (4, 4).

    Args:
        feat_h (int): Feature-map height. Phase 3: 28.
        feat_w (int): Feature-map width. Phase 3: 60.
        image_hw (tuple[int, int]): Resized image (H, W) in pixels.
        device: Device for the returned tensor.
        dtype: Floating dtype for pixel coordinates.

    Returns:
        torch.Tensor: Centers of shape (feat_h, feat_w, 2) as (u, v)
        in image pixels.
    """
    image_h, image_w = image_hw
    # Cell i covers [i * stride, (i+1) * stride); center is (i + 0.5) * stride.
    rows = (torch.arange(feat_h, device=device, dtype=dtype) + 0.5) * (image_h / feat_h)
    cols = (torch.arange(feat_w, device=device, dtype=dtype) + 0.5) * (image_w / feat_w)
    # rows (Hf,), cols (Wf,) -> grid_v, grid_u each (Hf, Wf).
    grid_v, grid_u = torch.meshgrid(rows, cols, indexing="ij")
    # Stack as (u, v) so index 0 is the OpenCV horizontal axis.
    return torch.stack((grid_u, grid_v), dim=-1)


def scatter_mean(
    features: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    valid: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    """Average features into BEV cells. features is (B, C, N); row/col/valid are (B, N).

    Forward IPM can drop several stride-8 rays into one 0.5 m cell.
    Averaging keeps the decoder input independent of hit count. Invalid
    hits are written to index 0 with weight 0 so index_add stays in
    range and cell (0, 0) does not absorb them. Empty cells stay 0
    because the count map is clamped to at least 1.

    Args:
        features (torch.Tensor): Per-ray features, shape (B, C, N).
        row (torch.Tensor): BEV row index, shape (B, N), int. Row
            increases with ego forward (+x).
        col (torch.Tensor): BEV column index, shape (B, N), int. Column
            increases with ego left (+y).
        valid (torch.Tensor): Boolean mask, shape (B, N). False rays
            contribute nothing.
        rows (int): BEV height. Default grid: 200.
        cols (int): BEV width. Default grid: 200.

    Returns:
        torch.Tensor: Mean features of shape (B, C, rows, cols). Default
        (B, C, 200, 200).

    Raises:
        ValueError: If row, col, or valid is not (B, N) matching features.
    """
    batch, channels, count = features.shape
    if row.shape != (batch, count) or col.shape != row.shape or valid.shape != row.shape:
        raise ValueError("row, col, and valid must be (B, N) matching features")
    # Row-major BEV index: row grows with ego +x, column with ego +y.
    flat = row * cols + col
    # Invalid rays still need an in-range index; weight 0 drops them later.
    flat = torch.where(valid, flat, torch.zeros_like(flat))
    weight = valid.to(features.dtype)
    # (B, C, N) -> (B, N, C) -> (B*N, C), then zero invalid rows.
    source = features.permute(0, 2, 1).reshape(batch * count, channels) * weight.reshape(batch * count, 1)
    # Per-batch offset so index_add writes into a flat (B * rows * cols) canvas.
    offset = torch.arange(batch, device=features.device).unsqueeze(1) * (rows * cols)
    index = (flat + offset).reshape(-1)
    total = features.new_zeros(batch * rows * cols, channels)
    total.index_add_(0, index, source)
    ones = features.new_zeros(batch * rows * cols, 1)
    ones.index_add_(0, index, weight.reshape(batch * count, 1))
    # (B * rows * cols, C) -> (B, rows, cols, C) -> (B, C, rows, cols).
    bev = total.view(batch, rows, cols, channels).permute(0, 3, 1, 2)
    # Same reshape for counts; clamp so empty cells divide by 1 and stay 0.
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
    """Project (B, C, Hf, Wf) features onto the ground. Geometry is computed in fp32.

    Forward IPM, kept as model.ipm: forward. Each feature-pixel center is
    cast onto z = 0 and averaged into the BEV bin it hits. At stride 8
    this splat covered only 54 of 1045 visible vehicle cells on the
    four-sample overfit, which is why backward IPM is the default.
    Geometry runs in fp32 because AMP half/bf16 would jitter the ray-plane
    intersection.

    Args:
        features (torch.Tensor): Front-camera features, shape
            (B, C, Hf, Wf). Phase 2 default: (B, 64, 28, 60).
        intrinsics (torch.Tensor): Front-camera K, shape (B, 3, 3),
            pixels of the resized image.
        extrinsics (torch.Tensor): ego_from_camera, shape (B, 4, 4).
            Ego is the lidar keyframe.
        image_hw (tuple[int, int]): Resized image (H, W). Phase 2: (224, 480).
        x_bound: (x_min, x_max, dx) meters. Default (-50, 50, 0.5).
        y_bound: (y_min, y_max, dy) meters. Default (-50, 50, 0.5).

    Returns:
        torch.Tensor: BEV features of shape (B, C, rows, cols), default
        (B, C, 200, 200), same dtype as features. Row increases with ego
        +x, column with ego +y.

    Raises:
        ValueError: If features, intrinsics, or extrinsics have the wrong shape.
    """
    if features.ndim != 4:
        raise ValueError(f"features must be (B, C, H, W), got {tuple(features.shape)}")
    batch, channels, feat_h, feat_w = features.shape
    if intrinsics.shape != (batch, 3, 3):
        raise ValueError(f"intrinsics must be {(batch, 3, 3)}, got {tuple(intrinsics.shape)}")
    if extrinsics.shape != (batch, 4, 4):
        raise ValueError(f"extrinsics must be {(batch, 4, 4)}, got {tuple(extrinsics.shape)}")
    rows, cols = grid_size(x_bound, y_bound)
    # fp32 geometry: ray-plane hits are unstable in AMP reduced precision.
    feat = features.float()
    uv = feature_pixel_centers(feat_h, feat_w, image_hw, feat.device, torch.float32)
    # (Hf, Wf, 2) -> (1, Hf, Wf, 2) -> (B, Hf, Wf, 2). Same pixels, every batch item.
    uv = uv.unsqueeze(0).expand(batch, -1, -1, -1)
    # Unsqueeze K/T to (B, 1, 1, 3, 3) and (B, 1, 1, 4, 4) so they broadcast over Hf, Wf.
    xy, valid = pixels_to_ground(uv, intrinsics.float().unsqueeze(1).unsqueeze(1), extrinsics.float().unsqueeze(1).unsqueeze(1))
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    # Bin i covers [min + i * size, min + (i+1) * size). Row from ego x, col from ego y.
    row = torch.floor((xy[..., 0] - x_min) / dx)
    col = torch.floor((xy[..., 1] - y_min) / dy)
    inside = valid & (row >= 0) & (col >= 0) & (row < rows) & (col < cols)
    # Clamp so scatter indices stay in range; inside still zeros the misses.
    row = row.clamp(0, rows - 1).to(torch.long)
    col = col.clamp(0, cols - 1).to(torch.long)
    # (B, C, Hf, Wf) -> (B, C, Hf*Wf) to match scatter_mean's (B, C, N).
    flat_feat = feat.reshape(batch, channels, feat_h * feat_w)
    bev = scatter_mean(flat_feat, row.reshape(batch, -1), col.reshape(batch, -1), inside.reshape(batch, -1), rows, cols)
    return bev.to(dtype=features.dtype)


def ipm_backward(
    features: torch.Tensor,
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    image_hw: tuple[int, int],
    x_bound,
    y_bound,
) -> torch.Tensor:
    """Sample features at each BEV cell center. Geometry is computed in fp32.

    The feature map covers the image at a uniform stride, so an image-pixel
    (u, v) in the same coordinates as feature_pixel_centers is
    ``(u / width * 2 - 1, v / height * 2 - 1)`` under grid_sample's
    align_corners=False. Cells with camera depth <= 0, or a projection
    outside the image, are exactly zero.

    Default projection (model.ipm: backward). Each of the 200x200 cell
    centers on z = 0 is mapped into the front camera, so every visible
    vehicle cell can read a feature. The older forward splat covered
    only 54 of 1045 visible vehicle cells; this sampler covers all 1045.

    Args:
        features (torch.Tensor): Front-camera features, shape
            (B, C, Hf, Wf). Phase 2 default: (B, 64, 28, 60).
        intrinsics (torch.Tensor): Front-camera K, shape (B, 3, 3).
        extrinsics (torch.Tensor): ego_from_camera, shape (B, 4, 4),
            lidar-keyframe ego.
        image_hw (tuple[int, int]): Resized image (H, W). Phase 2: (224, 480).
        x_bound: (x_min, x_max, dx) meters. Default (-50, 50, 0.5).
        y_bound: (y_min, y_max, dy) meters. Default (-50, 50, 0.5).

    Returns:
        torch.Tensor: BEV features of shape (B, C, rows, cols), default
        (B, C, 200, 200), same dtype as features. Cells behind the
        camera or outside the image are 0. Row increases with ego +x,
        column with ego +y.

    Raises:
        ValueError: If features, K, T, or image size is invalid.
    """
    if features.ndim != 4:
        raise ValueError(f"features must be (B, C, H, W), got {tuple(features.shape)}")
    batch, _channels, _feat_h, _feat_w = features.shape
    if intrinsics.shape != (batch, 3, 3):
        raise ValueError(f"intrinsics must be {(batch, 3, 3)}, got {tuple(intrinsics.shape)}")
    if extrinsics.shape != (batch, 4, 4):
        raise ValueError(f"extrinsics must be {(batch, 4, 4)}, got {tuple(extrinsics.shape)}")
    rows, cols = grid_size(x_bound, y_bound)
    image_h, image_w = (int(image_hw[0]), int(image_hw[1]))
    if image_h < 1 or image_w < 1:
        raise ValueError(f"image size must be positive, got {image_hw}")
    feat = features.float()
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    # Cell i center is min + (i + 0.5) * size, meters. Row i is ego x, col j is ego y.
    x = x_min + (torch.arange(rows, device=feat.device, dtype=torch.float32) + 0.5) * dx
    y = y_min + (torch.arange(cols, device=feat.device, dtype=torch.float32) + 0.5) * dy
    # x (rows,), y (cols,) -> xx, yy each (rows, cols). indexing ij keeps row = ego x.
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    # (rows, cols) x/y/0/1 stacked on dim 0 -> (4, rows, cols) -> (4, rows*cols).
    homo = torch.stack((xx, yy, torch.zeros_like(xx), torch.ones_like(xx)), dim=0).view(4, -1)
    # Invert once per batch item. Stored T is ego_from_camera.
    camera_from_ego = torch.linalg.inv(extrinsics.float())
    # (B, 4, 4) @ (1, 4, rows*cols) -> (B, 4, rows*cols). OpenCV camera points.
    cam = camera_from_ego @ homo.unsqueeze(0)
    depth = cam[:, 2, :]
    in_front = depth > 1e-4
    # Dummy depth 1 keeps u, v finite for cells that the inside mask will zero.
    safe = torch.where(in_front, depth, torch.ones_like(depth))
    # Unsqueeze fx/cx from (B,) to (B, 1) to broadcast over rows*cols.
    u = intrinsics[:, 0, 0].unsqueeze(1).float() * cam[:, 0, :] / safe + intrinsics[:, 0, 2].unsqueeze(1).float()
    v = intrinsics[:, 1, 1].unsqueeze(1).float() * cam[:, 1, :] / safe + intrinsics[:, 1, 2].unsqueeze(1).float()
    inside = in_front & (u >= 0.0) & (v >= 0.0) & (u < image_w) & (v < image_h)
    # Finite coordinates for cells we are about to zero out. grid_sample
    # must not see NaN/Inf from a behind-camera projection.
    u = torch.where(inside, u, torch.zeros_like(u))
    v = torch.where(inside, v, torch.zeros_like(v))
    # align_corners=False: pixel 0 maps near -1, pixel W maps to +1.
    norm_x = u / float(image_w) * 2.0 - 1.0
    norm_y = v / float(image_h) * 2.0 - 1.0
    # (B, rows*cols) x/y -> (B, rows, cols, 2) with (norm_u, norm_v) last.
    grid = torch.stack((norm_x, norm_y), dim=-1).view(batch, rows, cols, 2)
    # Features (B, C, Hf, Wf) sampled onto BEV (B, C, rows, cols).
    sampled = F.grid_sample(feat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    # inside (B, rows*cols) -> (B, 1, rows, cols) so out-of-view cells are exactly 0.
    return (sampled * inside.view(batch, 1, rows, cols).to(sampled.dtype)).to(dtype=features.dtype)
