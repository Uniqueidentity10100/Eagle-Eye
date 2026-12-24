"""Front-camera ground wedge, shared by the alignment figure and the visible-region IoU.

The wedge is the ground between the left and right image-border rays, in front
of the camera, out to 50 m from the ego. tools/visualize_alignment.py draws
those same two borders. Cells outside the wedge are in the label but not in
this camera, so full-grid IoU and visible-region IoU answer different
questions. Full-grid IoU stays the headline number.

Phase 2 uses this front wedge. Phase 3 unions the six camera wedges.
The stored mask uses BEV row = ego forward and column = ego left.
"""

from __future__ import annotations

import numpy as np
import torch

from data.geometry import grid_size
from models.ipm import pixels_to_ground


def ground_border(
    u: float,
    image_h: int,
    intrinsic: torch.Tensor,
    extrinsic: torch.Tensor,
    x_bound,
    y_bound,
) -> np.ndarray:
    """Ego-xy hits along one image column, from the bottom of the image toward the horizon.

    Sampling stops at the first ray that misses z = 0 or leaves the BEV square.
    Returns shape (N, 2). N is 0 when that column never meets the ground inside the grid.

    Args:
        u (float): Image column to sample.
        image_h (int): Image height in pixels.
        intrinsic (torch.Tensor): Camera intrinsic of shape ``(3, 3)``.
        extrinsic (torch.Tensor): ``ego_from_camera`` of shape ``(4, 4)``.
        x_bound: ``[min, max, step]`` along ego forward.
        y_bound: ``[min, max, step]`` along ego left.

    Returns:
        np.ndarray: Ground hits of shape ``(N, 2)`` in ego xy.
    """
    steps = 96
    rows = torch.linspace(float(image_h - 1), 0.0, steps, device=intrinsic.device, dtype=intrinsic.dtype)
    cols = torch.full((steps,), float(u), device=intrinsic.device, dtype=intrinsic.dtype)
    xy, valid = pixels_to_ground(torch.stack((cols, rows), dim=-1), intrinsic, extrinsic)
    points = xy.detach().cpu().numpy()
    ok = valid.detach().cpu().numpy()
    x_min, x_max, _dx = (float(value) for value in x_bound)
    y_min, y_max, _dy = (float(value) for value in y_bound)
    kept: list[np.ndarray] = []
    started = False
    for point, hit in zip(points, ok):
        inside = bool(hit) and x_min <= float(point[0]) <= x_max and y_min <= float(point[1]) <= y_max
        if inside:
            kept.append(np.asarray(point, dtype=np.float64))
            started = True
        elif started:
            break
    if not kept:
        return np.zeros((0, 2), dtype=np.float64)
    return np.stack(kept, axis=0)


def _ground_line(u: float, image_h: int, intrinsic: torch.Tensor, extrinsic: torch.Tensor) -> tuple[np.ndarray, np.ndarray] | None:
    """Two ground hits of one image column, near then far. None if that column misses z = 0.

    The near and far hits define one border ray of the ground wedge.

    Args:
        u (float): Image column to sample.
        image_h (int): Image height in pixels.
        intrinsic (torch.Tensor): Camera intrinsic of shape ``(3, 3)``.
        extrinsic (torch.Tensor): ``ego_from_camera`` of shape ``(4, 4)``.

    Returns:
        tuple[np.ndarray, np.ndarray] | None: Near and far ego-xy hits, or
        None when fewer than two samples meet the ground.
    """
    rows = torch.linspace(float(image_h - 1), 0.0, 24, device=intrinsic.device, dtype=intrinsic.dtype)
    cols = torch.full((24,), float(u), device=intrinsic.device, dtype=intrinsic.dtype)
    xy, valid = pixels_to_ground(torch.stack((cols, rows), dim=-1), intrinsic, extrinsic)
    hits = xy.detach().cpu().numpy()[valid.detach().cpu().numpy()]
    if len(hits) < 2:
        return None
    return hits[0].astype(np.float64), hits[-1].astype(np.float64)


def _cross(origin: np.ndarray, toward: np.ndarray, point: np.ndarray) -> np.ndarray:
    """2D cross product of ``toward - origin`` with ``point - origin``.

    The sign tells which side of a wedge border a cell center lies on.

    Args:
        origin (np.ndarray): Line start in ego xy, shape ``(2,)``.
        toward (np.ndarray): Line end in ego xy, shape ``(2,)``.
        point (np.ndarray): Query point or grid of points with last dim 2.

    Returns:
        np.ndarray: Signed cross product, scalar or matching the query grid.
    """
    direction = toward - origin
    delta = point - origin
    return direction[0] * delta[..., 1] - direction[1] * delta[..., 0]


def frustum_mask(
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    image_hw: tuple[int, int],
    x_bound,
    y_bound,
    max_range: float = 50.0,
) -> torch.Tensor:
    """Boolean BEV mask of cell centers in the ground wedge and within max_range of the ego.

    The wedge is the pair of ground lines through the left and right image borders.
    A cell is kept when its center is between those lines, in front of the camera,
    and no farther than max_range meters from the origin. intrinsics is (3, 3) or
    (B, 3, 3). extrinsics is (4, 4) or (B, 4, 4), ego_from_camera. Returns bool
    (B, rows, cols) on the extrinsics device.

    Phase 2 visible IoU uses this front wedge. Full-grid IoU remains the headline.

    Args:
        intrinsics (torch.Tensor): ``(3, 3)`` or ``(B, 3, 3)``.
        extrinsics (torch.Tensor): ``(4, 4)`` or ``(B, 4, 4)``, ego_from_camera.
        image_hw (tuple[int, int]): Image ``(height, width)``.
        x_bound: ``[min, max, step]`` along ego forward.
        y_bound: ``[min, max, step]`` along ego left.
        max_range (float): Ego-radius cutoff in meters. Default 50.

    Returns:
        torch.Tensor: Bool mask of shape ``(B, rows, cols)``.
    """
    if intrinsics.ndim == 2:
        intrinsics = intrinsics.unsqueeze(0)
    if extrinsics.ndim == 2:
        extrinsics = extrinsics.unsqueeze(0)
    if intrinsics.shape[0] != extrinsics.shape[0]:
        raise ValueError(
            f"intrinsics batch {intrinsics.shape[0]} does not match extrinsics batch {extrinsics.shape[0]}"
        )
    if float(max_range) <= 0.0:
        raise ValueError(f"max_range must be positive, got {max_range}")
    rows, cols = grid_size(x_bound, y_bound)
    x_min, _x_max, dx = (float(value) for value in x_bound)
    y_min, _y_max, dy = (float(value) for value in y_bound)
    x_center = x_min + (np.arange(rows) + 0.5) * dx
    y_center = y_min + (np.arange(cols) + 0.5) * dy
    xx, yy = np.meshgrid(x_center, y_center, indexing="ij")
    centers = np.stack([xx, yy], axis=-1)
    radius = np.hypot(xx, yy)
    image_h, image_w = (int(image_hw[0]), int(image_hw[1]))
    masks = []
    for intrinsic, extrinsic in zip(intrinsics, extrinsics):
        left = _ground_line(0.0, image_h, intrinsic, extrinsic)
        right = _ground_line(float(image_w - 1), image_h, intrinsic, extrinsic)
        center_line = _ground_line(0.5 * (image_w - 1), image_h, intrinsic, extrinsic)
        if left is None or right is None or center_line is None:
            masks.append(torch.zeros((rows, cols), dtype=torch.bool))
            continue
        left_sign = float(_cross(left[0], left[1], center_line[0]))
        right_sign = float(_cross(right[0], right[1], center_line[0]))
        left_cross = _cross(left[0], left[1], centers)
        right_cross = _cross(right[0], right[1], centers)
        between = (left_cross * left_sign >= 0.0) & (right_cross * right_sign >= 0.0)
        flat = centers.reshape(-1, 2)
        homo = np.concatenate([flat, np.zeros((flat.shape[0], 1)), np.ones((flat.shape[0], 1))], axis=1)
        camera_from_ego = np.linalg.inv(extrinsic.detach().cpu().numpy().astype(np.float64))
        depth = (camera_from_ego @ homo.T)[2].reshape(rows, cols)
        inside = between & (depth > 0.1) & (radius <= float(max_range) + 1e-6)
        masks.append(torch.from_numpy(np.ascontiguousarray(inside)))
    return torch.stack(masks, dim=0).to(device=extrinsics.device)


def surround_mask(
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    image_hw: tuple[int, int],
    x_bound,
    y_bound,
    max_range: float = 50.0,
) -> torch.Tensor:
    """Union of each camera's ground wedge. Shape (B, rows, cols).

    A six-camera sample keeps a cell when any surround camera sees that ground
    point. Full-grid IoU stays the headline; this mask is the visible-region
    companion for a model that is not front-only.

    Args:
        intrinsics (torch.Tensor): Shape ``(B, N, 3, 3)``.
        extrinsics (torch.Tensor): Shape ``(B, N, 4, 4)``, ego_from_camera.
        image_hw (tuple[int, int]): Image ``(height, width)``.
        x_bound: ``[min, max, step]`` along ego forward.
        y_bound: ``[min, max, step]`` along ego left.
        max_range (float): Ego-radius cutoff in meters. Default 50.

    Returns:
        torch.Tensor: Bool mask of shape ``(B, rows, cols)``.
    """
    if intrinsics.ndim != 4 or extrinsics.ndim != 4:
        raise ValueError(
            f"surround mask expects intrinsics (B, N, 3, 3) and extrinsics (B, N, 4, 4), "
            f"got {tuple(intrinsics.shape)} and {tuple(extrinsics.shape)}"
        )
    if intrinsics.shape[:2] != extrinsics.shape[:2]:
        raise ValueError("intrinsics and extrinsics camera counts differ")
    union = None
    for camera in range(intrinsics.shape[1]):
        mask = frustum_mask(
            intrinsics[:, camera],
            extrinsics[:, camera],
            image_hw,
            x_bound,
            y_bound,
            max_range=max_range,
        )
        union = mask if union is None else (union | mask)
    if union is None:
        raise ValueError("surround mask needs at least one camera")
    return union
