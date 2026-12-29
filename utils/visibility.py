"""Front-camera ground wedge, shared by the alignment figure and the visible-region IoU.

The wedge is the ground between the left and right image-border rays, in front
of the camera, out to 50 m from the ego. tools/visualize_alignment.py draws
those same two borders. Cells outside the wedge are in the label but not in
this camera, so full-grid IoU and visible-region IoU answer different
questions. Full-grid IoU stays the headline number.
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


def _ground_line(
    u: float,
    image_h: int,
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Near and far ground hits of one image column, batched over cameras.

    Returns origin (B, 2), far hit (B, 2), and a mask that is true when that
    column has at least two ground hits. Matches the old host path: first and
    last valid sample along the column, from the bottom of the image up.
    """
    samples = 24
    rows = torch.linspace(
        float(image_h - 1),
        0.0,
        samples,
        device=intrinsics.device,
        dtype=intrinsics.dtype,
    )
    cols = torch.full((samples,), float(u), device=intrinsics.device, dtype=intrinsics.dtype)
    uv = torch.stack((cols, rows), dim=-1)
    xy, valid = pixels_to_ground(uv, intrinsics[:, None, :, :], extrinsics[:, None, :, :])
    index = torch.arange(samples, device=intrinsics.device)
    first = torch.where(valid, index, torch.full_like(index, samples)).amin(dim=1)
    last = torch.where(valid, index, torch.full_like(index, -1)).amax(dim=1)
    ok = valid.sum(dim=1) >= 2
    gather = first.clamp(max=samples - 1)
    near = xy.gather(1, gather.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
    far = xy.gather(1, last.clamp(min=0).view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
    return near, far, ok


def _cross(origin: torch.Tensor, toward: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    direction = toward - origin
    delta = point - origin[:, None, None, :]
    return direction[:, 0, None, None] * delta[..., 1] - direction[:, 1, None, None] * delta[..., 0]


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
    device = extrinsics.device
    dtype = torch.float32
    x_center = x_min + (torch.arange(rows, device=device, dtype=dtype) + 0.5) * dx
    y_center = y_min + (torch.arange(cols, device=device, dtype=dtype) + 0.5) * dy
    xx, yy = torch.meshgrid(x_center, y_center, indexing="ij")
    centers = torch.stack((xx, yy), dim=-1)
    radius = torch.hypot(xx, yy)
    image_h, image_w = (int(image_hw[0]), int(image_hw[1]))
    left_o, left_f, left_ok = _ground_line(0.0, image_h, intrinsics, extrinsics)
    right_o, right_f, right_ok = _ground_line(float(image_w - 1), image_h, intrinsics, extrinsics)
    center_o, _center_f, center_ok = _ground_line(0.5 * (image_w - 1), image_h, intrinsics, extrinsics)
    usable = left_ok & right_ok & center_ok
    left_sign = _cross(left_o, left_f, center_o.unsqueeze(1).unsqueeze(1))
    right_sign = _cross(right_o, right_f, center_o.unsqueeze(1).unsqueeze(1))
    left_cross = _cross(left_o, left_f, centers)
    right_cross = _cross(right_o, right_f, centers)
    between = (left_cross * left_sign >= 0.0) & (right_cross * right_sign >= 0.0)
    ones = torch.ones(rows, cols, device=device, dtype=dtype)
    zeros = torch.zeros(rows, cols, device=device, dtype=dtype)
    homo = torch.stack((xx, yy, zeros, ones), dim=-1).reshape(1, rows * cols, 4)
    camera_from_ego = torch.linalg.inv(extrinsics.to(dtype=dtype))
    depth = torch.matmul(camera_from_ego, homo.transpose(1, 2))[:, 2].reshape(-1, rows, cols)
    inside = between & (depth > 0.1) & (radius <= float(max_range) + 1e-6) & usable[:, None, None]
    return inside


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
