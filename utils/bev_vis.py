"""Small RGB panels of a camera frame next to BEV ground truth and a prediction.

Stored BEV arrays keep row 0 behind the ego and column 0 on ego-right, because
column index grows with ego +y (left). Display flips both axes so the picture
matches the camera: forward is up, and ego left is image left. Red is vehicle,
green is drivable. The npz labels are not flipped.

The flip lives only in this module. Training, eval, and the label cache keep
the stored layout: BEV row = ego forward, column = ego left.
"""

from __future__ import annotations

import numpy as np

from data.geometry import grid_size


def _chw_to_hwc(image: np.ndarray) -> np.ndarray:
    """Convert a CHW camera tensor to clipped HWC RGB for the panel.

    Args:
        image (np.ndarray): Camera frame of shape ``(3, H, W)``.

    Returns:
        np.ndarray: RGB image of shape ``(H, W, 3)`` with values in ``[0, 1]``.
    """
    array = np.transpose(np.asarray(image, dtype=np.float32), (1, 2, 0))
    return np.clip(array, 0.0, 1.0)


def display_bev(grid: np.ndarray) -> np.ndarray:
    """Flip one BEV map so forward is up and ego left is image left.

    Stored labels are never flipped. This copy is only for drawing.

    Args:
        grid (np.ndarray): One BEV channel of shape ``(rows, cols)``.

    Returns:
        np.ndarray: Display-oriented map of the same shape.
    """
    return np.fliplr(np.flipud(np.asarray(grid)))


def ego_xy_to_display(xy: np.ndarray, x_bound, y_bound) -> np.ndarray:
    """Ego (x forward, y left) points to imshow pixels, matching display_bev.

    The stored grid indexes row with ego x and column with ego y. After the
    display flip, those indices are mirrored so a point 10 m forward and 5 m
    left still lands where the flipped picture shows it.

    Args:
        xy (np.ndarray): Ego points with last dimension 2, ``(x, y)``.
        x_bound: ``[min, max, step]`` along ego forward.
        y_bound: ``[min, max, step]`` along ego left.

    Returns:
        np.ndarray: Display ``(col, row)`` pairs with the same leading shape
        as ``xy``.
    """
    points = np.asarray(xy, dtype=np.float64)
    x_min, _, dx = (float(value) for value in x_bound)
    y_min, _, dy = (float(value) for value in y_bound)
    rows, cols = grid_size(x_bound, y_bound)
    col = (points[..., 1] - y_min) / dy
    row = (points[..., 0] - x_min) / dx
    display_col = (cols - 1) - col
    display_row = (rows - 1) - row
    return np.stack([display_col, display_row], axis=-1)


def bev_color(target: np.ndarray) -> np.ndarray:
    """(2, H, W) probabilities or labels → RGB with forward up and ego left on the left.

    Args:
        target (np.ndarray): Two-channel BEV map of shape ``(2, H, W)``,
            vehicle then drivable, in stored (unflipped) layout.

    Returns:
        np.ndarray: Display RGB of shape ``(H, W, 3)`` with values in ``[0, 1]``.
    """
    vehicle = display_bev(target[0]).astype(np.float32)
    drivable = display_bev(target[1]).astype(np.float32)
    rgb = np.zeros((*vehicle.shape, 3), dtype=np.float32)
    rgb[..., 1] = np.clip(drivable, 0.0, 1.0)
    rgb[..., 0] = np.maximum(rgb[..., 0], np.clip(vehicle, 0.0, 1.0))
    return rgb


def prediction_panel(image_chw: np.ndarray, target: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """Side-by-side camera, ground truth, and sigmoid prediction. uint8 HWC.

    The BEV tiles go through ``bev_color``, so the panel uses the display
    flip. The camera tile is left in image orientation.

    Args:
        image_chw (np.ndarray): One camera frame of shape ``(3, H, W)``.
        target (np.ndarray): Ground-truth BEV of shape ``(2, rows, cols)``.
        logits (np.ndarray): Raw BEV scores of shape ``(2, rows, cols)``.

    Returns:
        np.ndarray: uint8 panel of shape ``(height, width, 3)``.
    """
    probability = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float32)))
    tiles = [_chw_to_hwc(image_chw), bev_color(target), bev_color(probability)]
    height = max(tile.shape[0] for tile in tiles)
    resized = []
    for tile in tiles:
        if tile.shape[0] == height:
            resized.append(tile)
            continue
        # Nearest-neighbor stretch so the panel does not depend on cv2.
        y = np.linspace(0, tile.shape[0] - 1, height).astype(np.int64)
        x = np.linspace(0, tile.shape[1] - 1, tile.shape[1]).astype(np.int64)
        resized.append(tile[y][:, x])
    panel = np.concatenate(resized, axis=1)
    return (np.clip(panel, 0.0, 1.0) * 255.0).astype(np.uint8)
