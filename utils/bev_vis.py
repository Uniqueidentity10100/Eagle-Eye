"""Small RGB panels of a camera frame next to BEV ground truth and a prediction.

The BEV arrays are flipped so ego forward is up, matching tools/visualize.py.
Red is vehicle, green is drivable.
"""

from __future__ import annotations

import numpy as np


def _chw_to_hwc(image: np.ndarray) -> np.ndarray:
    array = np.transpose(np.asarray(image, dtype=np.float32), (1, 2, 0))
    return np.clip(array, 0.0, 1.0)


def bev_color(target: np.ndarray) -> np.ndarray:
    """(2, H, W) probabilities or labels → RGB with forward up."""
    vehicle = np.flipud(np.asarray(target[0], dtype=np.float32))
    drivable = np.flipud(np.asarray(target[1], dtype=np.float32))
    rgb = np.zeros((*vehicle.shape, 3), dtype=np.float32)
    rgb[..., 1] = np.clip(drivable, 0.0, 1.0)
    rgb[..., 0] = np.maximum(rgb[..., 0], np.clip(vehicle, 0.0, 1.0))
    return rgb


def prediction_panel(image_chw: np.ndarray, target: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """Side-by-side camera, ground truth, and sigmoid prediction. uint8 HWC."""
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
