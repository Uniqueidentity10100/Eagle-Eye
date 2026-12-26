"""Rasterize vehicle boxes and drivable polygons onto the ego BEV grid.

Vehicle polygons are already in the keyframe ego frame. Drivable polygons
are the map-expansion exteriors and holes, also in that ego frame. Both use
the same binning as the splat: row grows with ego +x, column with ego +y.
The stacked target is channel 0 vehicle, channel 1 drivable.
"""

from __future__ import annotations

import cv2
import numpy as np

from data.geometry import grid_size


def _clip_polygon(polygon: np.ndarray, x_min: float, x_max: float, y_min: float, y_max: float) -> np.ndarray | None:
    """Sutherland-Hodgman clip of a polygon to an axis-aligned rectangle."""

    def clip_halfplane(points: np.ndarray, inside, intersect) -> np.ndarray:
        if len(points) == 0:
            return points
        output: list[np.ndarray] = []
        previous = points[-1]
        previous_inside = inside(previous)
        for current in points:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    output.append(intersect(previous, current))
                output.append(current)
            elif previous_inside:
                output.append(intersect(previous, current))
            previous = current
            previous_inside = current_inside
        if not output:
            return np.zeros((0, 2), dtype=np.float64)
        return np.stack(output, axis=0)

    def halfplane(points: np.ndarray, axis: int, limit: float, keep_greater: bool) -> np.ndarray:
        def inside(point: np.ndarray) -> bool:
            return bool(point[axis] >= limit) if keep_greater else bool(point[axis] <= limit)

        def intersect(start: np.ndarray, end: np.ndarray) -> np.ndarray:
            denom = end[axis] - start[axis]
            scale = 0.0 if abs(denom) < 1e-12 else (limit - start[axis]) / denom
            return start + scale * (end - start)

        return clip_halfplane(points, inside, intersect)

    points = np.asarray(polygon, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"polygon must have shape (N, 2), got {points.shape}")
    points = halfplane(points, 0, x_min, True)
    points = halfplane(points, 0, x_max, False)
    points = halfplane(points, 1, y_min, True)
    points = halfplane(points, 1, y_max, False)
    if len(points) < 3:
        return None
    return points


# Phase 2 and Phase 3 caches rounded continuous indices before fillPoly.
# Phase 4 uses cell_center: cell i covers [min + i * res, min + (i + 1) * res)
# and OpenCV's pixel center i is that cell, so the vertex is shifted by -0.5.
RASTER_ROUND = "round"
RASTER_CELL_CENTER = "cell_center"


def _fill(canvas: np.ndarray, polygon: np.ndarray, x_bound, y_bound, value: int, raster: str) -> None:
    x_min, x_max, dx = (float(value_) for value_ in x_bound)
    y_min, y_max, dy = (float(value_) for value_ in y_bound)
    clipped = _clip_polygon(polygon, x_min, x_max, y_min, y_max)
    if clipped is None:
        return
    col = (clipped[:, 1] - y_min) / dy
    row = (clipped[:, 0] - x_min) / dx
    if raster == RASTER_CELL_CENTER:
        # Pixel i is the center of cell i. Continuous index i + 0.5 lands on i.
        col = col - 0.5
        row = row - 0.5
    elif raster != RASTER_ROUND:
        raise ValueError(f"raster must be {RASTER_ROUND} or {RASTER_CELL_CENTER}, got {raster}")
    pixels = np.round(np.stack([col, row], axis=1)).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(canvas, [pixels], int(value))


def rasterize_bev(
    vehicle_polygons: list[np.ndarray],
    drivable_exteriors: list[np.ndarray],
    drivable_holes: list[list[np.ndarray]],
    x_bound,
    y_bound,
    raster: str = RASTER_CELL_CENTER,
) -> np.ndarray:
    """Return float32 targets with shape (2, rows, cols).

    The default matches floor binning: a point 10 m forward and 5 m left is
    row 120, column 110, and a footprint whose corners all floor into that
    cell stays in that cell. Pass raster="round" only to rebuild a Phase 2
    or Phase 3 cache.
    """
    if len(drivable_exteriors) != len(drivable_holes):
        raise ValueError("drivable exteriors and holes must be the same length")
    rows, cols = grid_size(x_bound, y_bound)
    vehicle = np.zeros((rows, cols), dtype=np.uint8)
    drivable = np.zeros((rows, cols), dtype=np.uint8)
    for polygon in vehicle_polygons:
        _fill(vehicle, polygon, x_bound, y_bound, 1, raster)
    for exterior, holes in zip(drivable_exteriors, drivable_holes):
        _fill(drivable, exterior, x_bound, y_bound, 1, raster)
        for hole in holes:
            _fill(drivable, hole, x_bound, y_bound, 0, raster)
    return np.stack([vehicle.astype(np.float32), drivable.astype(np.float32)], axis=0)
