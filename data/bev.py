"""Rasterize vehicle boxes and drivable polygons onto the ego BEV grid.

Vehicle polygons are already in the keyframe ego frame. Drivable polygons
are the map-expansion exteriors and holes, also in that ego frame. Both use
the same binning as the splat: row grows with ego +x, column with ego +y.
The stacked target is channel 0 vehicle, channel 1 drivable.

Vertices are meters in the lidar keyframe ego (x forward, y left). The
returned target is (2, rows, cols) float32. A point 10 m forward and 5 m
left is row 120, column 110 on the +/-50 m, 0.5 m grid. Display flip is
only in viewers.
"""

from __future__ import annotations

import cv2
import numpy as np

from data.geometry import grid_size


def _clip_polygon(polygon: np.ndarray, x_min: float, x_max: float, y_min: float, y_max: float) -> np.ndarray | None:
    """Sutherland-Hodgman clip of a polygon to an axis-aligned rectangle.

    Map and box polygons often extend past the +/-50 m BEV window. Clipping
    first keeps OpenCV from filling cells that the grid does not own, and
    it inserts the intersection vertices the fill needs on the border.
    Each of the four half-planes is applied in turn. A result with fewer
    than three vertices cannot bound an area, so the caller skips the fill.

    Args:
        polygon: np.ndarray. (N, 2) vertices in ego meters, x then y.
        x_min: float. Lower ego-x edge of the BEV window, meters.
        x_max: float. Upper ego-x edge of the BEV window, meters.
        y_min: float. Lower ego-y edge of the BEV window, meters.
        y_max: float. Upper ego-y edge of the BEV window, meters.

    Returns:
        np.ndarray or None. (M, 2) clipped vertices in ego meters, or None
        when the clip leaves fewer than three points.
    """

    def clip_halfplane(points: np.ndarray, inside, intersect) -> np.ndarray:
        """Keep the part of a polygon that lies inside one half-plane.

        Walks each edge. An entering edge emits the boundary hit and the
        inside vertex. A leaving edge emits only the boundary hit. The
        wrap from the last vertex to the first closes the ring.

        Args:
            points: np.ndarray. (N, 2) vertices in ego meters.
            inside: callable. ``inside(point) -> bool`` for this half-plane.
            intersect: callable. ``intersect(start, end) -> (2,)`` hit on
                the clip line, ego meters.

        Returns:
            np.ndarray. (M, 2) vertices still inside, ego meters. Empty
            input stays empty; a fully outside ring becomes shape (0, 2).
        """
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
        """Clip a polygon to one axis-aligned half-plane.

        ``keep_greater`` true keeps ``coord >= limit`` (the min edge).
        False keeps ``coord <= limit`` (the max edge). The four calls in
        the parent then carve the BEV rectangle.

        Args:
            points: np.ndarray. (N, 2) vertices in ego meters.
            axis: int. 0 for ego x, 1 for ego y.
            limit: float. Clip line on that axis, meters.
            keep_greater: bool. True keeps the greater-or-equal side.

        Returns:
            np.ndarray. (M, 2) vertices after this clip, ego meters.
        """

        def inside(point: np.ndarray) -> bool:
            """True when ``point`` lies on the kept side of this clip line.

            Args:
                point: np.ndarray. (2,) ego xy, meters.

            Returns:
                bool. Whether the vertex is inside this half-plane.
            """
            return bool(point[axis] >= limit) if keep_greater else bool(point[axis] <= limit)

        def intersect(start: np.ndarray, end: np.ndarray) -> np.ndarray:
            """Hit of segment ``start``→``end`` with this clip line.

            The scale is the fraction along the segment at which the
            clipped axis equals ``limit``. A near-zero denominator means
            the edge is parallel to the line; the start vertex is kept
            so a degenerate divide does not invent a point.

            Args:
                start: np.ndarray. (2,) ego xy of the edge start, meters.
                end: np.ndarray. (2,) ego xy of the edge end, meters.

            Returns:
                np.ndarray. (2,) intersection in ego meters.
            """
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


def _fill(canvas: np.ndarray, polygon: np.ndarray, x_bound, y_bound, value: int) -> None:
    """Fill one ego-frame polygon onto a BEV canvas.

    Clips to the grid rectangle, then maps ego x to row and ego y to
    column: ``row = (x - x_min) / dx``, ``col = (y - y_min) / dy``. Those
    continuous indices are rounded to integers because OpenCV fillPoly
    paints pixel centers. OpenCV wants (x, y) = (column, row), which is
    why the stack is ``[col, row]``. Vehicle and exterior fills write 1;
    hole fills write 0 on the drivable canvas.

    Args:
        canvas: np.ndarray. (rows, cols) uint8 BEV canvas, modified in place.
        polygon: np.ndarray. (N, 2) vertices in ego meters, x then y.
        x_bound: sequence of float. (x_min, x_max, dx) in meters. Row
            increases with ego +x.
        y_bound: sequence of float. (y_min, y_max, dy) in meters. Column
            increases with ego +y.
        value: int. Fill value, 0 or 1.

    Returns:
        None. ``canvas`` is updated in place. A polygon that clips away
        is a no-op.
    """
    x_min, x_max, dx = (float(value_) for value_ in x_bound)
    y_min, y_max, dy = (float(value_) for value_ in y_bound)
    clipped = _clip_polygon(polygon, x_min, x_max, y_min, y_max)
    if clipped is None:
        return
    # Column grows with ego left (+y); row grows with ego forward (+x).
    col = (clipped[:, 1] - y_min) / dy
    row = (clipped[:, 0] - x_min) / dx
    # OpenCV fillPoly takes (x, y) = (column, row), not (row, column).
    pixels = np.round(np.stack([col, row], axis=1)).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(canvas, [pixels], int(value))


def rasterize_bev(
    vehicle_polygons: list[np.ndarray],
    drivable_exteriors: list[np.ndarray],
    drivable_holes: list[list[np.ndarray]],
    x_bound,
    y_bound,
) -> np.ndarray:
    """Return float32 targets with shape (2, rows, cols).

    Channel 0 is the union of vehicle footprints. Channel 1 is drivable
    exteriors with holes punched back to 0. Both lists of polygons are
    already in the lidar keyframe ego, meters. Grid size comes from the
    bounds: +/-50 m at 0.5 m is 200 rows by 200 columns. The uint8
    canvases are cast to float32 so the training loss sees 0.0 / 1.0.

    Args:
        vehicle_polygons: list of np.ndarray. Each item is (N, 2) ego
            meters, the bottom face of one kept vehicle box.
        drivable_exteriors: list of np.ndarray. Each item is (N, 2) ego
            meters, one drivable-area exterior ring.
        drivable_holes: list of list of np.ndarray. ``drivable_holes[i]``
            holds the interior rings of ``drivable_exteriors[i]``, each
            (N, 2) ego meters. Length must match the exterior list.
        x_bound: sequence of float. (x_min, x_max, dx) meters. Row grows
            with ego +x.
        y_bound: sequence of float. (y_min, y_max, dy) meters. Column
            grows with ego +y.

    Returns:
        np.ndarray. (2, rows, cols) float32. Channel 0 vehicle, channel 1
        drivable. Values are 0.0 or 1.0.
    """
    if len(drivable_exteriors) != len(drivable_holes):
        raise ValueError("drivable exteriors and holes must be the same length")
    rows, cols = grid_size(x_bound, y_bound)
    vehicle = np.zeros((rows, cols), dtype=np.uint8)
    drivable = np.zeros((rows, cols), dtype=np.uint8)
    for polygon in vehicle_polygons:
        _fill(vehicle, polygon, x_bound, y_bound, 1)
    for exterior, holes in zip(drivable_exteriors, drivable_holes):
        _fill(drivable, exterior, x_bound, y_bound, 1)
        for hole in holes:
            _fill(drivable, hole, x_bound, y_bound, 0)
    return np.stack([vehicle.astype(np.float32), drivable.astype(np.float32)], axis=0)
