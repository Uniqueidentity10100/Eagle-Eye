"""Which annotated boxes become the vehicle channel.

The shared BEV target keeps cars, trucks, buses, trailers, and construction
vehicles. Motorcycles, bicycles, and emergency vehicles are not in that set.
nuScenes names them vehicle.car, vehicle.truck, vehicle.bus.rigid,
vehicle.bus.bendy, vehicle.trailer, and vehicle.construction. A category
matches when it equals the configured name or continues after a dot, so
vehicle.bus covers both bus types and vehicle.cart does not match vehicle.car.

Visibility tokens in nuScenes are "1" through "4" (0–40%, 40–60%, 60–80%,
80–100% of the box is visible). The default minimum is 2: a box that is
almost fully occluded is not a fair penalty for a camera model. Set the
minimum to 1 to keep every box.

Kept boxes are later turned into ego-frame bottom-face polygons and
rasterized as channel 0 of the (2, rows, cols) BEV target.
"""

from __future__ import annotations

# Default vehicle prefixes. Configs pass this list explicitly when caching.
VEHICLE_CATEGORIES: tuple[str, ...] = (
    "vehicle.car",
    "vehicle.truck",
    "vehicle.bus",
    "vehicle.trailer",
    "vehicle.construction",
)


def category_allowed(name: str, categories: tuple[str, ...] | None) -> bool:
    """True when name is a configured vehicle class. None keeps every vehicle.*.

    Prefix match is ``name == category`` or ``name.startswith(category + ".")``,
    so ``vehicle.bus`` keeps ``vehicle.bus.rigid`` and ``vehicle.car`` does
    not keep ``vehicle.cart``. ``None`` is the dataset default when the
    config omits a category list: every ``vehicle.*`` name, including bikes.

    Args:
        name: str. nuScenes ``category_name``, for example ``vehicle.car``.
        categories: tuple of str, or None. Allowed prefixes. None means
            any name that starts with ``vehicle.``.

    Returns:
        bool. Whether this annotation's category is in the vehicle channel.
    """
    if categories is None:
        return name.startswith("vehicle.")
    return any(name == category or name.startswith(category + ".") for category in categories)


def visibility_level(annotation: dict, nusc=None) -> int:
    """Numeric nuScenes visibility level for one sample_annotation.

    On the public tables the annotation's ``visibility_token`` is already
    the level string ``"1"`` .. ``"4"``. If it is not a digit, the token is
    looked up in the visibility table, which needs a NuScenes handle.

    Args:
        annotation: dict. One ``sample_annotation`` record. Reads
            ``visibility_token``.
        nusc: optional. NuScenes instance used only when the token is not
            a numeric level. None raises KeyError in that case.

    Returns:
        int. Visibility level, typically 1..4.
    """
    token = str(annotation.get("visibility_token") or "")
    if token.isdigit():
        return int(token)
    if nusc is None:
        raise KeyError(f"visibility token {token!r} is not a numeric level")
    level = nusc.get("visibility", token)["level"]
    return int(level)


def annotation_kept(annotation: dict, categories: tuple[str, ...] | None, min_visibility: int | None, nusc=None) -> bool:
    """Category filter, then the visibility floor. min_visibility None keeps every level.

    The dataset calls this for every sample annotation before reading the
    box. Category rejection happens first so a bike never hits the
    visibility lookup. ``min_visibility`` of 2 drops level-1 boxes (0-40%
    visible). Values outside 1..4 raise rather than silently keeping all.

    Args:
        annotation: dict. One ``sample_annotation`` with ``category_name``
            and ``visibility_token``.
        categories: tuple of str, or None. Passed through to
            ``category_allowed``.
        min_visibility: int or None. Minimum level to keep, 1..4. None
            skips the visibility test.
        nusc: optional. NuScenes instance for a non-numeric visibility
            token.

    Returns:
        bool. True when the box should be rasterized into channel 0.
    """
    if not category_allowed(annotation["category_name"], categories):
        return False
    if min_visibility is None:
        return True
    if int(min_visibility) < 1 or int(min_visibility) > 4:
        raise ValueError(f"min_visibility must be 1..4 or omitted, got {min_visibility}")
    return visibility_level(annotation, nusc) >= int(min_visibility)
