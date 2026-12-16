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
"""

from __future__ import annotations

VEHICLE_CATEGORIES: tuple[str, ...] = (
    "vehicle.car",
    "vehicle.truck",
    "vehicle.bus",
    "vehicle.trailer",
    "vehicle.construction",
)


def category_allowed(name: str, categories: tuple[str, ...] | None) -> bool:
    """True when name is a configured vehicle class. None keeps every vehicle.*."""
    if categories is None:
        return name.startswith("vehicle.")
    return any(name == category or name.startswith(category + ".") for category in categories)


def visibility_level(annotation: dict, nusc=None) -> int:
    """Numeric nuScenes visibility level for one sample_annotation."""
    token = str(annotation.get("visibility_token") or "")
    if token.isdigit():
        return int(token)
    if nusc is None:
        raise KeyError(f"visibility token {token!r} is not a numeric level")
    level = nusc.get("visibility", token)["level"]
    return int(level)


def annotation_kept(annotation: dict, categories: tuple[str, ...] | None, min_visibility: int | None, nusc=None) -> bool:
    """Category filter, then the visibility floor. min_visibility None keeps every level."""
    if not category_allowed(annotation["category_name"], categories):
        return False
    if min_visibility is None:
        return True
    if int(min_visibility) < 1 or int(min_visibility) > 4:
        raise ValueError(f"min_visibility must be 1..4 or omitted, got {min_visibility}")
    return visibility_level(annotation, nusc) >= int(min_visibility)
