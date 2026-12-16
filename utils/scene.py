"""Day, night, and rain tags from a nuScenes scene description.

Night is the word "night". Rain is "rain" (which also matches "rainy").
Day is every scene that is not night. A scene can be both night and rain;
the slices are not a partition.
"""

from __future__ import annotations


def scene_tags(description: str) -> dict[str, bool]:
    text = (description or "").lower()
    night = "night" in text
    rain = "rain" in text
    return {"day": not night, "night": night, "rain": rain}
