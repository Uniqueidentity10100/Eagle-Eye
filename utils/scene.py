"""Day, night, and rain tags from a nuScenes scene description.

Night is the word "night". Rain is "rain" (which also matches "rainy").
Day is every scene that is not night. A scene can be both night and rain;
the slices are not a partition.
"""

from __future__ import annotations


def scene_tags(description: str) -> dict[str, bool]:
    """Tag one scene description for the day, night, and rain IoU slices.

    Substring matching is enough because nuScenes descriptions are short
    English sentences. Rain stays independent of day and night so a rainy
    night contributes to both slices.

    Args:
        description (str): Scene text from the sample. Empty or None is
            treated as daytime with no rain.

    Returns:
        dict[str, bool]: Keys ``day``, ``night``, and ``rain``.
    """
    text = (description or "").lower()
    night = "night" in text
    rain = "rain" in text
    return {"day": not night, "night": night, "rain": rain}
