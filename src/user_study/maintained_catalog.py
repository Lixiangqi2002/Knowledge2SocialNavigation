"""Shared location and colors for the current reviewed dataset."""
from __future__ import annotations

import colorsys
import os
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("KNOW2SOCNAV_MAINTAINED_DATA",
    str(REPOSITORY_ROOT / "data/knowledge_graph_image_generation")))
BASE_COLORS = (
    (255, 35, 70), (0, 115, 255), (0, 190, 65), (175, 20, 255),
    (255, 120, 0), (230, 200, 0), (255, 0, 190), (0, 210, 225),
)


def person_color(person_id: str) -> tuple[int, int, int]:
    number = int(person_id.removeprefix("P").removeprefix("#"))
    if 1 <= number <= len(BASE_COLORS):
        return BASE_COLORS[number - 1]
    hue = ((number - 9) * 0.61803398875 + .11) % 1.0
    return tuple(round(channel * 255) for channel in colorsys.hsv_to_rgb(hue, .95, 1.0))
