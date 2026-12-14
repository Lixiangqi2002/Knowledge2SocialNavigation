"""Render the questionnaire's shared 3D proxemic-shape preview."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

from PIL import Image


TEMPLATE = Path(__file__).with_name("proxemic_scene.template.html")
SAMPLE_POSE = Path(__file__).with_name("proxemic_b0_pose.json")


def estimated_pose(raw_image_path: Path | None, person_ids: list[str]) -> dict[str, dict] | None:
    """Use the B0 pilot only when the exact source image and IDs match."""
    if raw_image_path is None or raw_image_path.name != "B0_rgb.png":
        return None
    if not raw_image_path.is_file() or not SAMPLE_POSE.is_file():
        return None
    pilot = json.loads(SAMPLE_POSE.read_text(encoding="utf-8"))
    if hashlib.sha256(raw_image_path.read_bytes()).hexdigest() != pilot["image_sha256"]:
        return None
    if not set(person_ids).issubset(pilot["people"]):
        return None
    return pilot["people"]


def scene_html(
    person_ids: list[str],
    scores_by_person: dict[str, dict[str, float]],
    colors: tuple[tuple[int, int, int], ...],
    raw_image_path: Path | None = None,
) -> tuple[str, int]:
    """Return the 3D preview and iframe height for current native slider values."""
    people = []
    pose = estimated_pose(raw_image_path, person_ids)
    center_depth = (
        sum(item["camera_depth_m"] for item in pose.values()) / len(pose)
        if pose else 0.0
    )
    for index, person_id in enumerate(person_ids):
        row, column = divmod(index, 4)
        row_size = min(4, len(person_ids) - 4 * row)
        red, green, blue = colors[index % len(colors)]
        scores = scores_by_person.get(person_id, {})
        person = {
                "id": person_id,
                "color": f"#{red:02x}{green:02x}{blue:02x}",
                "x": (column - (row_size - 1) / 2) * 3.4,
                "z": row * 3.4,
                "values": [
                    max(0.0, min(1.0, float(scores.get(direction, 0.0))))
                    for direction in ("front", "side", "rear")
                ],
            }
        if pose:
            estimate = pose[person_id]
            shoulders = estimate["shoulder_x_px"]
            shoulder_middle = sum(shoulders) / 2
            shoulder_width = abs(shoulders[0] - shoulders[1])
            # A 2D pose cue, not a measured 3D body orientation.
            heading = 2 * (estimate["nose_x_px"] - shoulder_middle) / shoulder_width
            person.update({
                "x": estimate["camera_x_m"],
                "z": center_depth - estimate["camera_depth_m"],
                "facing": max(-1.2, min(1.2, heading)),
                "spatial": True,
            })
        people.append(person)
    payload = json.dumps(people, ensure_ascii=False).replace("<", "\\u003c")
    image_aspect_ratio = "1376 / 768"
    if raw_image_path is not None and raw_image_path.is_file():
        with Image.open(raw_image_path) as image:
            image_aspect_ratio = f"{image.width} / {image.height}"
    html = (
        TEMPLATE.read_text(encoding="utf-8")
        .replace("__PEOPLE_JSON__", payload)
        .replace("__IMAGE_ASPECT_RATIO__", image_aspect_ratio)
    )
    rows = max(1, (len(people) + 3) // 4)
    return html, 445 if pose else max(360, rows * 250) + 90
