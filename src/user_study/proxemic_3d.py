"""Render the questionnaire's shared 3D proxemic-shape preview."""

from __future__ import annotations

import json
import base64
import hashlib
import math
from pathlib import Path

from PIL import Image
import numpy as np


TEMPLATE = Path(__file__).with_name("proxemic_scene.template.html")


def estimated_pose(raw_image_path: Path | None, person_ids: list[str]) -> dict[str, dict] | None:
    """Use the current image's reviewed boxes, depth and orientation."""
    if raw_image_path is None or not raw_image_path.is_file():
        return None
    stem = raw_image_path.stem
    paths = {"review": raw_image_path.with_name(stem + "_person_review.json"),
             "boxes": raw_image_path.with_name(stem + ".yoloe_bbox.json"),
             "orientation": raw_image_path.with_name(stem + "_human_orientation.json"),
             "depth": raw_image_path.with_name(stem + "_depth.png")}
    if not all(path.is_file() for path in paths.values()):
        return None
    review = json.loads(paths["review"].read_text())
    boxes = json.loads(paths["boxes"].read_text())
    orientation = json.loads(paths["orientation"].read_text())
    image_hash = hashlib.sha256(raw_image_path.read_bytes()).hexdigest()
    if (boxes.get("image_sha256") != image_hash or review.get("image_sha256") != image_hash
            or orientation.get("source_image_sha256") != image_hash):
        return None
    depth = np.asarray(Image.open(paths["depth"]), dtype=float) / 1000
    height, width = depth.shape
    mapping = review.get("reviewed_id_to_source_id") or {}
    detections = {item["id"]: item["box_xyxy"] for item in boxes.get("detections") or []}
    result = {}
    for person_id in person_ids:
        source_id = mapping.get(person_id)
        if source_id not in detections:
            return None
        left, top, right, bottom = detections[source_id]
        cx, cy = (left + right) / 2, top + (bottom - top) * .45
        rx, ry = max(2, (right - left) * .15), max(2, (bottom - top) * .12)
        patch = depth[max(0,int(cy-ry)):min(height,int(cy+ry)+1),
                      max(0,int(cx-rx)):min(width,int(cx+rx)+1)]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        distance = float(np.median(valid)) if valid.size else 4.0
        yaw = ((orientation.get("people") or {}).get(source_id, {}).get("combined") or {}).get("yaw_rad")
        result[person_id] = {
            "camera_x_m": (cx / width - .5) * 2 * math.tan(math.radians(30)) * distance,
            "camera_depth_m": distance, "facing": float(yaw) if yaw is not None else 0.0,
        }
    return result or None


def scene_html(
    person_ids: list[str],
    scores_by_person: dict[str, dict[str, float]],
    colors: tuple[tuple[int, int, int], ...],
    raw_image_path: Path | None = None,
    reference_image: bytes | None = None,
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
            person.update({
                "x": estimate["camera_x_m"],
                "z": center_depth - estimate["camera_depth_m"],
                "facing": estimate["facing"],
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
        .replace("__LAYOUT_CLASS__", "paired-views" if reference_image else "")
        .replace("__REFERENCE_PANEL__", (
            '<div class="reference-view"><img alt="Robot camera view with numbered people." '
            'src="data:image/png;base64,' + base64.b64encode(reference_image).decode("ascii")
            + '"></div>'
        ) if reference_image else "")
    )
    rows = max(1, (len(people) + 3) // 4)
    return html, 445 if pose else max(360, rows * 250) + 90
