"""Load one maintained image group into the existing questionnaire.

This adapter keeps the 1,168-image export read-only. It does not treat a Luna
person label as a box label unless both ID sets agree for that image.
"""

from __future__ import annotations

from functools import lru_cache
import colorsys
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from PIL import Image, ImageDraw


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get(
    "KNOW2SOCNAV_MAINTAINED_DATA",
    str(REPOSITORY_ROOT / "data" / "knowledge_graph_image_generation"),
))
MARKED_ROOT = Path(os.environ.get(
    "KNOW2SOCNAV_MARKED_IMAGE_CACHE",
    str(REPOSITORY_ROOT / ".cache" / "marked_images"),
))
BASE_COLORS = (
    (230, 57, 70), (29, 108, 192), (58, 150, 76),
    (145, 76, 205), (239, 127, 26), (0, 153, 153),
    (196, 74, 122), (119, 119, 119), (87, 91, 105),
    (181, 166, 35),
)


def person_color(person_id: str) -> tuple[int, int, int]:
    number = int(person_id.removeprefix("P"))
    if number <= len(BASE_COLORS):
        return BASE_COLORS[number - 1]
    hue = ((number - 11) * 0.61803398875 + 0.11) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.72, 0.9)
    return round(red * 255), round(green * 255), round(blue * 255)


def _records(group_key: str) -> list[tuple[str, dict[str, Any], Path]]:
    group_path = DATA_ROOT / group_key
    if not group_path.is_dir() or group_path.parent.parent != DATA_ROOT:
        raise ValueError(f"Unknown maintained group: {group_key}")
    records = []
    for path in group_path.glob("*.image_information.json"):
        scene_id = path.name.removesuffix(".image_information.json")
        records.append((scene_id, json.loads(path.read_text(encoding="utf-8")), path))
    records.sort(key=lambda item: (item[0] != "B0", item[0]))
    return records


def _availability(record: dict[str, Any]) -> str:
    if record.get("status") != "source_image_verified":
        return "stale_image"
    people = (record.get("luna_proposal") or {}).get("people") or []
    detections = (record.get("person_detection") or {}).get("detections") or []
    if not people and detections:
        return "person_id_mismatch"
    person_ids = [str(person.get("person_id", "")) for person in people]
    box_ids = [str(box.get("id", "")) for box in detections]
    if (len(person_ids) != len(set(person_ids))
            or len(box_ids) != len(set(box_ids))
            or set(person_ids) != set(box_ids)):
        return "person_id_mismatch"
    return "ready"


@lru_cache(maxsize=1)
def group_catalog() -> tuple[dict[str, Any], ...]:
    if not DATA_ROOT.is_dir():
        return ()
    groups = []
    for category_dir in sorted(DATA_ROOT.iterdir()):
        if not category_dir.is_dir():
            continue
        for group_dir in sorted(category_dir.iterdir()):
            if not group_dir.is_dir():
                continue
            group_key = f"{category_dir.name}/{group_dir.name}"
            records = _records(group_key)
            statuses: dict[str, int] = {}
            for _, record, _ in records:
                state = _availability(record)
                statuses[state] = statuses.get(state, 0) + 1
            groups.append({
                "group_key": group_key,
                "image_count": len(records),
                "ready_count": statuses.get("ready", 0),
                "statuses": statuses,
            })
    return tuple(groups)


def _marked_image(
    group_key: str, scene_id: str, image_path: Path,
    record: dict[str, Any],
) -> Path:
    digest = str(record["image"]["sha256"])[:12]
    path = MARKED_ROOT / group_key / f"{scene_id}-{digest}.png"
    if path.exists():
        return path
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for box in (record.get("person_detection") or {}).get("detections") or []:
        person_id = str(box["id"])
        left, top, right, bottom = map(float, box["box_xyxy"])
        color = person_color(person_id)
        draw.rectangle((left, top, right, bottom), outline=color, width=5)
        label_top = max(0, int(top) - 19)
        draw.rectangle((left, label_top, left + 28, label_top + 18), fill=color)
        draw.text((left + 3, label_top + 2), person_id, fill=(255, 255, 255))
    output = BytesIO()
    image.save(output, format="PNG")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as file:
        temporary = Path(file.name)
        file.write(output.getvalue())
    os.replace(temporary, path)
    return path


def _person_proposal(person: dict[str, Any]) -> dict[str, Any]:
    now = person.get("now") or {}
    next_state = person.get("next") or {}
    return {
        "contextual_role": now.get("contextual_role", ""),
        "current_social_cues": now.get("social_cues", ""),
        "perception": now.get("activity", ""),
        "current_people_interaction": now.get("people_interaction", ""),
        "current_object_interaction": now.get("object_interaction", ""),
        "current_robot_interaction": now.get("robot_interaction", ""),
        "current_movement": now.get("movement", ""),
        "current_spatial_relationship": now.get("spatial_relationship", ""),
        "current_salient_objects": now.get("salient_objects", ""),
        "prediction": next_state.get("activity", ""),
        "next_people_interaction": next_state.get("people_interaction", ""),
        "next_object_interaction": next_state.get("object_interaction", ""),
        "next_robot_interaction": next_state.get("robot_interaction", ""),
        "next_movement": next_state.get("movement", ""),
        "next_spatial_relationship": next_state.get("spatial_relationship", ""),
    }


def _generation_condition(group_path: Path, scene_id: str) -> tuple[str, str]:
    if scene_id == "B0":
        return "baseline", ""
    path = group_path / f"{scene_id}.image_generation.json"
    if not path.is_file():
        return "counterfactual", ""
    generation = json.loads(path.read_text(encoding="utf-8"))
    before = generation.get("pre_generation") or {}
    rag = before.get("rag_image_prompt") or {}
    condition = ((rag.get("counterfactual") or {}).get("condition") or {})
    condition_id = str(condition.get("condition_id", ""))
    target = str(condition.get("target_condition", ""))
    for draft in (before.get("source_draft") or {}).get("counterfactuals") or []:
        if str(draft.get("condition_id", "")) == condition_id:
            return str(draft.get("condition_type") or "counterfactual"), target
    return "counterfactual", target


def load_group_study(group_key: str) -> dict[str, Any]:
    scenes: dict[str, Any] = {}
    proposals: dict[str, Any] = {}
    groups: dict[str, Any] = {}
    baseline_task = ""
    for scene_id, record, path in _records(group_key):
        image_path = path.with_name(f"{scene_id}.png")
        availability = _availability(record)
        if not image_path.is_file():
            availability = "missing_image"
        elif availability == "ready":
            actual_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if actual_hash != (record.get("image") or {}).get("sha256"):
                availability = "image_hash_mismatch"
        proposal = record.get("luna_proposal") or {}
        scene_text = proposal.get("scene") or {}
        person_ids = [
            str(person["person_id"])
            for person in proposal.get("people") or []
            if person.get("person_id")
        ]
        marked = (
            _marked_image(group_key, scene_id, image_path, record)
            if availability == "ready" else image_path
        )
        condition_type, target_condition = _generation_condition(path.parent, scene_id)
        scene = {
            "display_name": scene_id,
            "condition_type": condition_type,
            "target_condition": target_condition,
            "whole_scene_description": str(scene_text.get("whole_scene", "")),
            "spatial_setting": str(scene_text.get("place", "")),
            "robot_task": str(record.get("robot_task", "")),
            "raw_image": str(image_path),
            "image": str(marked),
            "person_ids": person_ids,
            "review_person_ids": person_ids,
            "instruction_proposal": "",
            "review_availability": availability,
            "image_sha256": (record.get("image") or {}).get("sha256", ""),
            "source_custom_id": record.get("custom_id", ""),
            "retrieval_groups": proposal.get("retrieval_groups") or [],
        }
        scenes[scene_id] = scene
        if availability == "ready":
            proposals[scene_id] = {
                str(person["person_id"]): _person_proposal(person)
                for person in proposal.get("people") or []
            }
            groups[scene_id] = [
                {
                    "group_id": f"G{number}",
                    "member_ids": list(group.get("member_ids") or []),
                    "shared_activity_or_relation": str(
                        group.get("shared_activity_or_relation", "")
                    ),
                }
                for number, group in enumerate(proposal.get("social_groups") or [], 1)
            ]
        if scene_id == "B0":
            baseline_task = scene["robot_task"]
    if not scenes:
        raise ValueError(f"Maintained group contains no images: {group_key}")
    return {
        "study_id": group_key.replace("/", "_"),
        "title": "Know2SocNav questionnaire",
        "baseline_image_id": "B0",
        "default_image_id": "B0",
        "robot_task": baseline_task,
        "scenes": scenes,
        "vlm_proposals": proposals,
        "vlm_group_proposals": groups,
        "proposal_source": "Luna maintained image-information sidecar",
    }
