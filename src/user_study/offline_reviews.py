"""Read questionnaire claims and actions prepared before publication."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from user_study.maintained_catalog import DATA_ROOT


HERE = Path(__file__).resolve().parent
SAMPLE_DATA = HERE / "sample_data"
SAMPLE_B0_HASH = hashlib.sha256(
    (SAMPLE_DATA / "images" / "B0_rgb.png").read_bytes()
).hexdigest()


class MissingOfflineReview(ValueError):
    """The image has no validated, pre-generated review material."""


def _read_json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return result


def load_offline_reviews(
    group_key: str, scene_id: str, image_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Return claims, actions, and source label without using a service."""
    if (group_key == "sample" and scene_id == "B0") or (
        group_key == "hospital/hospital_031"
        and scene_id == "B0"
        and image_sha256 == SAMPLE_B0_HASH
    ):
        knowledge = _read_json(SAMPLE_DATA / "b0_direct_knowledge_pilot.json")
        instructions = _read_json(SAMPLE_DATA / "b0_direct_instruction_pilot.json")
        source = "B0 direct-call pilot"
    else:
        record_path = DATA_ROOT / group_key / f"{scene_id}.image_information.json"
        if not record_path.is_file():
            raise MissingOfflineReview("The image record is missing.")
        record = _read_json(record_path)
        prepared = record.get("questionnaire_offline") or {}
        if not prepared:
            raise MissingOfflineReview(
                "Claims and actions for this image have not been prepared offline."
            )
        if prepared.get("image_sha256") != image_sha256:
            raise MissingOfflineReview(
                "The prepared claims and actions do not match this image."
            )
        knowledge = prepared.get("knowledge") or {}
        instructions = prepared.get("instructions") or {}
        source = str(prepared.get("model", "offline preparation"))
        candidate_ids = {
            str(item.get("knowledge_id", ""))
            for item in (record.get("knowledge_retrieval") or {}).get(
                "knowledge_records", []
            )
        }
        knowledge["candidates"] = [
            {"knowledge_id": item}
            for item in sorted(candidate_ids) if item
        ]

    cards = (knowledge.get("answer") or {}).get("knowledge_items") or []
    actions = (instructions.get("answer") or {}).get("instructions") or []
    if not 6 <= len(cards) <= 10:
        raise MissingOfflineReview("The offline review needs 6 to 10 claims.")
    if len(actions) != 6 or {
        str(action.get("type", "")) for action in actions
    } != {"movement", "communication", "coordination"}:
        raise MissingOfflineReview(
            "The offline review needs six actions across all three types."
        )
    valid_ids = {
        str(item.get("knowledge_id", ""))
        for item in knowledge.get("candidates", [])
    }
    for item in [*cards, *actions]:
        used_ids = {str(value) for value in item.get("knowledge_ids", [])}
        if not used_ids or not used_ids <= valid_ids:
            raise MissingOfflineReview(
                "A claim or action cites unknown source knowledge."
            )
    return knowledge, instructions, source
