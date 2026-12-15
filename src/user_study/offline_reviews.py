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
    proposal_path: str = "",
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
        record_path = (
            Path(proposal_path) if proposal_path else
            DATA_ROOT / group_key / f"{scene_id}.image_proposal.json"
        )
        if not record_path.is_file():
            raise MissingOfflineReview("The offline image proposal is missing.")
        record = _read_json(record_path)
        if record.get("image_sha256") != image_sha256:
            raise MissingOfflineReview("The offline proposal does not match this image.")
        knowledge = record.get("knowledge_proposal") or {}
        instructions = record.get("instruction_proposal") or {}
        if not isinstance(knowledge, dict) or not isinstance(instructions, dict):
            raise MissingOfflineReview("The offline claims or actions have the wrong format.")
        if not knowledge or not instructions:
            raise MissingOfflineReview(
                "Claims and actions for this image have not been prepared offline."
            )
        source = str(record.get("model", "offline preparation"))
        retrieval = record.get("retrieval_proposal") or {}
        if not isinstance(retrieval, dict):
            retrieval = {}
        knowledge_retrieval = record.get("knowledge_retrieval") or {}
        if not isinstance(knowledge_retrieval, dict):
            knowledge_retrieval = {}
        candidate_ids = {
            str(item.get("knowledge_id", ""))
            for item in (
                retrieval.get("knowledge_records")
                or knowledge_retrieval.get("knowledge_records")
                or []
            )
            if isinstance(item, dict)
        }
        knowledge.setdefault("candidates", [
            {"knowledge_id": item} for item in sorted(candidate_ids) if item
        ])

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
