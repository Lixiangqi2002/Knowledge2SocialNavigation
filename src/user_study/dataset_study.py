"""Adapt reviewed image sidecars to the shared six-page questionnaire."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from huggingface_hub.errors import EntryNotFoundError
from user_study.offline_reviews import load_offline_reviews


def reviewed_people(review: dict[str, Any], boxes: dict[str, Any]) -> list[tuple[str, str]]:
    """Pair each reviewed person number with the original detection ID."""
    mapping = review.get("reviewed_id_to_source_id") or {}
    if isinstance(mapping, dict) and mapping:
        return [(str(reviewed), str(original)) for reviewed, original in mapping.items()]
    return [
        (f"P#{index}", str(item["id"]))
        for index, item in enumerate(boxes.get("detections") or [], 1)
        if isinstance(item, dict) and item.get("id")
    ]


def proposal_records(payload: Any, *names: str) -> list[Any]:
    """Read a named list from a prepared proposal, if one exists."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for name in names:
            value = payload.get(name)
            if isinstance(value, list):
                return value
    return []


def _read_optional(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, EntryNotFoundError):
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _person_fields(proposal: dict[str, Any]) -> dict[str, str]:
    fields = proposal.get("fields") or {}
    now = fields.get("now") or proposal.get("now") or {}
    next_state = fields.get("next") or proposal.get("next") or {}
    return {
        "contextual_role": str(now.get("contextual_role") or ""),
        "current_social_cues": str(now.get("social_cues") or ""),
        "perception": str(now.get("activity") or ""),
        "current_people_interaction": str(now.get("people_interaction") or ""),
        "current_object_interaction": str(now.get("object_interaction") or ""),
        "current_salient_objects": str(now.get("salient_objects") or ""),
        "current_robot_interaction": str(now.get("robot_interaction") or ""),
        "current_movement": str(now.get("movement") or ""),
        "current_spatial_relationship": str(now.get("spatial_relationship") or ""),
        "prediction": str(next_state.get("activity") or ""),
        "next_people_interaction": str(next_state.get("people_interaction") or ""),
        "next_object_interaction": str(next_state.get("object_interaction") or ""),
        "next_robot_interaction": str(next_state.get("robot_interaction") or ""),
        "next_movement": str(next_state.get("movement") or ""),
        "next_spatial_relationship": str(next_state.get("spatial_relationship") or ""),
    }


def task_condition(draft: dict[str, Any]) -> bool:
    """Recognize explicit task types and older task-labelled conditions."""
    kind = str(draft.get("condition_type") or "")
    if kind:
        return kind == "robot_task"
    target = str(draft.get("target_condition") or "").lower()
    return "task" in target and "setting" not in target and (
        "robot" in target or target.startswith("delivery task"))


def _condition(generation: dict[str, Any], image_id: str) -> tuple[str, str]:
    if image_id == "B0":
        return "baseline", ""
    before = generation.get("pre_generation") or {}
    rag = before.get("rag_image_prompt") or {}
    condition = (rag.get("counterfactual") or {}).get("condition") or {}
    condition_id = str(condition.get("condition_id") or "")
    target = str(condition.get("target_condition") or "")
    for draft in (before.get("source_draft") or {}).get("counterfactuals") or []:
        if ((condition_id and str(draft.get("condition_id") or "") == condition_id)
                or (target and str(draft.get("target_condition") or "") == target)):
            return str(draft.get("condition_type") or "counterfactual"), target
    return "counterfactual", target


def build_dataset_study(
    group: str,
    image_ids: list[str],
    file_for: Callable[[str, str], Path],
) -> dict[str, Any]:
    """Use only proposals whose hashes and reviewed person IDs match the RGB."""
    scenes: dict[str, Any] = {}
    proposals: dict[str, Any] = {}
    groups: dict[str, Any] = {}
    task_counterfactuals: list[dict[str, Any]] = []
    for image_id in image_ids:
        def optional(suffix: str) -> dict[str, Any]:
            try:
                return _read_optional(file_for(image_id, suffix))
            except (FileNotFoundError, EntryNotFoundError):
                return {}

        image_path = file_for(image_id, ".png")
        boxes = optional(".yoloe_bbox.json")
        review = optional("_person_review.json")
        try:
            proposal_path = file_for(image_id, ".image_proposal.json")
            image_proposal = _read_optional(proposal_path)
        except (FileNotFoundError, EntryNotFoundError):
            proposal_path = None
            image_proposal = {}
        generation = optional(".image_generation.json")
        if not task_counterfactuals:
            drafts = ((generation.get("pre_generation") or {}).get("source_draft") or {}).get("counterfactuals") or []
            for condition_number, draft in enumerate(drafts, 1):
                if not task_condition(draft):
                    continue
                for alternative_number, alternative in enumerate(draft.get("alternatives") or [], 1):
                    task = str(alternative.get("value") or "").strip()
                    if task:
                        task_counterfactuals.append({
                            "id": f"task_{condition_number}_{alternative_number}",
                            "robot_task": task,
                            "source_generation": str(file_for(image_id, ".image_generation.json")),
                            "target_condition": str(draft.get("target_condition") or ""),
                        })
        actual_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        image_ids_map = review.get("reviewed_id_to_source_id") or {}
        if not isinstance(image_ids_map, dict):
            image_ids_map = {}
        detected_ids = {
            str(item.get("id")) for item in boxes.get("detections") or []
        }
        valid_people = (
            review.get("selection_finalized") is True
            and all(str(value) in detected_ids for value in image_ids_map.values())
            and boxes.get("image_sha256") == actual_hash
            and review.get("image_sha256") == actual_hash
        )
        scene_proposal = image_proposal.get("scene_proposal") or {}
        if not isinstance(scene_proposal, dict):
            scene_proposal = {}
        valid_proposal = (
            image_proposal.get("image_sha256") == actual_hash
            and bool(scene_proposal)
        )
        valid_offline_review = False
        if valid_proposal and proposal_path is not None:
            try:
                file_for(image_id, ".knowledge_claims.json")
                file_for(image_id, ".knowledge_instructions.json")
                load_offline_reviews(
                    group, image_id, actual_hash, str(proposal_path)
                )
                valid_offline_review = True
            except (OSError, ValueError, KeyError, TypeError, EntryNotFoundError):
                pass
        # These siblings also supply the numbered-dot highlights and 3D positions.
        if valid_people:
            optional("_human_orientation.json")
            optional("_human_pose.json")
            optional(".depth.json")
            file_for(image_id, "_depth.png")
        availability = (
            "ready" if valid_people and valid_proposal and valid_offline_review else
            "person_review_mismatch" if not valid_people else
            "missing_offline_proposal" if not valid_proposal else
            "missing_offline_review"
        )
        scene_fields = scene_proposal.get("fields") or {}
        if not isinstance(scene_fields, dict):
            scene_fields = {}
        condition_type, target_condition = _condition(generation, image_id)
        person_ids = list(map(str, image_ids_map))
        scene = {
            "display_name": image_id,
            "condition_type": condition_type,
            "target_condition": target_condition,
            "whole_scene_description": str(scene_fields.get("whole_scene") or ""),
            "spatial_setting": str(scene_fields.get("place") or ""),
            "robot_task": str(scene_proposal.get("robot_task") or ""),
            "raw_image": str(image_path),
            "image": str(image_path),
            "person_ids": person_ids,
            "review_person_ids": person_ids,
            "review_availability": availability,
            "image_sha256": actual_hash,
            "source_custom_id": str(image_proposal.get("custom_id") or ""),
            "offline_review_path": str(proposal_path) if proposal_path else "",
            "retrieval_groups": (
                (image_proposal.get("retrieval_proposal") or {}).get("groups") or []
            ),
        }
        scenes[image_id] = scene
        if availability == "ready":
            raw_people = image_proposal.get("person_proposals") or {}
            if not isinstance(raw_people, dict):
                raw_people = {}
            proposals[image_id] = {
                person_id: _person_fields(raw_people.get(person_id) or {})
                for person_id in person_ids
            }
            groups[image_id] = [
                {
                    "group_id": f"G{index}",
                    "member_ids": list(item.get("member_ids") or []),
                    "shared_activity_or_relation": str(
                        item.get("shared_activity_or_relation") or ""
                    ),
                }
                for index, item in enumerate(
                    scene_proposal.get("social_groups") or [], 1
                )
            ]
    if not scenes:
        raise ValueError("This image group contains no images.")
    baseline_id = "B0" if "B0" in scenes else next(iter(scenes))
    return {
        "study_id": group.replace("/", "_"),
        "title": "Know2SocNav questionnaire",
        "baseline_image_id": baseline_id,
        "default_image_id": baseline_id,
        "robot_task": scenes[baseline_id]["robot_task"],
        "scenes": scenes,
        "vlm_proposals": proposals,
        "vlm_group_proposals": groups,
        "task_counterfactuals": task_counterfactuals,
        "proposal_source": "Image-specific offline proposal",
    }
