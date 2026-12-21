"""Adapt reviewed image sidecars to the shared questionnaire."""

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
    group: str, image_ids: list[str], file_for: Callable[[str, str], Path],
    entry: dict[str, Any] | None = None, manifest_sha256: str = "",
) -> dict[str, Any]:
    """Adapt the fixed release; comparisons do not need claims or instructions."""
    if entry is None:
        from user_study.release_catalog import read_catalog, group_entry
        from user_study.maintained_catalog import DATA_ROOT
        catalog = read_catalog(DATA_ROOT / "manifest.json")
        entry = group_entry(catalog, group)
        manifest_sha256 = catalog["manifest_sha256"]
    if entry["group_id"] != group:
        raise ValueError("The release group and request differ.")
    baseline = entry["baseline_source_id"]
    expected_images = [baseline, *[c["id"] for c in entry["counterfactuals"] if c["type"] == "image"]]
    if image_ids != expected_images:
        raise ValueError("The requested assets differ from the ordered release manifest.")
    scenes, proposals, groups = {}, {}, {}
    for stem in expected_images:
        image = file_for(stem, ".png")
        pp_path = file_for(stem, ".image_proposal.json")
        record = _read_optional(pp_path)
        review_path = file_for(stem, "_person_review.json")
        review = _read_optional(review_path)
        boxes = _read_optional(file_for(stem, ".yoloe_bbox.json"))
        rgb_sha = hashlib.sha256(image.read_bytes()).hexdigest()
        joint = record["joint_batch_proposal"]
        pp = joint["proposal"]
        mapping = review["reviewed_id_to_source_id"]
        people = {p["person_id"]: p for p in pp["people"]}
        detections = {b["id"] for b in boxes["detections"]}
        if not (review.get("selection_finalized") is True
                and set(mapping.values()) <= detections and set(mapping) == set(people)
                and joint["reviewed_id_to_source_id"] == mapping
                and all(x.get("image_sha256") == rgb_sha for x in (record, joint, review, boxes))
                and joint["review_sha256"] == hashlib.sha256(review_path.read_bytes()).hexdigest()):
            raise ValueError(f"Image, review, detection or P-P mismatch: {group}/{stem}")
        if stem == baseline:
            file_for(stem, ".knowledge_claims.json")
            file_for(stem, ".knowledge_instructions.json")
            load_offline_reviews(group, stem, rgb_sha, str(pp_path))
        for suffix in ("_human_orientation.json", "_human_pose.json", ".depth.json", "_depth.png", ".yoloe_mask.npz"):
            file_for(stem, suffix)
        scenes[stem] = {
            "display_name": stem, "condition_type": "baseline" if stem == baseline else "counterfactual",
            "target_condition": "", "whole_scene_description": pp["scene"]["whole_scene"],
            "spatial_setting": pp["scene"]["place"], "robot_task": record["scene_proposal"]["robot_task"],
            "raw_image": str(image), "image": str(image), "person_ids": list(mapping),
            "review_person_ids": list(mapping), "review_availability": "ready", "image_sha256": rgb_sha,
            "source_custom_id": joint.get("batch_custom_id", ""), "offline_review_path": str(pp_path),
            "retrieval_groups": pp["retrieval_groups"], "pp_proposal": pp,
            "proposal_sha256": hashlib.sha256(pp_path.read_bytes()).hexdigest(),
            "visual_provenance": {k: record[k] for k in ("visual_audit", "visual_correction", "post_edit_review", "effective_baseline") if k in record},
        }
        proposals[stem] = {pid: _person_fields(people[pid]) for pid in mapping}
        groups[stem] = [{"group_id": item.get("group_id", f"G{i}"), **item}
                        for i, item in enumerate(pp.get("social_groups", []), 1)]
    tasks = []
    for item in entry["counterfactuals"]:
        if item["type"] == "task_only":
            tasks.append(dict(item))
            scenes[item["id"]] = {**scenes[baseline], **item, "condition_type": "robot_task", "display_name": item["id"]}
    return {
        "study_id": group.replace("/", "_"), "group_id": group,
        "title": "Know2SocNav questionnaire", "baseline_image_id": baseline, "default_image_id": baseline,
        "robot_task": scenes[baseline]["robot_task"], "scenes": scenes, "vlm_proposals": proposals,
        "vlm_group_proposals": groups, "task_counterfactuals": tasks,
        "comparison_ids": [c["id"] for c in entry["counterfactuals"]],
        "release_entry": entry, "manifest_sha256": manifest_sha256,
        "proposal_source": "Released image-specific P-P and hybrid DRIFT candidates",
    }
