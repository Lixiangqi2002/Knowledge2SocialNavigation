"""Recover knowledge and instructions used to create questionnaire stimuli."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _instruction_type(text: str) -> str:
    """Assign the broad instruction type used by the questionnaire UI."""
    lowered = text.lower()
    if any(
        token in lowered
        for token in ("say ", "signal", "announce", "tell ", "communicat")
    ):
        return "communication"
    if any(
        token in lowered
        for token in ("coordinate", "take turns", "right-of-way")
    ):
        return "coordination"
    return "motion"


def _knowledge_record(item: dict[str, Any], scene_source_ids: set[str]) -> dict[str, Any]:
    graph_record = item.get("graph_record", {})
    knowledge_id = str(item.get("graph_id", "")).strip()
    return {
        "knowledge_id": knowledge_id,
        "text": str(item.get("knowledge_text", "")).strip(),
        "origin": "stimulus_generation",
        "used_for_this_scene": knowledge_id in scene_source_ids,
        "record_type": str(graph_record.get("record_type", "")),
        "ontology_type": str(graph_record.get("ontology_type", "")),
        "source_name": str(graph_record.get("source_name", "")),
    }


def _baseline_instruction_map(artifact: dict[str, Any]) -> dict[str, dict[str, Any]]:
    instructions = artifact.get("baseline", {}).get("instructions", [])
    return {
        str(item.get("instruction_id", "")): item
        for item in instructions
        if item.get("instruction_id") and item.get("instruction")
    }


def _scene_instruction_records(
    artifact: dict[str, Any], mapping: dict[str, Any]
) -> tuple[list[dict[str, Any]], set[str]]:
    baseline = _baseline_instruction_map(artifact)
    mapping_kind = str(mapping.get("kind", "counterfactual"))
    if mapping_kind == "baseline":
        judgments = list(baseline.values())
    else:
        counterfactual_index = int(mapping["counterfactual_index"])
        alternative_index = int(mapping.get("alternative_index", 0))
        alternative = artifact["counterfactuals"][counterfactual_index][
            "alternatives"
        ][alternative_index]
        judgments = alternative.get("instruction_judgments", [])

    records: list[dict[str, Any]] = []
    scene_source_ids: set[str] = set()
    for judgment in judgments:
        instruction_id = str(judgment.get("instruction_id", "")).strip()
        baseline_item = baseline.get(instruction_id, {})
        text = str(
            judgment.get("instruction", baseline_item.get("instruction", ""))
        ).strip()
        if not instruction_id or not text:
            continue
        source_ids = [
            str(value).strip()
            for value in judgment.get(
                "source_ids", baseline_item.get("source_ids", [])
            )
            if str(value).strip()
        ]
        scene_source_ids.update(source_ids)
        records.append(
            {
                "instruction_id": f"stimulus-{instruction_id}",
                "source_instruction_id": instruction_id,
                "instruction_type": _instruction_type(text),
                "text": text,
                "legacy_category": str(
                    judgment.get("judgment", baseline_item.get("judgment", ""))
                ),
                "legacy_reason": str(
                    judgment.get("reason", baseline_item.get("reason", ""))
                ),
                "evidence_ids": source_ids,
                "origin": "stimulus_generation",
            }
        )

    if mapping_kind != "baseline":
        counterfactual = artifact["counterfactuals"][
            int(mapping["counterfactual_index"])
        ]
        scene_source_ids.update(
            str(value).strip()
            for value in counterfactual.get("source_ids", [])
            if str(value).strip()
        )
    return records, scene_source_ids


def _condition_change_record(
    artifact: dict[str, Any], mapping: dict[str, Any]
) -> dict[str, Any]:
    """Recover the recorded counterfactual change without reclassifying it."""
    if str(mapping.get("kind", "counterfactual")) == "baseline":
        return {}
    counterfactual = artifact["counterfactuals"][
        int(mapping["counterfactual_index"])
    ]
    alternative = counterfactual["alternatives"][
        int(mapping.get("alternative_index", 0))
    ]
    return {
        "target_condition": str(
            counterfactual.get("target_condition", "")
        ).strip(),
        "baseline_value": str(
            counterfactual.get("baseline_value", "")
        ).strip(),
        "counterfactual_value": str(alternative.get("value", "")).strip(),
        "anchor_changes": list(alternative.get("anchor_changes", [])),
    }


def load_generation_materials(
    repo_root: Path, configuration: dict[str, Any]
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load one generation artifact and recover materials for every mapped scene."""
    artifact_path = repo_root / str(configuration["artifact_path"])
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    knowledge_candidates = artifact.get("knowledge_candidates", [])
    scene_materials: dict[str, dict[str, Any]] = {}
    for scene_id, mapping in configuration.get("scene_mappings", {}).items():
        instructions, scene_source_ids = _scene_instruction_records(
            artifact, mapping
        )
        knowledge = [
            _knowledge_record(item, scene_source_ids)
            for item in knowledge_candidates
            if item.get("graph_id") and item.get("knowledge_text")
        ]
        scene_materials[str(scene_id)] = {
            "instructions": instructions,
            "knowledge": knowledge,
            "scene_source_ids": sorted(scene_source_ids),
            "condition_change": _condition_change_record(artifact, mapping),
        }
    metadata = {
        "artifact_path": str(artifact_path),
        "run_id": artifact.get("_run", {}).get("run_id", artifact_path.stem),
        "knowledge_candidate_count": len(knowledge_candidates),
    }
    return scene_materials, metadata
