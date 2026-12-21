"""Read image-specific claims and actions prepared before publication."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

from user_study.maintained_catalog import DATA_ROOT


class MissingOfflineReview(ValueError):
    """The image has no matching pre-generated review material."""


def _read_json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise MissingOfflineReview(f"Expected a JSON object in {path.name}")
    return result


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True
    ).encode()).hexdigest()


def word_count(value: str) -> int:
    return len(re.findall(r"P#\d+|[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*", value))


def _load_legacy_reviews(
    group_key: str, scene_id: str, image_sha256: str, proposal_path: str = "",
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Read the separate sidecars and check their complete source chain."""
    record_path = (Path(proposal_path) if proposal_path else
                   DATA_ROOT / group_key / f"{scene_id}.image_proposal.json")
    if not record_path.is_file():
        raise MissingOfflineReview("The offline image proposal is missing.")
    record = _read_json(record_path)
    if record.get("image_sha256") != image_sha256:
        raise MissingOfflineReview("The offline proposal does not match this image.")
    claim_path = record_path.with_name(f"{scene_id}.knowledge_claims.json")
    action_path = record_path.with_name(f"{scene_id}.knowledge_instructions.json")
    if not claim_path.is_file() or not action_path.is_file():
        raise MissingOfflineReview("The image-specific claims or actions are missing.")
    knowledge = _read_json(claim_path)
    instructions = _read_json(action_path)
    retrieval = record.get("knowledge_retrieval") or {}
    source = {
        "image": record["image"], "image_sha256": image_sha256,
        "review_sha256": record["joint_batch_proposal"]["review_sha256"],
        "joint_proposal_sha256": canonical_sha(record["joint_batch_proposal"]),
        "scene_proposal_sha256": canonical_sha(record["scene_proposal"]),
        "retrieval_sha256": canonical_sha(retrieval),
    }
    if knowledge.get("status") != "complete" or knowledge.get("source") != source:
        raise MissingOfflineReview("The claims do not match the current source material.")
    action_source = {**source, "knowledge_claims_sha256": hashlib.sha256(claim_path.read_bytes()).hexdigest()}
    if instructions.get("status") != "complete" or instructions.get("source") != action_source:
        raise MissingOfflineReview("The actions do not match the current claims.")
    cards = (knowledge.get("answer") or {}).get("knowledge_items") or []
    actions = (instructions.get("answer") or {}).get("instructions") or []
    if len(cards) != 6 or [c.get("claim_id") for c in cards] != [f"K{i}" for i in range(1, 7)]:
        raise MissingOfflineReview("The offline review needs exactly six claims, K1–K6.")
    if (len(actions) != 6 or {a.get("type") for a in actions}
            != {"motion", "communication", "coordination"}
            or [a.get("instruction_id") for a in actions] != [f"I{i}" for i in range(1, 7)]):
        raise MissingOfflineReview("The offline review needs six actions across all three types.")
    originals = {r["knowledge_id"]: r for r in retrieval.get("knowledge_records") or []}
    sources = {r["knowledge_id"]: r for r in knowledge.get("knowledge_sources") or []}
    if not sources or any(originals.get(k) != v for k, v in sources.items()):
        raise MissingOfflineReview("A claim's original knowledge record does not match retrieval.")
    fields = set(knowledge.get("cited_scene_fields") or {})
    claim_sources = {c["claim_id"]: set(c.get("knowledge_ids") or []) for c in cards}
    for card in cards:
        if (not card.get("text", "").strip() or word_count(card["text"]) > 50
                or not claim_sources[card["claim_id"]]
                or not claim_sources[card["claim_id"]] <= sources.keys()
                or not card.get("field_ids") or not set(card["field_ids"]) <= fields):
            raise MissingOfflineReview("A claim has invalid text or source IDs.")
    for action in actions:
        ids = set(action.get("claim_ids") or [])
        explanation_ids = set(action.get("explanation_claim_ids") or [])
        evidence_ids = set(action.get("knowledge_ids") or [])
        if (not action.get("instruction", "").strip() or not action.get("why", "").strip()
                or word_count(action["why"]) > 50 or not ids or not ids <= claim_sources.keys()
                or not explanation_ids or not explanation_ids <= ids
                or not evidence_ids or not evidence_ids <= sources.keys()
                or any(not evidence_ids & claim_sources[k] for k in ids)):
            raise MissingOfflineReview("An action or explanation has invalid text or claim links.")
    knowledge["candidates"] = list(sources.values())
    return knowledge, instructions, "Image-specific direct-call materials"


def proposal_field_map(record: dict[str, Any]) -> dict[str, Any]:
    pp = record["joint_batch_proposal"]["proposal"]
    fields = {f"scene.{k}": v for k, v in pp["scene"].items()}
    fields["scene.robot_task"] = record["scene_proposal"]["robot_task"]
    for person in pp["people"]:
        for time in ("now", "next"):
            fields.update({f"{person['person_id']}.{time}.{key}": value for key, value in person[time].items()})
    return fields


def load_offline_reviews(group_key: str, scene_id: str, image_sha256: str, proposal_path: str = ""):
    """Validate raw-file hash provenance and independent DRIFT claim links."""
    path = Path(proposal_path) if proposal_path else DATA_ROOT / group_key / f"{scene_id}.image_proposal.json"
    record = _read_json(path)
    cp = path.with_name(f"{scene_id}.knowledge_claims.json")
    ip = path.with_name(f"{scene_id}.knowledge_instructions.json")
    knowledge, instructions = _read_json(cp), _read_json(ip)
    if "image_proposal_sha256" not in knowledge.get("source", {}):
        return _load_legacy_reviews(group_key, scene_id, image_sha256, str(path))
    expected = {
        "image": f"{group_key}/{scene_id}.png", "image_sha256": image_sha256,
        "review_sha256": record["joint_batch_proposal"]["review_sha256"],
        "image_proposal_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    rp = path.with_name(f"{scene_id}_person_review.json")
    if (record.get("image_sha256") != image_sha256 or knowledge.get("status") != "complete"
            or knowledge.get("source") != expected
            or hashlib.sha256(rp.read_bytes()).hexdigest() != expected["review_sha256"]):
        raise MissingOfflineReview("The claims do not match the released image, review and proposal.")
    # claim_sidecar is release-root relative, not relative to this group's folder.
    expected_claim_path = f"{group_key}/{scene_id}.knowledge_claims.json"
    if (instructions.get("status") != "complete" or instructions.get("claim_sidecar") != expected_claim_path
            or instructions.get("source") != {"knowledge_claims_sha256": hashlib.sha256(cp.read_bytes()).hexdigest()}):
        raise MissingOfflineReview("The instructions do not match the released claims.")
    cards = knowledge.get("answer", {}).get("knowledge_items", [])
    actions = instructions.get("answer", {}).get("instructions", [])
    if len(cards) != 6 or [c.get("claim_id") for c in cards] != [f"K{i}" for i in range(1, 7)]:
        raise MissingOfflineReview("Exactly six claims, K1–K6, are required.")
    if (len(actions) != 6 or [a.get("instruction_id") for a in actions] != [f"I{i}" for i in range(1, 7)]
            or {a.get("type") for a in actions} != {"motion", "communication", "coordination"}):
        raise MissingOfflineReview("Exactly six instructions covering three types are required.")
    sources = {}
    for source in [*knowledge.get("knowledge_sources", []), *instructions.get("additional_knowledge_sources", [])]:
        kid = source.get("knowledge_id")
        if not kid or not str(source.get("text", "")).strip():
            raise MissingOfflineReview("A knowledge source lacks its canonical ID or original text.")
        if kid in sources and sources[kid]["text"] != source["text"]:
            raise MissingOfflineReview(f"Canonical knowledge text differs for {kid}.")
        sources[kid] = source
    fields = proposal_field_map(record)
    claim_ids = {c["claim_id"] for c in cards}
    for card in cards:
        if (not str(card.get("text", "")).strip() or len(card["text"].split()) > 50
                or not card.get("knowledge_ids") or not set(card["knowledge_ids"]) <= sources.keys()
                or not set(card.get("field_ids", [])) <= fields.keys()):
            raise MissingOfflineReview("A claim has invalid text, fields or knowledge IDs.")
    for action in actions:
        if (not str(action.get("instruction", "")).strip() or not str(action.get("why", "")).strip()
                or len(action["why"].split()) > 50
                or not set(action.get("knowledge_ids", [])) <= sources.keys()
                or not set(action.get("field_ids", [])) <= fields.keys()):
            raise MissingOfflineReview("An instruction has invalid text, fields or knowledge IDs.")
        for name in ("supporting_claim_ids", "conflicting_claim_ids"):
            links = action.get(name)
            if not isinstance(links, list) or not set(links) <= claim_ids:
                raise MissingOfflineReview(f"Invalid {name}.")
        if set(action["supporting_claim_ids"]) & set(action["conflicting_claim_ids"]):
            raise MissingOfflineReview("The same claim cannot both support and conflict with an action.")
    knowledge["candidates"] = list(sources.values())
    knowledge["cited_scene_fields"] = fields
    return knowledge, instructions, "Released hybrid DRIFT candidate materials"
