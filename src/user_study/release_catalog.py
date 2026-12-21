"""The release manifest is the only source of questionnaire entry and CF order."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from typing import Any

GROUP = re.compile(r"^(campus|hospital)/\1_\d{3}(?:_[AB])?$")
STEM = re.compile(r"^(?:B0|C\d+_A\d+)$")
SUFFIXES = (".png", ".txt", ".image_generation.json", ".depth.json", "_depth.png",
            ".yoloe_bbox.json", ".yoloe_mask.npz", "_person_review.json",
            "_human_pose.json", "_human_orientation.json", ".image_proposal.json")
MAIN_SUFFIXES = (*SUFFIXES, ".knowledge_claims.json", ".knowledge_instructions.json")
# Verified formal HF release commit. Manifest and assets share this revision.
DEFAULT_REVISION = "64392ee694f1278c5fa4aeb76b118dc278d38396"


def read_catalog(path: Path, *, expected_groups: int | None = 218) -> dict[str, Any]:
    raw = path.read_bytes()
    data = json.loads(raw)
    groups = data.get("groups")
    if not isinstance(groups, list) or not groups or (expected_groups is not None and len(groups) != expected_groups):
        raise ValueError("The release must contain its complete ordered group manifest.")
    seen = set()
    counts = {"image": 0, "task_only": 0}
    for group in groups:
        gid, baseline = group.get("group_id", ""), group.get("baseline_source_id", "")
        if not GROUP.fullmatch(gid) or gid in seen or not STEM.fullmatch(baseline):
            raise ValueError(f"Invalid or repeated release group: {gid}")
        seen.add(gid)
        items = group.get("counterfactuals")
        if not isinstance(items, list) or not 0 <= len(items) <= 3:
            raise ValueError(f"Invalid fixed comparison list: {gid}")
        ids = {baseline}
        for item in items:
            stem, kind = item.get("id", ""), item.get("type")
            valid = ((kind == "image" and STEM.fullmatch(stem)) or
                     (kind == "task_only" and re.fullmatch(r"task_\d+_\d+", stem) and str(item.get("robot_task", "")).strip()))
            if not valid or stem in ids:
                raise ValueError(f"Invalid comparison: {gid}/{stem}")
            ids.add(stem)
            counts[kind] += 1
    if expected_groups == 218 and counts != {"image": 620, "task_only": 33}:
        raise ValueError(f"Release comparison totals differ: {counts}")
    return {**data, "manifest_sha256": hashlib.sha256(raw).hexdigest()}


def entry_keys(catalog: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple((g["group_id"], g["baseline_source_id"]) for g in catalog["groups"])


def group_entry(catalog: dict[str, Any], group: str) -> dict[str, Any]:
    return next(g for g in catalog["groups"] if g["group_id"] == group)


def asset_paths(catalog: dict[str, Any]) -> list[str]:
    paths = ["README.md", "manifest.json"]
    for group in catalog["groups"]:
        for stem, suffixes in [(group["baseline_source_id"], MAIN_SUFFIXES), *[
            (item["id"], SUFFIXES) for item in group["counterfactuals"] if item["type"] == "image"
        ]]:
            paths.extend(f"{group['group_id']}/{stem}{suffix}" for suffix in suffixes)
    return paths
