"""Run the Know2SocNav questionnaire sample with Streamlit."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import base64
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import html
import json
import logging
from io import BytesIO
import math
import mimetypes
import os
from pathlib import Path
from queue import Empty, Queue
import re
import sys
import time
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from scipy import ndimage
import streamlit as st
import streamlit.components.v1 as components


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from user_study.retrieval import build_retriever
from user_study.instruction_generation import build_instruction_generator
from user_study.reasoning_generation import build_reasoning_chain_generator
from user_study.generation_materials import load_generation_materials
from user_study.knowledge_review import generate_knowledge_review
from user_study.maintained_catalog import (
    DATA_ROOT as MAINTAINED_DATA_ROOT,
    group_catalog,
    load_group_study,
    person_color as maintained_person_color,
)
from user_study.storage import (
    ResponseStorageError,
    save_response,
    storage_backend,
    storage_is_ready,
)
from user_study.proxemic_3d import scene_html as proxemic_scene_html
from user_study.offline_reviews import MissingOfflineReview, load_offline_reviews
from user_study.private_dataset import (
    DEFAULT_REPO as DEFAULT_HF_DATASET_REPO,
    PrivateImageDataset,
    image_keys_from_folder,
    image_keys_from_repo,
)
from user_study.dataset_study import build_dataset_study


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SAMPLE_DATA = HERE / "sample_data"
STAGES = (
    "Whole-scene check",
    "Person review",
    "Your reasoning",
    "Relevant knowledge",
    "People and group reasoning",
    "Your instruction",
    "Instruction review",
    "Compare related images",
)
STAGE_NUMBERS = ("1", "2", "3", "3", "3", "4", "4", "6")
COMPACT_REVIEW_TITLE = "Review"
VISIBLE_DESIGN_STAGES = (0, 1, 2, 4, 7, 8)
DESIGNER_MODE = os.getenv("KNOW2SOCNAV_DESIGNER_MODE", "0") == "1"
PUBLIC_B0_MODE = os.getenv("KNOW2SOCNAV_PUBLIC_B0", "0") == "1"
CONSENT_FINALIZED = os.getenv("KNOW2SOCNAV_CONSENT_FINALIZED", "0") == "1"
APPROVED_CONSENT_FILE = HERE / "participant_information_approved.md"
INTRO_VIDEO_URL = "https://www.youtube.com/watch?v=ugOHxveRiyM"
PROLIFIC_NO_CONSENT_URL = "https://app.prolific.com/submissions/complete?cc=CNGN0SF4"
PROLIFIC_SCREENOUT_URL = "https://app.prolific.com/submissions/complete?cc=CAGECZFR"
PROLIFIC_ATTENTION_URL = "https://app.prolific.com/submissions/complete?cc=CANEXTUD"
PROLIFIC_COMPLETION_URL = "https://app.prolific.com/submissions/complete?cc=CGLII65Y"
ATTITUDE_OPTIONS = (
    "Very positive",
    "Somewhat positive",
    "Neither positive nor negative",
    "Somewhat negative",
    "I do not want robots to operate in spaces shared with people",
)
MAX_REVIEWED_PEOPLE = 30
REASONING_GENERATION_VERSION = "reasoning-chain-v26-general-norm-quota-4-1"
INSTRUCTION_GENERATION_VERSION = "instruction-generation-v6-page-three-knowledge"
ACCESS_PASSWORD_FILE = REPO_ROOT / ".streamlit" / "access_password"
PERSON_COLORS = (
    (230, 57, 70),
    (29, 108, 192),
    (58, 150, 76),
    (145, 76, 205),
    (239, 127, 26),
    (0, 153, 153),
    (196, 74, 122),
    (119, 119, 119),
    (87, 91, 105),
    (181, 166, 35),
)


@st.cache_resource
def knowledge_review_executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=4)


def start_knowledge_review_job(
    kind: str, payload: dict[str, Any],
) -> None:
    # The questionnaire only reads claims prepared before publication.
    # Participant edits never start retrieval or model calls.
    return


def knowledge_review_result(kind: str) -> dict[str, Any] | None:
    job = st.session_state.get(f"knowledge_job_{kind}", {})
    future = job.get("future")
    if not isinstance(future, Future) or not future.done():
        return None
    return future.result()


def general_knowledge_payload(
    scene_id: str, scene_summary: str, robot_task: str,
    scene_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "image_id": scene_id,
        "scene_summary": scene_summary,
        "scene_state": scene_state or {},
        "robot_task": robot_task,
        "ideas": [],
    }


def detail_knowledge_payload(scene_id: str, robot_task: str) -> dict[str, Any]:
    reasoning = st.session_state.answers.get("independent_reasoning", {})
    return {
        "image_id": scene_id,
        "scene_summary": "",
        "robot_task": robot_task,
        "ideas": [
            {
                "idea_id": str(link.get("idea_id", f"R{index}")),
                "selected_details": link.get("selected_details", []),
                "social_norm": str(link.get("social_norm", "")),
            }
            for index, link in enumerate(reasoning.get("linked_reasoning", []), 1)
            if link.get("selected_details") and link.get("social_norm")
        ],
    }

REASONING_IMAGE_PICKER = st.components.v2.component(
    "know2socnav.reasoning_image_picker",
    css="""
        .reasoning-picker { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr);
            align-items: start; gap: 14px; width: 100%; max-width: 1200px;
            margin-inline: auto; color: var(--st-text-color); }
        .reasoning-visual { min-width: 0; }
        .reasoning-image { position: relative; width: 100%; line-height: 0; }
        .reasoning-image img { display: block; width: 100%; border-radius: 12px; }
        .reasoning-hotspot {
            position: absolute; padding: 0; border: 2px solid var(--person-color);
            border-radius: 5px; background: rgba(255, 255, 255, .03);
            cursor: pointer; touch-action: manipulation; transition: box-shadow .12s, background .12s;
        }
        .reasoning-hotspot:hover, .reasoning-hotspot:focus-visible,
        .reasoning-hotspot.active {
            border-width: 4px; box-shadow: 0 0 0 3px white;
            background: rgba(255, 255, 255, .13);
        }
        .reasoning-hotspot.has-selection {
            border-width: 5px; box-shadow: 0 0 0 3px white, 0 3px 12px #0008;
            background: rgba(255, 255, 255, .13);
        }
        .reasoning-hotspot.has-selection.active { border-width: 6px; }
        .reasoning-hotspot.has-selection::after {
            content: '✓'; position: absolute; bottom: 0; right: 0;
            padding: 4px 7px; color: white; background: #217a4c;
            font: 700 14px sans-serif; line-height: 1;
        }
        .reasoning-hotspot span {
            position: absolute; top: 0; left: 0; padding: 4px 8px;
            color: white; background: var(--person-color);
            font: 700 14px sans-serif; line-height: 1.2; border-radius: 0 0 5px 0;
        }
        .reasoning-scope-bar {
            display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 9px; line-height: normal;
        }
        .reasoning-scope-bar button {
            border: 1px solid #c6c7cc; border-radius: 8px;
            padding: 5px 9px; background: #fff; color: #222;
            font: 600 13px sans-serif; cursor: pointer;
        }
        .reasoning-scope-bar button.active { background: #a8273f; color: #fff; }
        .reasoning-panel {
            min-width: 0; max-height: 440px; overflow-y: auto;
            border: 1px solid #c6c7cc; border-radius: 12px;
            background: var(--st-background-color);
            line-height: 1.35; padding: 12px; box-sizing: border-box;
        }
        .reasoning-panel-header { margin-bottom: 8px; font: 700 16px sans-serif; }
        .reasoning-field-heading { margin: 12px 0 5px; font: 700 12px sans-serif;
            opacity: .7; text-transform: uppercase; }
        .reasoning-field {
            display: flex; align-items: flex-start; width: 100%; gap: 8px;
            margin: 4px 0; padding: 8px; box-sizing: border-box;
            border: 1px solid #c6c7cc; border-radius: 9px;
            background: var(--st-background-color); color: var(--st-text-color);
            text-align: left; cursor: pointer; line-height: 1.3;
        }
        .reasoning-field:hover, .reasoning-field:focus-visible { border-color: #a8273f; }
        .reasoning-field.selected { border-color: #a8273f;
            background: color-mix(in srgb, #a8273f 11%, var(--st-background-color)); }
        .reasoning-field .mark { flex: 0 0 17px; margin-top: 1px; font: 700 15px sans-serif; }
        .reasoning-field strong { display: block; font: 700 13px sans-serif; }
        .reasoning-field small { display: block; font: 12px sans-serif;
            opacity: .8; margin-top: 2px; overflow-wrap: anywhere; }
        @media (max-width: 650px) {
            .reasoning-picker { grid-template-columns: minmax(0, 1fr); }
            .reasoning-panel { max-height: 280px; padding: 8px; }
            .reasoning-scope-bar button { padding: 4px 6px; font-size: 11px; }
            .reasoning-field { padding: 6px; }
        }
    """,
    js="""
        export default function(component) {
            const {data, parentElement, setStateValue} = component;
            const prior = parentElement.querySelector('.reasoning-picker');
            const sameIdea = prior && prior.dataset.ideaKey === data.idea_key
                && prior.dataset.selectionRevision === String(data.selection_revision);
            let scope = sameIdea ? (prior.dataset.scope || 'Scene') : (data.scope || 'Scene');
            let selected = new Set(sameIdea
                ? JSON.parse(prior.dataset.selectedIds || '[]')
                : (data.selected_ids || []));
            selected = new Set([...selected].filter(id => data.fields_by_id[id]));
            if (prior) prior.remove();
            const wrapper = document.createElement('div');
            wrapper.className = 'reasoning-picker';
            wrapper.dataset.ideaKey = data.idea_key;
            wrapper.dataset.selectionRevision = String(data.selection_revision);
            const visual = document.createElement('div');
            visual.className = 'reasoning-visual';
            const root = document.createElement('div');
            root.className = 'reasoning-image';
            const image = document.createElement('img');
            image.src = data.image;
            image.alt = 'Robot camera view with selectable people.';
            root.appendChild(image);
            const buttons = new Map();
            const scopeBar = document.createElement('div');
            scopeBar.className = 'reasoning-scope-bar';
            const panel = document.createElement('div');
            panel.className = 'reasoning-panel';
            const sync = () => setStateValue('selection', {
                ids: [...selected], scope, revision: data.selection_revision
            });
            const renderSelected = () => {
                wrapper.dataset.selectedIds = JSON.stringify([...selected]);
                for (const [personId, button] of buttons) {
                    button.classList.toggle('has-selection', [...selected].some(id => id.startsWith(personId + '.')));
                }
            };
            const renderPanel = () => {
                panel.replaceChildren();
                for (const [id, button] of buttons) button.classList.toggle('active', id === scope);
                for (const button of scopeBar.querySelectorAll('button')) {
                    button.classList.toggle('active', button.dataset.scope === scope);
                }
                wrapper.dataset.scope = scope;
                const header = document.createElement('div');
                header.className = 'reasoning-panel-header';
                const title = document.createElement('span');
                title.textContent = data.plain_fields ? '' : (scope === 'Scene' ? 'Whole scene' : scope + ' details');
                header.appendChild(title);
                panel.appendChild(header);
                let previousGroup = '';
                for (const field of (data.fields_by_scope[scope] || [])) {
                    if (!data.plain_fields && field.group !== previousGroup) {
                        const heading = document.createElement('div');
                        heading.className = 'reasoning-field-heading';
                        heading.textContent = field.group;
                        panel.appendChild(heading);
                        previousGroup = field.group;
                    }
                    const row = document.createElement('button');
                    row.className = 'reasoning-field';
                    row.type = 'button';
                    row.setAttribute('aria-pressed', selected.has(field.id) ? 'true' : 'false');
                    row.classList.toggle('selected', selected.has(field.id));
                    const mark = document.createElement('span');
                    mark.className = 'mark';
                    mark.textContent = selected.has(field.id) ? '☑' : '□';
                    const body = document.createElement('span');
                    const description = document.createElement('small');
                    description.textContent = field.text;
                    if (data.plain_fields) body.append(description);
                    else {
                        const label = document.createElement('strong');
                        label.textContent = field.label;
                        body.append(label, description);
                    }
                    row.append(mark, body);
                    row.onclick = () => {
                        if (selected.has(field.id)) selected.delete(field.id);
                        else selected.add(field.id);
                        renderPanel(); renderSelected(); sync();
                    };
                    panel.appendChild(row);
                }
            };

            for (const box of data.boxes) {
                const button = document.createElement('button');
                button.className = 'reasoning-hotspot';
                button.type = 'button';
                button.title = 'Select ' + box.id;
                button.setAttribute('aria-label', 'Select ' + box.id);
                button.style.setProperty('--person-color', box.color);
                button.style.left = box.left + '%';
                button.style.top = box.top + '%';
                button.style.width = box.width + '%';
                button.style.height = box.height + '%';
                const label = document.createElement('span');
                label.textContent = box.id;
                button.appendChild(label);
                button.onclick = () => { scope = box.id; renderPanel(); };
                root.appendChild(button);
                buttons.set(box.id, button);
            }
            for (const scopeId of data.other_scopes) {
                const button = document.createElement('button');
                button.type = 'button';
                button.dataset.scope = scopeId;
                button.textContent = scopeId;
                button.onclick = () => { scope = scopeId; renderPanel(); };
                scopeBar.appendChild(button);
            }
            visual.append(scopeBar, root);
            wrapper.append(visual, panel);
            parentElement.appendChild(wrapper);
            renderPanel();
            renderSelected();
        }
    """,
)

MOVEMENT_STATUS_OPTIONS = (
    "Cannot tell",
    "Standing still",
    "Moving",
)
CURRENT_DIRECTION_OPTIONS = (
    "Cannot tell",
    "Not moving",
    "Toward the camera",
    "Away from the camera",
    "From left to right",
    "From right to left",
    "Across the central area",
    "Other",
)
SPEED_OPTIONS = (
    "Cannot tell",
    "Not moving",
    "Slow",
    "Normal walking speed",
    "Fast",
)
MOVEMENT_TREND_OPTIONS = (
    "Cannot tell",
    "Remain still",
    "Start moving",
    "Keep moving in the same way",
    "Slow down",
    "Speed up",
    "Stop",
    "Change direction",
)
RELATIVE_POSITION_OPTIONS = (
    "Cannot tell",
    "Left-front of the robot",
    "Directly in front of the robot",
    "Right-front of the robot",
    "To the left of the robot",
    "To the right of the robot",
    "Behind the robot",
)
RELATIVE_DISTANCE_OPTIONS = (
    "Cannot tell",
    "Near",
    "At a middle distance",
    "Far",
)
CURRENT_ROUTE_RELATION_OPTIONS = (
    "Cannot tell",
    "Inside the area directly ahead",
    "Partly intersects the area directly ahead",
    "Outside the area directly ahead",
)
NEXT_ROUTE_RELATION_OPTIONS = (
    "Cannot tell",
    "May enter or cross the area directly ahead",
    "May stay inside the area directly ahead",
    "May leave the area directly ahead",
    "May remain outside the area directly ahead",
)
FLAGGED_REVIEW_OPTIONS = ("Disagree", "Unsure")
SCENE_MATCH_OPTIONS = (
    "1 — Strongly disagree",
    "2 — Disagree",
    "3 — Neither agree nor disagree",
    "4 — Agree",
    "5 — Strongly agree",
)
COUNTERFACTUAL_CLARITY_OPTIONS = (1, 2, 3, 4, 5)
GROUP_REVIEW_OPTIONS = (
    "Yes",
    "Needs changes",
    "Cannot tell",
)


def load_study() -> dict[str, Any]:
    active_group = st.session_state.get("active_group", "sample")
    if active_group != "sample":
        dataset_study = st.session_state.get("dataset_study")
        if (isinstance(dataset_study, dict)
                and dataset_study.get("study_id") == active_group.replace("/", "_")):
            return dataset_study
        return load_group_study(active_group)
    study = json.loads(
        (SAMPLE_DATA / "study.json").read_text(encoding="utf-8")
    )
    person_path = SAMPLE_DATA / "vlm_proposals_gemini_3_8_flash_v5.json"
    if person_path.exists():
        artifact = json.loads(person_path.read_text(encoding="utf-8"))
        study["vlm_proposals"] = artifact.get("proposals", {})
        study["vlm_proposal_metadata"] = {
            key: artifact.get(key)
            for key in (
                "generator",
                "provider",
                "model",
                "prompt_version",
                "generated_at",
            )
        }
    salient_path = SAMPLE_DATA / "vlm_proposals_luna_v6.json"
    if salient_path.exists():
        salient_artifact = json.loads(salient_path.read_text(encoding="utf-8"))
        for scene_id, people in salient_artifact.get("proposals", {}).items():
            for person_id, proposal in people.items():
                if "current_salient_objects" not in proposal:
                    continue
                study.setdefault("vlm_proposals", {}).setdefault(
                    scene_id, {}
                ).setdefault(person_id, {})["current_salient_objects"] = (
                    proposal["current_salient_objects"]
                )
        study["salient_object_proposal_metadata"] = {
            key: salient_artifact.get(key)
            for key in ("provider", "model", "prompt_version", "generated_at")
        }
    group_path = SAMPLE_DATA / "vlm_group_proposals_gemini_3_8_flash.json"
    if group_path.exists():
        artifact = json.loads(group_path.read_text(encoding="utf-8"))
        study["vlm_group_proposals"] = artifact.get("proposals", {})
        study["vlm_group_proposal_metadata"] = {
            key: artifact.get(key)
            for key in (
                "generator",
                "provider",
                "model",
                "prompt_version",
                "generated_at",
            )
        }
    # Keep the reviewed B0 text and retrieval groups inside this public sample.
    # The complete maintained dataset is intentionally not part of the app repo.
    b0_scene_path = SAMPLE_DATA / "b0_scene_review.json"
    b0_image_path = SAMPLE_DATA / "images" / "B0_rgb.png"
    if b0_scene_path.is_file() and b0_image_path.is_file():
        b0_scene = json.loads(b0_scene_path.read_text(encoding="utf-8"))
        if hashlib.sha256(b0_image_path.read_bytes()).hexdigest() == b0_scene.get(
            "image_sha256"
        ):
            scene = study["scenes"]["B0"]
            scene["whole_scene_description"] = b0_scene["whole_scene"]
            scene["whole_scene_description_source"] = "bundled_b0_scene_review"
            scene["spatial_setting"] = b0_scene["place"]
            pilot_path = SAMPLE_DATA / "b0_keyword_group_pilot_v5.json"
            if pilot_path.is_file():
                pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
                if not pilot.get("validation_errors"):
                    scene["retrieval_groups"] = pilot.get("groups") or []
    # Keep the public B0 comparison self-contained. These descriptions came
    # from the matching maintained image-information records; never attach one
    # to a replaced image unless its exact bytes still match.
    description_path = SAMPLE_DATA / "scene_descriptions.json"
    if description_path.is_file():
        descriptions = json.loads(description_path.read_text(encoding="utf-8"))
        for scene_id, item in descriptions.items():
            scene = study.get("scenes", {}).get(scene_id)
            if not scene or not isinstance(item, dict):
                continue
            image_path = SAMPLE_DATA / str(scene.get("raw_image", ""))
            if not image_path.is_file():
                continue
            if hashlib.sha256(image_path.read_bytes()).hexdigest() != item.get(
                "image_sha256"
            ):
                continue
            if item.get("whole_scene"):
                scene["whole_scene_description"] = str(
                    item["whole_scene"]
                ).strip()
                scene["whole_scene_description_source"] = (
                    "bundled_matched_scene_description"
                )
    # The fixed prototype sample uses the same six source images as hospital_031.
    # Only attach the maintained retrieval plan when the source image matches.
    sample_source_group = MAINTAINED_DATA_ROOT / "hospital" / "hospital_031"
    for scene_id, scene in study.get("scenes", {}).items():
        source_path = sample_source_group / f"{scene_id}.image_information.json"
        image_path = SAMPLE_DATA / str(scene.get("raw_image", ""))
        if not source_path.is_file() or not image_path.is_file():
            continue
        source = json.loads(source_path.read_text(encoding="utf-8"))
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != (
            source.get("image") or {}
        ).get("sha256"):
            continue
        # Reuse the image-specific scene description only when this exact
        # image matches its maintained image-information record. The sample
        # JSON's target_condition is a condition label, not a full-scene
        # description suitable for participant review.
        source_scene = (source.get("luna_proposal") or {}).get("scene") or {}
        if source_scene.get("whole_scene"):
            scene["whole_scene_description"] = str(
                source_scene["whole_scene"]
            ).strip()
            scene["whole_scene_description_source"] = (
                "matched_image_information.luna_proposal.scene.whole_scene"
            )
        if source_scene.get("place"):
            scene["spatial_setting"] = str(source_scene["place"]).strip()
        scene["retrieval_groups"] = (
            (source.get("luna_proposal") or {}).get("retrieval_groups") or []
        )
        if scene_id == "B0":
            pilot_path = SAMPLE_DATA / "b0_keyword_group_pilot_v5.json"
            if pilot_path.is_file():
                pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
                if not pilot.get("validation_errors"):
                    scene["retrieval_groups"] = pilot.get("groups") or []
    generation_source = study.get("generation_source")
    if isinstance(generation_source, dict):
        # The public B0 study uses its packaged offline reviews. The full
        # generation archive belongs to the private research dataset and is
        # neither needed nor published with the questionnaire.
        generation_path = REPO_ROOT / str(generation_source.get("artifact_path", ""))
        if not PUBLIC_B0_MODE and generation_path.is_file():
            materials, metadata = load_generation_materials(
                REPO_ROOT, generation_source
            )
            study["generation_materials"] = materials
            study["generation_material_metadata"] = metadata
    return study


def reviewed_person_ids(scene: dict[str, Any]) -> list[str]:
    """Use the curated review order and cap one scene at ten people."""
    person_ids = scene.get("review_person_ids", scene.get("person_ids", []))
    return [str(person_id) for person_id in person_ids[:MAX_REVIEWED_PEOPLE]]


def scene_condition_kind(scene: dict[str, Any]) -> str:
    """Map the recorded condition label to one questionnaire route."""
    value = str(scene.get("condition_type", "baseline")).strip().lower()
    if value.startswith("social"):
        return "social"
    if value in {"navigation", "spatial", "robot_task", "baseline"}:
        return value
    return value


def first_stage_for_scene(study: dict[str, Any], scene_id: str) -> int:
    """A task-only counterfactual can reuse a confirmed baseline review."""
    scene = study["scenes"][scene_id]
    if scene_condition_kind(scene) != "robot_task":
        return 0
    baseline_id = str(study.get("baseline_image_id", "B0"))
    baseline_answers = st.session_state.get("answers_by_scene", {}).get(
        baseline_id, {}
    )
    return 1 if baseline_answers.get("compact_scene_review_confirmed") else 0


def person_color(person_id: str) -> tuple[int, int, int]:
    try:
        return maintained_person_color(person_id.replace("P#", "P", 1))
    except ValueError:
        return PERSON_COLORS[0]


def _raw_image_for_marked(marked_image_path: str) -> Image.Image:
    path = Path(marked_image_path)
    raw_name = path.name.replace("_person_global_id.png", "_rgb.png")
    raw_path = path.with_name(raw_name)
    return Image.open(raw_path if raw_path.is_file() else path).convert("RGB")


def _person_box(marked_image_path: str, person_id: str, image: Image.Image) -> tuple[int, int, int, int]:
    matches = reasoning_person_boxes(marked_image_path, (person_id,))
    if not matches:
        raise ValueError(f"The image does not contain a marker for {person_id}")
    box = matches[0]
    left = round(box["left"] * image.width / 100)
    top = round(box["top"] * image.height / 100)
    right = round((box["left"] + box["width"]) * image.width / 100)
    bottom = round((box["top"] + box["height"]) * image.height / 100)
    return max(0, left - 8), max(0, top - 8), min(image.width, right + 8), min(image.height, bottom + 8)


def _draw_person_dot(image: Image.Image, person_id: str, box: tuple[int, int, int, int]) -> None:
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = box
    center_x = (left + right) // 2
    center_y = round(top + (bottom - top) * 0.35)
    radius = max(12, round(image.width * 0.013))
    draw.ellipse((center_x - radius - 3, center_y - radius - 3,
                  center_x + radius + 3, center_y + radius + 3), fill="white")
    draw.ellipse((center_x - radius, center_y - radius,
                  center_x + radius, center_y + radius), fill=person_color(person_id))
    label = re.sub(r"^P#?", "", person_id) or person_id
    bounds = draw.textbbox((0, 0), label)
    draw.text((center_x - (bounds[2] - bounds[0]) / 2,
               center_y - (bounds[3] - bounds[1]) / 2 - bounds[1]),
              label, fill="white", stroke_width=1, stroke_fill="black")


@st.cache_data
def numbered_people_image(marked_image_path: str, person_ids: tuple[str, ...]) -> bytes:
    """Show numbered dots on the original RGB without boxes or external labels."""
    image = _raw_image_for_marked(marked_image_path)
    for person_id in person_ids:
        _draw_person_dot(image, person_id, _person_box(marked_image_path, person_id, image))
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


@st.cache_data
def focused_people_image(
    image_path: str,
    person_ids: tuple[str, ...],
    soft_focus: bool = False,
) -> bytes:
    """Highlight people by their saved boxes, but show only numbered dots."""
    image = _raw_image_for_marked(image_path)
    saturation = 0.65 if soft_focus else 0.18
    brightness = 0.90 if soft_focus else 0.72
    muted = ImageEnhance.Color(image).enhance(saturation)
    muted = ImageEnhance.Brightness(muted).enhance(brightness)
    soft_mask = Image.new("L", image.size, 0)
    soft_mask_draw = ImageDraw.Draw(soft_mask)

    for person_id in person_ids:
        focus_box = _person_box(image_path, person_id, image)
        if soft_focus:
            soft_mask_draw.rectangle(focus_box, fill=255)
        else:
            muted.paste(image.crop(focus_box), focus_box)

    if soft_focus:
        soft_mask = soft_mask.filter(ImageFilter.GaussianBlur(radius=18))
        muted = Image.composite(image, muted, soft_mask)

    for person_id in person_ids:
        _draw_person_dot(muted, person_id, _person_box(image_path, person_id, image))

    output = BytesIO()
    muted.save(output, format="PNG")
    return output.getvalue()


@st.cache_data
def focused_person_image(
    image_path: str, person_id: str, soft_focus: bool = False
) -> bytes:
    """Keep one selected person vivid and mute the rest of the marked scene."""
    return focused_people_image(image_path, (person_id,), soft_focus)


@st.cache_data
def focused_person_and_group_image(
    image_path: str,
    person_id: str,
    group_member_ids: tuple[str, ...],
) -> bytes:
    """Emphasise one person and keep their group members partly visible."""
    image = _raw_image_for_marked(image_path)
    muted = ImageEnhance.Color(image).enhance(0.08)
    muted = ImageEnhance.Brightness(muted).enhance(0.58)

    related_ids = tuple(
        value for value in group_member_ids if value != person_id
    )
    for related_id in related_ids:
        try:
            focus_box = _person_box(image_path, related_id, image)
        except ValueError:
            continue
        related_crop = image.crop(focus_box)
        related_crop = ImageEnhance.Color(related_crop).enhance(0.88)
        related_crop = ImageEnhance.Brightness(related_crop).enhance(0.98)
        muted.paste(related_crop, focus_box)

    try:
        focus_box = _person_box(image_path, person_id, image)
        focus_crop = image.crop(focus_box)
        focus_crop = ImageEnhance.Color(focus_crop).enhance(1.18)
        focus_crop = ImageEnhance.Brightness(focus_crop).enhance(1.04)
        muted.paste(focus_crop, focus_box)
    except ValueError:
        pass

    for member_id in (*related_ids, person_id):
        try:
            _draw_person_dot(muted, member_id, _person_box(image_path, member_id, image))
        except ValueError:
            continue

    output = BytesIO()
    muted.save(output, format="PNG")
    return output.getvalue()


def initialise_state(study: dict[str, Any]) -> None:
    if st.session_state.get("scene_state_ui_version") != 34:
        for key in list(st.session_state):
            if (key.startswith("field_") or key.startswith("compact_")
                    or key.startswith("active_person_")
                    or key.startswith("proxemic_")
                    or key.startswith("instruction_")
                    or key.startswith("reasoning_link_")
                    or key.startswith("reasoning_card_count_")
                    or key.startswith("reasoning_choice_")
                    or key.startswith("reasoning_scope_")
                    or key.startswith("reasoning_future")
                    or key.startswith("situated_future")
                    or key == "scene_selector"):
                del st.session_state[key]
        st.session_state.scene_state_ui_version = 34
        st.session_state.questionnaire_stage = 0
        st.session_state.preview_stage = 0
        st.session_state.answers = {}
        st.session_state.answers_by_scene = {}
        st.session_state.scene_id = study["default_image_id"]
        st.session_state.last_scene_id = study["default_image_id"]
    st.session_state.setdefault("questionnaire_stage", 0)
    st.session_state.setdefault("answers", {})
    st.session_state.setdefault("answers_by_scene", {})
    st.session_state.setdefault("page_zero_complete", False)
    st.session_state.setdefault("candidate_count", 5)
    st.session_state.setdefault("reasoning_evidence_count", 20)
    st.session_state.setdefault("scene_id", study["default_image_id"])
    st.session_state.setdefault("last_scene_id", st.session_state.scene_id)
    st.session_state.setdefault("preview_stage", st.session_state.questionnaire_stage)
    st.session_state.setdefault("counterfactual_index", 0)


def reset_for_scene(
    scene_id: str,
    study: dict[str, Any] | None = None,
    clear_saved: bool = False,
) -> None:
    if study is None:
        study = load_study()

    answers_by_scene = st.session_state.setdefault("answers_by_scene", {})
    current_scene_id = st.session_state.get("scene_id")
    current_answers = st.session_state.get("answers", {})
    if current_scene_id and current_answers and not clear_saved:
        answers_by_scene[str(current_scene_id)] = copy.deepcopy(current_answers)

    if clear_saved:
        answers_by_scene.pop(scene_id, None)
        for key in (
            "pending_response_id", "saved_response_id",
            "saved_response_backend", "saved_response_json",
        ):
            st.session_state.pop(key, None)
    target_answers = copy.deepcopy(answers_by_scene.get(scene_id, {}))
    scene = study["scenes"][scene_id]
    if not target_answers and scene_condition_kind(scene) == "robot_task":
        baseline_scene_id = str(study.get("baseline_image_id", "B0"))
        baseline_answers = answers_by_scene.get(baseline_scene_id, {})
        reusable_keys = (
            "compact_scene_review",
            "compact_scene_review_confirmed",
            "compact_scene_review_fingerprint",
            "whole_scene_check",
            "counterfactual_checks",
            "scene_state",
            "person_review_selection",
            "social_group_review",
            "scene_notes",
            "scene_state_summary",
        )
        target_answers = {
            key: copy.deepcopy(baseline_answers[key])
            for key in reusable_keys
            if key in baseline_answers
        }
        if target_answers:
            target_answers["baseline_state_reused_from"] = baseline_scene_id

    first_stage = first_stage_for_scene(study, scene_id)
    st.session_state.questionnaire_stage = first_stage
    st.session_state.answers = target_answers
    st.session_state.scene_id = scene_id
    st.session_state.last_scene_id = scene_id
    st.session_state.preview_stage = first_stage
    st.session_state.counterfactual_index = 0
    for key in list(st.session_state):
        if (key.startswith("field_") or key.startswith("compact_")
                or key.startswith("review_")
                or key.startswith("active_person_")
                or key.startswith("proxemic_")
                or key.startswith("instruction_")
                or key.startswith("reasoning_link_")
                or key.startswith("reasoning_card_count_")
                or key.startswith("reasoning_future")
                or key.startswith("situated_future")):
            del st.session_state[key]


def load_preview_candidates(scene_id: str) -> None:
    """Run live retrieval when a designer opens a later section directly."""
    existing = st.session_state.answers.get("retrieved_candidates", [])
    metadata = st.session_state.answers.get("retrieval_metadata", {})
    candidate_count = int(st.session_state.get("candidate_count", 5))
    is_live_result = (
        bool(existing)
        and metadata.get("graph_scope") == "full_candidate_paper_episode"
        and metadata.get("retrieval_policy_version")
        == "combined-direct-first-v1"
        and int(metadata.get("requested_top_k", 0)) == candidate_count
        and all(
            not str(candidate.get("knowledge_id", "")).startswith("K-DEMO-")
            for candidate in existing
        )
    )
    if is_live_result:
        return

    study = load_study()
    scene_state, scene_summary, robot_task = build_retrieval_context(
        study, scene_id
    )
    try:
        run_knowledge_retrieval(
            image_id=scene_id,
            scene_state=scene_state,
            scene_summary=scene_summary,
            robot_task=robot_task,
            top_k=candidate_count,
        )
    except (RuntimeError, ValueError, OSError) as error:
        st.session_state.answers.pop("retrieved_candidates", None)
        st.session_state.answers.pop("retrieval_metadata", None)
        st.session_state.answers["preview_retrieval_error"] = str(error)


def load_preview_reasoning_chain(scene_id: str) -> None:
    """A preview reads prepared suggestions and never calls an online model."""
    return


def select_preview_stage() -> None:
    raw_stage = st.session_state.preview_stage
    try:
        stage = int(raw_stage)
    except (TypeError, ValueError):
        match = re.match(r"\s*(\d+)", str(raw_stage))
        stage = int(match.group(1)) if match else 0
        if str(raw_stage).lstrip().startswith("0."):
            stage = 0
        st.session_state.preview_stage = stage
    st.session_state.questionnaire_stage = stage
    if stage in (4, 7):
        load_preview_reasoning_chain(st.session_state.scene_id)


def move_preview_stage(offset: int) -> None:
    study = load_study()
    first_stage = first_stage_for_scene(study, st.session_state.scene_id)
    visible_stages = [
        stage for stage in VISIBLE_DESIGN_STAGES if stage >= first_stage
    ]
    current_stage = st.session_state.questionnaire_stage
    if current_stage in visible_stages:
        current_index = visible_stages.index(current_stage)
    else:
        current_index = 0
    next_index = min(max(current_index + offset, 0), len(visible_stages) - 1)
    stage = visible_stages[next_index]
    st.session_state.questionnaire_stage = stage
    st.session_state.preview_stage = stage
    if stage in (4, 7):
        load_preview_reasoning_chain(st.session_state.scene_id)


def render_preview_navigation(first_stage: int = 1) -> None:
    """Allow unrestricted navigation while the questionnaire is being designed."""
    visible_stages = [
        stage for stage in VISIBLE_DESIGN_STAGES if stage >= first_stage
    ]
    current_stage = st.session_state.questionnaire_stage
    left, _, right = st.columns([1, 3, 1])
    with left:
        st.button(
            "← Previous",
            disabled=current_stage == visible_stages[0],
            on_click=move_preview_stage,
            args=(-1,),
            width="stretch",
        )
    with right:
        st.button(
            "Next →",
            disabled=(
                (
                    current_stage == visible_stages[0]
                    and not st.session_state.answers.get(
                        "compact_scene_review_confirmed"
                    )
                )
                or current_stage == visible_stages[-1]
            ),
            on_click=move_preview_stage,
            args=(1,),
            width="stretch",
        )


def show_scene_images(study: dict[str, Any], scene_id: str) -> None:
    scene = study["scenes"][scene_id]
    st.image(str(SAMPLE_DATA / scene["image"]))


def condition_change_for_scene(
    study: dict[str, Any], scene_id: str
) -> dict[str, Any]:
    """Return the change already recorded when the stimulus was generated."""
    scene = study["scenes"][scene_id]
    recorded = generation_materials_for_scene(study, scene_id).get(
        "condition_change", {}
    )
    return {
        "target_condition": str(
            recorded.get("target_condition")
            or scene.get("target_condition", "")
        ).strip(),
        "baseline_value": str(recorded.get("baseline_value", "")).strip(),
        "counterfactual_value": str(
            recorded.get("counterfactual_value")
            or scene.get("target_condition", "")
        ).strip(),
    }


def render_counterfactual_comparison(
    study: dict[str, Any], scene_id: str, placement: str
) -> int | None:
    """Show the baseline beside the current image and rate the recorded change."""
    scene = study["scenes"][scene_id]
    baseline_scene_id = str(study.get("baseline_image_id", "B0"))
    baseline_scene = study["scenes"][baseline_scene_id]
    change = condition_change_for_scene(study, scene_id)

    st.markdown(f"**Difference to look for:** {change['target_condition']}")
    baseline_column, current_column = st.columns(2, gap="large")
    with baseline_column:
        st.image(
            str(SAMPLE_DATA / baseline_scene["raw_image"]),
            width="stretch",
        )
        st.markdown(f"**Baseline:** {change['baseline_value']}")
    with current_column:
        st.image(str(SAMPLE_DATA / scene["raw_image"]), width="stretch")
        st.markdown(
            f"**Current image:** {change['counterfactual_value']}"
        )

    st.caption("1 = not visible, 5 = very clear")
    return st.segmented_control(
        "How clearly does the current image show this change?",
        options=COUNTERFACTUAL_CLARITY_OPTIONS,
        default=None,
        key=f"counterfactual_clarity_{scene_id}_{placement}",
        width="stretch",
    )


def save_counterfactual_check(
    study: dict[str, Any], scene_id: str, placement: str, score: int
) -> None:
    scene = study["scenes"][scene_id]
    change = condition_change_for_scene(study, scene_id)
    checks = st.session_state.answers.setdefault("counterfactual_checks", {})
    checks[scene_condition_kind(scene)] = {
        "recorded_condition_type": scene.get("condition_type", ""),
        "page": placement,
        **change,
        "clarity_score": int(score),
    }


def render_scene_check(study: dict[str, Any], scene_id: str) -> None:
    """Check whether the generated image matches its broad scene description."""
    scene = study["scenes"][scene_id]
    condition_kind = scene_condition_kind(scene)
    st.subheader("1. Check the whole scene")
    counterfactual_score: int | None = None
    scene_match_rating: str | None = None
    if condition_kind in {"navigation", "spatial"}:
        counterfactual_score = render_counterfactual_comparison(
            study, scene_id, "whole_scene"
        )
    else:
        st.image(
            str(SAMPLE_DATA / scene["raw_image"]),
            width="stretch",
        )
        st.markdown(f"**Expected setting:** {scene['spatial_setting']}")
        scene_match_rating = st.radio(
            "How much do you agree that the image matches this description?",
            SCENE_MATCH_OPTIONS,
            index=None,
            key=f"field_{scene_id}_scene_match",
        )
    important_objects = st.text_input(
        "Which objects stand out as important in this scene? Name them briefly.",
        key=f"field_{scene_id}_important_objects",
        placeholder="List only the objects that seem important.",
    )
    if st.button("Save this answer and review the people", type="primary"):
        if condition_kind in {"navigation", "spatial"}:
            if counterfactual_score is None:
                st.warning("Select one answer before continuing.")
                return
            save_counterfactual_check(
                study,
                scene_id,
                "whole_scene",
                counterfactual_score,
            )
        elif scene_match_rating is None:
            st.warning("Select one answer before continuing.")
            return
        st.session_state.answers["whole_scene_check"] = {
            "spatial_setting": scene["spatial_setting"],
            "agreement": (
                int(scene_match_rating[0]) if scene_match_rating else None
            ),
            "check_type": (
                "counterfactual_change"
                if condition_kind in {"navigation", "spatial"}
                else "scene_description"
            ),
            "important_objects": important_objects.strip(),
        }
        st.session_state.questionnaire_stage = 2
        st.rerun()


def compact_person_field_labels(
    when: str,
) -> tuple[tuple[str, str], ...]:
    """Keep every compact review field visible and fixed."""
    if when == "current":
        return (
            ("contextual_role", "Role"),
            ("social_cues", "Gaze, gestures, and posture"),
            ("activity", "Doing now"),
            ("people_interaction", "Interacting with people"),
            ("social_group", "People in the same group"),
            ("object_interaction", "Interacting with objects"),
            ("robot_interaction", "Interacting with the robot"),
            ("movement", "Movement"),
            ("spatial_relationship", "Position relative to the robot"),
            ("salient_objects", "Important objects nearby"),
        )
    return (
        ("activity", "May do next"),
        ("people_interaction", "May interact with other people next"),
        ("social_group", "Social group next"),
        ("object_interaction", "May interact with objects next"),
        ("robot_interaction", "May interact with the robot next"),
        ("movement", "Likely movement next"),
        (
            "spatial_relationship",
            "Possible position relative to the robot next",
        ),
    )


def compact_person_fields(
    proposal: dict[str, Any],
    when: str,
    social_group_text: str = "",
) -> dict[str, str]:
    """Return one editable value for every fixed review field."""
    state = proposal_state(proposal, when)
    fields: dict[str, str] = {}
    for field_name, _ in compact_person_field_labels(when):
        if field_name == "social_group":
            fields[field_name] = social_group_text
        elif field_name == "salient_objects":
            fields[field_name] = ", ".join(salient_object_names(
                proposal.get(
                    "current_salient_objects",
                    proposal.get("salient_objects", []),
                )
            )) or "No clear nearby object."
        else:
            fields[field_name] = state[field_name]
    return fields


def salient_object_names(value: Any) -> list[str]:
    """Keep comma-separated object names in order without duplicates."""
    values = value if isinstance(value, list) else [value]
    names = [
        name.strip()
        for item in values
        for name in str(item or "").replace("，", ",").split(",")
    ]
    unavailable = {
        "none visible", "none visible.", "none", "not visible",
        "no clear nearby object", "no clear nearby object.",
    }
    return list(dict.fromkeys(
        name for name in names
        if name and name.lower() not in unavailable
        and not re.fullmatch(r"P\d+", name, flags=re.IGNORECASE)
    ))


def compact_person_text(
    proposal: dict[str, Any], when: str
) -> str:
    """Create a readable copy of the original structured proposal."""
    state = compact_person_fields(proposal, when)
    return "\n".join(
        f"{label}: {state[field_name]}"
        for field_name, label in compact_person_field_labels(when)
    )


def compact_group_proposals(
    study: dict[str, Any], scene_id: str
) -> list[dict[str, Any]]:
    """Return only VLM groups whose members are reviewed in this scene."""
    scene = study["scenes"][scene_id]
    proposal_scene_id = scene.get("scene_state_id", scene_id)
    person_ids = set(reviewed_person_ids(scene))
    groups: list[dict[str, Any]] = []
    for group_index, proposal in enumerate(
        study.get("vlm_group_proposals", {}).get(proposal_scene_id, []), 1
    ):
        members = [
            str(value)
            for value in proposal.get("member_ids", [])
            if str(value) in person_ids
        ]
        if len(members) < 2:
            continue
        groups.append(
            {
                "group_id": str(
                    proposal.get("group_id", f"G{group_index}")
                ),
                "member_ids": members,
                "shared_activity_or_relation": str(
                    proposal.get("shared_activity_or_relation", "")
                ).strip(),
            }
        )
    return groups


def compact_group_member_ids(
    scene_id: str, group: dict[str, Any]
) -> list[str]:
    """Read the current members of one shared group review."""
    key = f"compact_{scene_id}_{group['group_id']}_member_ids"
    values = st.session_state.get(key, group.get("member_ids", []))
    return [str(value) for value in values]


def compact_person_group_context(
    scene_id: str,
    person_id: str,
    groups: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build current and predicted group text for one person."""
    matched_groups: list[dict[str, Any]] = []
    related_ids: list[str] = []
    current_parts: list[str] = []
    next_parts: list[str] = []
    for group in groups:
        member_ids = compact_group_member_ids(scene_id, group)
        original_members = [str(value) for value in group.get("member_ids", [])]
        if person_id not in set(member_ids + original_members):
            continue
        description = str(
            st.session_state.get(
                f"compact_{scene_id}_{group['group_id']}_description",
                group.get("shared_activity_or_relation", ""),
            )
        ).strip()
        matched_groups.append(group)
        if person_id not in member_ids:
            current_parts.append(
                "This person is not currently assigned to this group."
            )
            next_parts.append(
                "It is not clear whether this person will join a social "
                "group next."
            )
            continue
        other_ids = [value for value in member_ids if value != person_id]
        related_ids.extend(other_ids)
        if other_ids:
            member_text = ", ".join(other_ids)
            sentence = f"This person is in the same group as {member_text}."
            if description:
                sentence += f" The group is {description.rstrip('.')} ."
            current_parts.append(sentence.replace(" .", "."))
            next_parts.append(
                "It is not clear whether this person will stay with "
                f"{member_text}, leave this group, or join another group "
                "next."
            )
        else:
            current_parts.append(
                "No other person is currently assigned to this group."
            )
            next_parts.append(
                "It is not clear whether this person will join or leave a "
                "social group next."
            )

    if not matched_groups:
        current_parts.append(
            "No social group is currently suggested for this person."
        )
        next_parts.append(
            "It is not clear whether this person will join a social group next."
        )

    return {
        "groups": matched_groups,
        "related_ids": list(dict.fromkeys(related_ids)),
        "current_text": " ".join(current_parts),
        "next_text": " ".join(next_parts),
    }


def initialise_compact_review_fields(
    study: dict[str, Any], scene_id: str
) -> None:
    """Prefill the compact review without changing pages 1 or 2."""
    scene = study["scenes"][scene_id]
    proposal_scene_id = scene.get("scene_state_id", scene_id)
    proposals = study.get("vlm_proposals", {}).get(proposal_scene_id, {})
    groups = compact_group_proposals(study, scene_id)
    st.session_state.setdefault(
        f"compact_{scene_id}_scene_description",
        str(scene.get("spatial_setting", "")).strip(),
    )
    scene_condition_key = f"compact_{scene_id}_scene_condition"
    scene_condition_prefill = str(
        scene.get("whole_scene_description", scene.get("target_condition", ""))
    ).strip()
    scene_condition_prefill_key = (
        f"compact_{scene_id}_scene_condition_prefill_digest"
    )
    scene_condition_prefill_digest = hashlib.sha256(
        scene_condition_prefill.encode("utf-8")
    ).hexdigest()
    if st.session_state.get(scene_condition_prefill_key) != scene_condition_prefill_digest:
        st.session_state[scene_condition_key] = scene_condition_prefill
        st.session_state[scene_condition_prefill_key] = scene_condition_prefill_digest
    else:
        st.session_state.setdefault(scene_condition_key, scene_condition_prefill)
    for group in groups:
        group_id = group["group_id"]
        st.session_state.setdefault(
            f"compact_{scene_id}_{group_id}_member_ids",
            list(group["member_ids"]),
        )
        st.session_state.setdefault(
            f"compact_{scene_id}_{group_id}_description",
            group["shared_activity_or_relation"],
        )
    for person_id in reviewed_person_ids(scene):
        proposal = proposals.get(person_id, {})
        group_context = compact_person_group_context(
            scene_id, person_id, groups
        )
        for when in ("current", "next"):
            values = compact_person_fields(
                proposal,
                when,
                (
                    group_context["current_text"]
                    if when == "current"
                    else group_context["next_text"]
                ),
            )
            for field_name, value in values.items():
                st.session_state.setdefault(
                    (
                        f"compact_{scene_id}_{person_id}_{when}_"
                        f"{field_name}"
                    ),
                    value,
                )


def render_compact_person_column(
    scene_id: str,
    person_id: str,
    proposal: dict[str, Any],
    when: str,
    person_ids: list[str],
    groups: list[dict[str, Any]],
) -> tuple[dict[str, str], list[str]]:
    """Show every fixed field and open editors only for selected fields."""
    labels = compact_person_field_labels(when)
    label_by_field = dict(labels)
    group_context = compact_person_group_context(
        scene_id, person_id, groups
    )
    social_group_text = (
        group_context["current_text"]
        if when == "current"
        else group_context["next_text"]
    )
    proposed_fields = compact_person_fields(
        proposal, when, social_group_text
    )
    heading = (
        f"What can you see about {person_id} now?"
        if when == "current"
        else f"What may {person_id} do next?"
    )
    st.markdown(f"#### {heading}")
    st.markdown(
        "  \n".join(
            f"**{label}:** {proposed_fields[field_name]}"
            for field_name, label in labels
        )
    )
    changed_fields = st.multiselect(
        "Which suggestions need changes?",
        options=[field_name for field_name, _ in labels],
        format_func=label_by_field.get,
        key=f"compact_{scene_id}_{person_id}_{when}_changed_fields",
        placeholder="Leave empty if all suggestions are correct",
    )
    final_fields = dict(proposed_fields)
    for field_name in changed_fields:
        if field_name == "social_group" and when == "current":
            if not group_context["groups"]:
                final_fields[field_name] = st.text_area(
                    "Correct the social group information",
                    key=(
                        f"compact_{scene_id}_{person_id}_{when}_"
                        f"{field_name}"
                    ),
                    height=76,
                ).strip()
                continue
            for group in group_context["groups"]:
                group_id = group["group_id"]
                st.multiselect(
                    f"People in {group_id}",
                    options=person_ids,
                    key=f"compact_{scene_id}_{group_id}_member_ids",
                    placeholder="Select everyone in this group",
                )
                st.text_area(
                    f"What is {group_id} doing together?",
                    key=f"compact_{scene_id}_{group_id}_description",
                    height=76,
                )
            refreshed_context = compact_person_group_context(
                scene_id, person_id, groups
            )
            final_fields[field_name] = refreshed_context["current_text"]
            continue
        if field_name == "salient_objects":
            final_fields[field_name] = ", ".join(salient_object_names(
                st.text_input(
                    f"Correct {label_by_field[field_name]}",
                    key=(
                        f"compact_{scene_id}_{person_id}_{when}_{field_name}"
                    ),
                    help="Separate object names with commas.",
                )
            ))
        else:
            final_fields[field_name] = st.text_area(
                f"Correct {label_by_field[field_name]}",
                key=(
                    f"compact_{scene_id}_{person_id}_{when}_{field_name}"
                ),
                height=76,
            ).strip()
    return final_fields, changed_fields


def compact_review_record(
    *,
    study: dict[str, Any],
    scene_id: str,
    scene_description: str,
    scene_condition: str,
    person_answers: dict[str, dict[str, Any]],
    group_answers: list[dict[str, Any]],
    quality_rating: int | None,
    weak_fields: list[str],
) -> dict[str, Any]:
    """Build one stable record from the compact scene and people review."""
    scene = study["scenes"][scene_id]
    proposal_scene_id = scene.get("scene_state_id", scene_id)
    proposals = study.get("vlm_proposals", {}).get(proposal_scene_id, {})
    original_groups = compact_group_proposals(study, scene_id)
    original_people = {
        person_id: {
            "current_state": compact_person_fields(
                proposals.get(person_id, {}),
                "current",
                compact_person_group_context(
                    scene_id, person_id, original_groups
                )["current_text"],
            ),
            "possible_next_state": compact_person_fields(
                proposals.get(person_id, {}),
                "next",
                compact_person_group_context(
                    scene_id, person_id, original_groups
                )["next_text"],
            ),
        }
        for person_id in reviewed_person_ids(scene)
    }
    return {
        "review_type": "vlm_prefilled_human_editable",
        "scene": {
            "original_description": str(
                scene.get("spatial_setting", "")
            ).strip(),
            "reviewed_description": scene_description.strip(),
            "original_condition": str(
                scene.get("whole_scene_description", scene.get("target_condition", ""))
            ).strip(),
            "reviewed_condition": scene_condition.strip(),
        },
        "people": person_answers,
        "original_people": original_people,
        "groups": group_answers,
        "original_groups": original_groups,
        "overall_quality_rating": quality_rating,
        "weak_field_types": weak_fields,
    }


def sync_compact_review_to_retrieval(
    study: dict[str, Any], scene_id: str, review: dict[str, Any]
) -> None:
    """Expose reviewed compact fields through the existing retrieval schema."""
    scene = study["scenes"][scene_id]
    proposal_scene_id = scene.get("scene_state_id", scene_id)
    proposals = study.get("vlm_proposals", {}).get(proposal_scene_id, {})
    scene_state: dict[str, Any] = {}
    for person_id in reviewed_person_ids(scene):
        reviewed_person = review.get("people", {}).get(person_id, {})
        proposal = proposals.get(person_id, {})
        person_state: dict[str, Any] = {}
        for section, when in (
            ("current_state", "current"),
            ("possible_next_state", "next"),
        ):
            proposed_fields = proposal_state(proposal, when)
            reviewed_fields = reviewed_person.get(section, {})
            person_state[section] = {}
            for field_name, proposed_text in proposed_fields.items():
                reviewed_text = str(
                    reviewed_fields.get(field_name, proposed_text)
                ).strip()
                changed = reviewed_text != str(proposed_text).strip()
                person_state[section][field_name] = {
                    "proposal": str(proposed_text).strip(),
                    "review": "Disagree" if changed else "Agree",
                    "correction": reviewed_text if changed else None,
                }
            if when == "current":
                proposed_objects = compact_person_fields(
                    proposal, "current"
                )["salient_objects"]
                reviewed_objects = str(
                    reviewed_fields.get("salient_objects", proposed_objects)
                ).strip()
                objects_changed = reviewed_objects != proposed_objects
                person_state[section]["salient_objects"] = {
                    "proposal": proposed_objects,
                    "review": "Disagree" if objects_changed else "Agree",
                    "correction": reviewed_objects if objects_changed else None,
                    "proposal_source": (
                        "vlm" if proposed_objects else "not_available"
                    ),
                    "object_names": salient_object_names(reviewed_objects),
                }
        scene_state[person_id] = person_state

    groups = [
        {
            "group_id": str(group.get("group_id", "Group")),
            "member_ids": [
                str(value)
                for value in group.get("member_ids", [])
                if str(value).strip()
            ],
            "shared_activity_or_relation": str(
                group.get("shared_activity_or_relation", "")
            ).strip(),
            "source": "compact_human_review",
            "review": "Reviewed",
        }
        for group in review.get("groups", [])
        if len(group.get("member_ids", [])) >= 2
    ]
    scene_data = review.get("scene", {})
    st.session_state.answers["scene_state"] = scene_state
    st.session_state.answers["whole_scene_check"] = {
        "spatial_setting": str(
            scene_data.get("reviewed_description", "")
        ).strip(),
        "agreement": review.get("overall_quality_rating"),
        "check_type": "compact_scene_review",
        "important_objects": "",
    }
    st.session_state.answers["scene_notes"] = (
        "Reviewed whole-scene condition:\n"
        + str(scene_data.get("reviewed_condition", "")).strip()
    )
    st.session_state.answers["social_group_review"] = {
        "answer": "Yes" if groups else "No",
        "review": "Compact human review",
        "groups": groups,
        "proposal_groups": review.get("original_groups", []),
        "proposal_text": format_group_members(
            review.get("original_groups", [])
        ),
        "correction_text": "",
        "proposal_reviews": [],
        "unanswered_proposal_ids": [],
    }
    st.session_state.answers["person_review_selection"] = {
        "reviewed_person_ids": reviewed_person_ids(scene),
        "omitted_person_ids": [
            person_id
            for person_id in scene.get("person_ids", [])
            if person_id not in reviewed_person_ids(scene)
        ],
        "maximum_reviewed_people": MAX_REVIEWED_PEOPLE,
    }


def compact_reasoning_answer(scene_id: str) -> dict[str, Any]:
    """Read the short independent-reasoning fields on the combined page."""
    details = str(
        st.session_state.get(f"compact_{scene_id}_reasoning_details", "")
    ).strip()
    explanation = str(
        st.session_state.get(f"compact_{scene_id}_reasoning_why", "")
    ).strip()
    social_rules = str(
        st.session_state.get(f"compact_{scene_id}_reasoning_rules", "")
    ).strip()
    return {
        "decision_factors": details,
        "decision_evidence": explanation,
        "selected_detail_ids": [],
        "selected_details": [],
        "selection_reasons": {},
        "scope_selections": [],
        "scope_reasoning": [],
        "social_expectations": [],
        "person_reasoning": {},
        "short_reason": explanation,
        "task_difference": "",
        "scene_social_norms": social_rules,
        "answer_format": "compact_combined_page",
    }


def compact_instruction_answer(
    scene_id: str, person_ids: list[str]
) -> dict[str, Any]:
    """Read the short motion, communication, and coordination answers."""
    communication_needed = st.session_state.get(
        f"compact_{scene_id}_communication_needed"
    )
    coordination_needed = st.session_state.get(
        f"compact_{scene_id}_coordination_needed"
    )
    return {
        "motion": str(
            st.session_state.get(f"compact_{scene_id}_motion", "")
        ).strip(),
        "communication_needed": communication_needed,
        "communication": str(
            st.session_state.get(f"compact_{scene_id}_communication", "")
        ).strip(),
        "communication_purpose": "",
        "coordination_needed": coordination_needed,
        "coordination_people": [
            person_id
            for person_id in st.session_state.get(
                f"compact_{scene_id}_coordination_people", []
            )
            if person_id in person_ids
        ],
        "coordination": str(
            st.session_state.get(f"compact_{scene_id}_coordination", "")
        ).strip(),
        "answer_format": "compact_combined_page",
    }


def reviewed_reasoning_sources(
    review: dict[str, Any], person_ids: list[str], robot_task: str = ""
) -> dict[str, str]:
    """Give each reviewed scene and person field a stable ID."""
    sources: dict[str, str] = {}
    scene = review.get("scene", {})
    for field_id, label, value in (
        ("scene.robot_task", "Robot task", robot_task),
        ("scene.place", "Place", scene.get("reviewed_description", "")),
        ("scene.condition", "Whole scene", scene.get("reviewed_condition", "")),
    ):
        if str(value).strip():
            sources[field_id] = f"Scene · {label}: {str(value).strip()}"

    for person_id in person_ids:
        person = review.get("people", {}).get(person_id, {})
        for state_name, when, time_label in (
            ("current_state", "current", "Now"),
            ("possible_next_state", "next", "Next"),
        ):
            fields = person.get(state_name, {})
            for field_name, label in compact_person_field_labels(when):
                value = str(fields.get(field_name, "")).strip()
                if value:
                    sources[f"{person_id}.{time_label.lower()}.{field_name}"] = (
                        f"{person_id} · {time_label} · {label}: {value}"
                    )

    return sources


@st.cache_data
def reasoning_image_data(image_path: str) -> str:
    mime_type = mimetypes.guess_type(image_path)[0] or "image/png"
    encoded = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


@st.cache_data
def reasoning_person_boxes(
    marked_image_path: str, person_ids: tuple[str, ...]
) -> list[dict[str, Any]]:
    """Locate the existing person markers without adding new annotations."""
    image_path = Path(marked_image_path)
    boxes_path = image_path.with_name(f"{image_path.stem}.yoloe_bbox.json")
    review_path = image_path.with_name(f"{image_path.stem}_person_review.json")
    if boxes_path.is_file() and review_path.is_file():
        image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        detections = json.loads(boxes_path.read_text(encoding="utf-8"))
        review = json.loads(review_path.read_text(encoding="utf-8"))
        if (detections.get("image_sha256") != image_hash
                or review.get("image_sha256") != image_hash):
            raise ValueError("The person boxes do not match this image.")
        source_to_reviewed = review.get("reviewed_id_to_source_id") or {}
        boxes_by_source = {
            str(item.get("id")): item.get("box_xyxy")
            for item in detections.get("detections") or []
        }
        with Image.open(image_path) as raw_image:
            width, height = raw_image.size
        result = []
        for person_id in person_ids:
            box = boxes_by_source.get(str(source_to_reviewed.get(person_id, "")))
            if not isinstance(box, list) or len(box) != 4:
                continue
            left, top, right, bottom = map(float, box)
            result.append({
                "id": person_id,
                "color": "#%02x%02x%02x" % person_color(person_id),
                "left": 100 * left / width,
                "top": 100 * top / height,
                "width": 100 * (right - left) / width,
                "height": 100 * (bottom - top) / height,
            })
        return result
    image = Image.open(marked_image_path).convert("RGB")
    pixels = np.asarray(image)
    boxes = []
    for person_id in person_ids:
        mask = np.all(
            pixels == np.asarray(person_color(person_id), dtype=np.uint8),
            axis=2,
        )
        components, count = ndimage.label(mask)
        if not count:
            continue
        sizes = ndimage.sum(mask, components, range(1, count + 1))
        rows, columns = np.where(components == int(np.argmax(sizes)) + 1)
        if not len(rows):
            continue
        left, right = int(columns.min()), int(columns.max())
        top, bottom = int(rows.min()), int(rows.max())
        boxes.append({
            "id": person_id,
            "color": "#%02x%02x%02x" % person_color(person_id),
            "left": 100 * left / image.width,
            "top": 100 * top / image.height,
            "width": 100 * (right - left + 1) / image.width,
            "height": 100 * (bottom - top + 1) / image.height,
        })
    return boxes


def reasoning_source_label(field_id: str) -> str:
    """Show short field names while retaining full reviewed text in storage."""
    if field_id == "scene.robot_task":
        return "Robot task"
    if field_id == "scene.place":
        return "Place"
    if field_id == "scene.condition":
        return "Whole scene"
    parts = field_id.split(".")
    if len(parts) != 3:
        return field_id
    _, when, field_name = parts
    labels = dict(compact_person_field_labels(
        "current" if when == "now" else "next"
    ))
    return f"{'Now' if when == 'now' else 'Next'} · {labels.get(field_name, field_name)}"


@st.fragment
def render_retrieval_plan_review(
    study: dict[str, Any], scene_id: str, review: dict[str, Any],
    robot_task: str, raw_image_path: Path, marked_image_path: Path,
) -> bool:
    """Review proposed retrieval groups and keywords before social norm answers."""
    proposed = study["scenes"][scene_id].get("retrieval_groups") or []
    if not proposed:
        return True

    person_ids = list(review.get("people", {}))
    sources = reviewed_reasoning_sources(review, person_ids, robot_task)
    def review_id(field_id: str) -> str:
        if field_id == "scene.whole_scene":
            return "scene.condition"
        if field_id == "scene.task":
            return "scene.robot_task"
        person_aliases = {
            "role": "contextual_role",
            "objects": "salient_objects",
            "position": "spatial_relationship",
        }
        parts = field_id.split(".")
        if len(parts) == 3:
            parts[2] = person_aliases.get(parts[2], parts[2])
            return ".".join(parts)
        return field_id

    fingerprint = hashlib.sha256(json.dumps(
        {"proposal": proposed, "reviewed_sources": sources, "review_ui_version": 9},
        sort_keys=True, ensure_ascii=False,
    ).encode("utf-8")).hexdigest()
    state_key = f"retrieval_plan_{scene_id}"
    plan = st.session_state.get(state_key)
    if not isinstance(plan, dict) or plan.get("fingerprint") != fingerprint:
        if isinstance(plan, dict):
            for old_group in plan.get("groups", []):
                old_id = old_group.get("group_id", "")
                st.session_state.pop(
                    f"retrieval_plan_{scene_id}_{old_id}_decision", None
                )
                st.session_state.pop(
                    f"retrieval_plan_{scene_id}_{old_id}_social_info", None
                )
                st.session_state.pop(
                    f"retrieval_plan_{scene_id}_{old_id}_keywords", None
                )
                for old_index, _ in enumerate(old_group.get("search_phrases", []), 1):
                    st.session_state.pop(
                        f"retrieval_plan_{scene_id}_{old_id}_phrase_{old_index}", None
                    )
                    st.session_state.pop(
                        f"retrieval_plan_{scene_id}_{old_id}_rating_{old_index}", None
                    )
            st.session_state.pop(f"retrieval_plan_active_picker_{scene_id}", None)
            st.session_state.pop(
                f"retrieval_plan_{scene_id}_missing_group_answer", None
            )
            for old_cycle in range(int(plan.get("missing_cycle", 0)) + 1):
                st.session_state.pop(
                    f"retrieval_plan_{scene_id}_missing_group_answer_{old_cycle}", None
                )
        st.session_state.pop(f"retrieval_plan_saved_{scene_id}", None)
        st.session_state.pop(f"retrieval_plan_{scene_id}_attention", None)
        st.session_state.answers.pop("retrieval_plan_review", None)
        st.session_state.answers.pop("retrieval_plan_attention_check", None)
        groups = []
        for index, group in enumerate(proposed, 1):
            group_id = str(group.get("query_id") or f"Q{index}")
            groups.append({
                "group_id": group_id,
                "proposal_field_ids": list(group.get("field_ids") or []),
                "field_ids": list(dict.fromkeys(
                    review_id(field_id) for field_id in group.get("field_ids") or []
                    if review_id(field_id) in sources
                )),
                "search_phrases": [
                    {
                        "phrase_id": str(
                            phrase.get("phrase_id") or f"{group_id}-K{phrase_index}"
                        ),
                        "text": str(phrase.get("text", "")),
                        "source_field_ids": list(dict.fromkeys(
                            review_id(field_id)
                            for field_id in phrase.get("source_field_ids") or []
                            if review_id(field_id) in sources
                        )),
                    }
                    for phrase_index, phrase in enumerate(
                        group.get("search_phrases") or [], 1
                    )
                ],
            })
        plan = {
            "fingerprint": fingerprint, "groups": groups,
            "next_added_id": 1, "current_index": 0,
            "missing_group_answer": None,
            "missing_cycle": 0,
            "phase": "proposed",
        }
        st.session_state[state_key] = plan
    groups = plan["groups"]

    st.markdown("### Check the details and keywords")
    st.html("""<style>
        html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            scrollbar-gutter: stable;
            overflow-anchor: none;
        }
    </style>""")

    fields_by_scope: dict[str, list[dict[str, str]]] = {}
    fields_by_id: dict[str, dict[str, str]] = {}
    for field_id, source_text in sources.items():
        scope = "Scene" if field_id.startswith("scene.") else field_id.split(".")[0]
        when = field_id.split(".")[1] if field_id.count(".") > 1 else ""
        label = reasoning_source_label(field_id)
        label = label.removeprefix("Now · ").removeprefix("Next · ")
        field = {
            "id": field_id, "scope": scope,
            "group": "Now" if when == "now" else "Next" if when == "next" else "Scene",
            "label": label, "text": source_text.split(": ", 1)[-1],
        }
        fields_by_scope.setdefault(scope, []).append(field)
        fields_by_id[field_id] = field

    if plan.get("phase") == "summary":
        st.image(numbered_people_image(str(marked_image_path), tuple(person_ids)), width="stretch")
        kept_groups = [
            item for item in groups
            if item.get("decision") in ("Yes", "Partly", "Added")
        ]
        for number, item in enumerate(kept_groups, 1):
            st.markdown(f"#### Combination {number}")
            for field_id in item.get("field_ids", []):
                field = fields_by_id.get(field_id)
                if not field:
                    continue
                st.markdown(f"- {field['text']}")
            keyword_list = ", ".join(
                phrase["text"] for phrase in item.get("search_phrases", [])
                if phrase.get("text", "").strip()
            )
            st.write(f"Keywords: {keyword_list}")
            social_key = (
                f"retrieval_plan_{scene_id}_{item['group_id']}_social_info"
            )
            st.session_state.setdefault(
                social_key, item.get("social_information", "")
            )
            item["social_information"] = st.text_area(
                "Social norm or social information",
                key=social_key, height=80,
            )

        st.markdown("#### Is an important combination missing?")
        missing_key = (
            f"retrieval_plan_{scene_id}_missing_group_answer_"
            f"{plan.get('missing_cycle', 0)}"
        )
        missing_answer = st.radio(
            "Is there another combination of details and keywords that should be shown?",
            options=("No", "Yes"), index=None, horizontal=True, key=missing_key,
        )
        plan["missing_group_answer"] = missing_answer
        if missing_answer == "Yes":
            draft = plan.setdefault("draft", {
                "group_id": f"U{plan['next_added_id']}",
                "proposal_field_ids": [], "field_ids": [],
                "search_phrases": [], "social_information": "",
                "decision": "Added",
            })
            draft_id = draft["group_id"]
            selected_ids = [
                field_id for field_id in draft["field_ids"]
                if field_id in fields_by_id
            ]
            initial_scope = (
                "Scene" if not selected_ids or selected_ids[0].startswith("scene.")
                else selected_ids[0].split(".", 1)[0]
            )
            picker_result = REASONING_IMAGE_PICKER(
                data={
                    "image": reasoning_image_data(str(raw_image_path)),
                    "boxes": reasoning_person_boxes(
                        str(marked_image_path), tuple(person_ids)
                    ),
                    "other_scopes": ["Scene", *person_ids],
                    "fields_by_scope": fields_by_scope,
                    "fields_by_id": fields_by_id,
                    "selected_ids": selected_ids,
                    "selection_revision": 3,
                    "scope": initial_scope,
                    "plain_fields": True,
                    "idea_key": f"retrieval:{scene_id}:{draft_id}",
                },
                key=f"retrieval_plan_picker_{scene_id}_{draft_id}",
            )
            selection = picker_result.get("selection")
            if isinstance(selection, dict):
                draft["field_ids"] = list(dict.fromkeys(
                    field_id for field_id in selection.get("ids", [])
                    if field_id in fields_by_id
                ))
            keyword_key = f"retrieval_plan_{scene_id}_{draft_id}_keywords"
            keyword_text = st.text_input(
                "Keywords", key=keyword_key,
                help="Separate keywords with commas.",
            )
            keywords = list(dict.fromkeys(
                word.strip() for word in keyword_text.split(",") if word.strip()
            ))
            draft["search_phrases"] = [
                {
                    "phrase_id": f"{draft_id}-K{index}",
                    "text": word,
                    "source_field_ids": draft["field_ids"][:],
                }
                for index, word in enumerate(keywords, 1)
            ]
            social_key = f"retrieval_plan_{scene_id}_{draft_id}_social_info"
            draft["social_information"] = st.text_area(
                "Briefly state the social information this suggests.",
                key=social_key, height=80,
            )
            if st.button(
                "Save and next", type="primary",
                key=f"retrieval_plan_{scene_id}_{draft_id}_save_next",
            ):
                if (
                    not draft["field_ids"] or not keywords
                    or not draft["social_information"].strip()
                ):
                    st.warning("Select details. Add keywords and a social norm.")
                else:
                    groups.append(draft.copy())
                    plan["next_added_id"] += 1
                    plan.pop("draft", None)
                    plan["missing_cycle"] = int(plan.get("missing_cycle", 0)) + 1
                    st.rerun()

        answer = {
            "answer_format": "retrieval_plan_review_v4",
            "proposal_fingerprint": fingerprint,
            "missing_group_answer": missing_answer,
            "groups": [
                {
                    "group_id": item["group_id"],
                    "decision": item.get("decision", "Unanswered"),
                    "proposal_field_ids": item["proposal_field_ids"],
                    "field_ids": item["field_ids"],
                    "search_phrases": item["search_phrases"],
                    "social_information": item.get("social_information", ""),
                }
                for item in groups
            ],
        }
        current_hash = hashlib.sha256(json.dumps(
            answer, sort_keys=True, ensure_ascii=False,
        ).encode("utf-8")).hexdigest()
        if missing_answer != "No":
            st.session_state.answers.pop("retrieval_plan_attention_check", None)
            return False
        invalid = any(
            item["decision"] == "Unanswered"
            or (item["decision"] in ("Yes", "Partly", "Added")
                and not item["social_information"].strip())
            or (item["decision"] in ("Partly", "Added")
                and (not item["field_ids"] or not item["search_phrases"]))
            for item in answer["groups"]
        )
        if invalid and not DESIGNER_MODE:
            st.warning("Complete each social-information answer and edited group.")
            return False
        attention_key = f"retrieval_plan_{scene_id}_attention"
        if st.session_state.get(attention_key) not in (None, "Yes", "No", "Not sure"):
            st.session_state.pop(attention_key)
        attention_answer = st.radio(
            "Attention check: Please select No.",
            options=("Yes", "No", "Not sure"),
            index=None,
            horizontal=True,
            key=attention_key,
        )
        if st.button(
            "Save and continue", type="primary",
            key=f"retrieval_plan_{scene_id}_attention_save",
        ):
            if attention_answer is None:
                st.warning("Answer the attention check before continuing.")
                return False
            if attention_answer != "No":
                if not DESIGNER_MODE:
                    st.session_state.attention_failed = True
                    st.query_params["exit"] = "attention_failed"
                    st.rerun()
                st.warning("The attention check was not passed.")
                return False
            st.session_state.answers["retrieval_plan_review"] = answer
            st.session_state.answers["retrieval_plan_attention_check"] = {
                "instruction": "Please select No.",
                "selected": attention_answer,
                "passed": True,
            }
            st.session_state[f"retrieval_plan_saved_{scene_id}"] = current_hash
            st.session_state.questionnaire_stage = 2
            st.session_state.sync_preview_stage = True
            st.rerun()
        return False

    current_index = min(int(plan.get("current_index", 0)), len(proposed) - 1)
    group = groups[current_index]
    group_id = group["group_id"]
    selected_ids = [field_id for field_id in group["field_ids"] if field_id in sources]
    is_added = group_id.startswith("U")
    decision_key = f"retrieval_plan_{scene_id}_{group_id}_decision"
    if is_added:
        decision = "Added"
    else:
        decision = None
    group["decision"] = decision or "Unanswered"

    original_phrases = group["search_phrases"]
    original_text = ", ".join(
        phrase["text"].strip() for phrase in original_phrases
        if phrase.get("text", "").strip()
    )
    keyword_key = f"retrieval_plan_{scene_id}_{group_id}_keywords"
    st.session_state.setdefault(keyword_key, original_text)

    if not is_added:
        source_person_ids = list(dict.fromkeys(
            field_id.split(".", 1)[0]
            for field_id in selected_ids
            if len(field_id.split(".", 1)) == 2
            and field_id.split(".", 1)[0] in person_ids
        ))
        if source_person_ids:
            st.image(
                focused_people_image(str(marked_image_path), tuple(source_person_ids)),
                width="stretch",
            )
        else:
            st.image(str(raw_image_path), width="stretch")

        st.markdown("**Details**")
        for field_id in selected_ids:
            field = fields_by_id[field_id]
            st.markdown(f"- {field['text']}")
        st.markdown("**Keywords**")
        st.write(original_text or "No keywords provided.")

        decision = st.segmented_control(
            "Do these details and keywords suggest a social norm or social information?",
            options=("Yes", "No", "Partly"),
            key=decision_key,
            default=None,
            width="stretch",
        )
        group["decision"] = decision or "Unanswered"

    if is_added or decision == "Partly":
        if is_added:
            st.markdown("#### Add a missing combination")
        initial_scope = (
            "Scene" if not selected_ids or selected_ids[0].startswith("scene.")
            else selected_ids[0].split(".", 1)[0]
        )
        result = REASONING_IMAGE_PICKER(
            data={
                "image": reasoning_image_data(str(raw_image_path)),
                "boxes": reasoning_person_boxes(
                    str(marked_image_path), tuple(person_ids)
                ),
                "other_scopes": ["Scene", *person_ids],
                "fields_by_scope": fields_by_scope,
                "fields_by_id": fields_by_id,
                "selected_ids": selected_ids,
                "selection_revision": 3,
                "scope": initial_scope,
                "plain_fields": True,
                "idea_key": f"retrieval:{scene_id}:{group_id}",
            },
            key=f"retrieval_plan_picker_{scene_id}_{group_id}",
        )
        selection = result.get("selection")
        if isinstance(selection, dict):
            group["field_ids"] = list(dict.fromkeys(
                field_id for field_id in selection.get("ids", [])
                if field_id in sources
            ))
            selected_ids = group["field_ids"]
        keyword_text = st.text_input(
            "Keywords", key=keyword_key,
            help="Separate keywords with commas.",
        )
        keywords = list(dict.fromkeys(
            word.strip() for word in keyword_text.split(",") if word.strip()
        ))
        old_by_text = {
            phrase.get("text", "").strip().casefold(): phrase
            for phrase in original_phrases if phrase.get("text", "").strip()
        }
        group["search_phrases"] = []
        for phrase_index, word in enumerate(keywords, 1):
            prior = old_by_text.get(word.casefold(), {})
            source_ids = [
                field_id for field_id in prior.get("source_field_ids", [])
                if field_id in selected_ids
            ] or selected_ids[:]
            group["search_phrases"].append({
                "phrase_id": prior.get("phrase_id", f"{group_id}-K{phrase_index}"),
                "text": word,
                "source_field_ids": source_ids,
            })
    else:
        keywords = [
            phrase["text"].strip() for phrase in original_phrases
            if phrase.get("text", "").strip()
        ]

    if decision in ("Yes", "Partly", "Added"):
        group["social_information"] = st.text_area(
            "Briefly state the social information this suggests.",
            key=f"retrieval_plan_{scene_id}_{group_id}_social_info",
            height=80,
        )
    else:
        group["social_information"] = ""

    controls = st.columns(2)
    if current_index > 0:
        if controls[0].button("Previous group", key=f"retrieval_plan_{scene_id}_previous"):
            plan["current_index"] -= 1
            st.rerun()
    else:
        controls[0].write("")

    if controls[1].button(
        "Save and next", type="primary",
        key=f"retrieval_plan_{scene_id}_{group_id}_next",
    ):
        invalid = (
            not decision or decision == "Unanswered"
            or (decision in ("Yes", "Partly")
                and not str(group.get("social_information", "")).strip())
            or (decision == "Partly" and (not selected_ids or not keywords))
        )
        if not DESIGNER_MODE and invalid:
            st.warning("Choose an answer and complete the requested fields.")
        elif current_index < len(proposed) - 1:
            plan["current_index"] += 1
            st.rerun()
        else:
            plan["phase"] = "summary"
            st.rerun()
    return False


def render_linked_reasoning(
    scene_id: str, review: dict[str, Any], robot_task: str,
    raw_image_path: Path, marked_image_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Let one idea cite fields from several people and the whole scene."""
    person_ids = list(review.get("people", {}))
    sources = reviewed_reasoning_sources(review, person_ids, robot_task)
    st.markdown(
        "### As the robot continues its task, what social norms should it follow? "
        "Why do you think so?"
    )
    st.write(
        "Select Scene or a person in the image to view details. "
        "Choose the details that lead you to one social norm. "
        "You can combine the robot task, scene details, and details about several people. "
        "Write the norm and explain why it matters here. Add 2 or 3 ideas."
    )
    count_key = f"reasoning_card_count_{scene_id}"
    st.session_state.setdefault(count_key, 1)
    idea_values_key = f"reasoning_idea_values_{scene_id}"
    idea_values = st.session_state.setdefault(idea_values_key, {})
    for card_id in range(1, st.session_state[count_key] + 1):
        idea = idea_values.setdefault(str(card_id), {
            "selected_ids": [],
            "selection_revision": 0,
            "scope": "Scene",
            "social_expectation": "",
        })
        idea.setdefault("social_expectation", "")
        idea.setdefault("selection_revision", 0)
        idea["selected_ids"] = [
            field_id for field_id in idea["selected_ids"] if field_id in sources
        ]
        if idea["scope"] not in ("Scene", *person_ids):
            idea["scope"] = "Scene"
        widget_key = f"reasoning_link_{scene_id}_{card_id}_social_expectation"
        if widget_key in st.session_state:
            idea["social_expectation"] = st.session_state[widget_key]

    active_key = f"reasoning_active_idea_{scene_id}"
    pending_active_key = f"reasoning_pending_active_idea_{scene_id}"
    if pending_active_key in st.session_state:
        st.session_state[active_key] = st.session_state.pop(pending_active_key)
    if st.session_state[count_key] > 1:
        if st.session_state.get(active_key, 1) > st.session_state[count_key]:
            st.session_state[active_key] = st.session_state[count_key]
        active_card = st.segmented_control(
            "Edit idea",
            options=list(range(1, st.session_state[count_key] + 1)),
            key=active_key,
        ) or 1
    else:
        active_card = 1
        st.session_state[active_key] = 1
    active_idea = idea_values[str(active_card)]

    fields_by_scope: dict[str, list[dict[str, str]]] = {}
    fields_by_id: dict[str, dict[str, str]] = {}
    for field_id, source_text in sources.items():
        scope = "Scene" if field_id.startswith("scene.") else field_id.split(".")[0]
        when = field_id.split(".")[1] if field_id.count(".") > 1 else ""
        label = reasoning_source_label(field_id)
        if label.startswith("Now · "):
            label = label.removeprefix("Now · ")
        elif label.startswith("Next · "):
            label = label.removeprefix("Next · ")
        field = {
            "id": field_id,
            "scope": scope,
            "group": "Now" if when == "now" else "Next" if when == "next" else "Scene",
            "label": label,
            "text": source_text.split(": ", 1)[-1],
        }
        fields_by_scope.setdefault(scope, []).append(field)
        fields_by_id[field_id] = field

    result = REASONING_IMAGE_PICKER(
        data={
            "image": reasoning_image_data(str(raw_image_path)),
            "boxes": reasoning_person_boxes(
                str(marked_image_path), tuple(person_ids)
            ),
            "other_scopes": ["Scene", *person_ids],
            "fields_by_scope": fields_by_scope,
            "fields_by_id": fields_by_id,
            "selected_ids": active_idea["selected_ids"],
            "selection_revision": active_idea["selection_revision"],
            "scope": active_idea["scope"],
            "idea_key": f"{scene_id}:{active_card}",
        },
        key=f"reasoning_image_picker_{scene_id}_{active_card}",
    )
    selection = result.get("selection")
    if (isinstance(selection, dict)
            and selection.get("revision") == active_idea["selection_revision"]):
        active_idea["selected_ids"] = list(dict.fromkeys(
            field_id for field_id in selection.get("ids", [])
            if field_id in sources
        ))
        active_idea["scope"] = str(selection.get("scope", ""))

    with st.container(border=True):
        st.markdown(f"#### Idea {active_card}")
        selected_ids = [
            field_id for field_id in active_idea["selected_ids"]
            if field_id in sources
        ]
        if selected_ids:
            st.markdown("Details for this idea")
            for field_id in selected_ids:
                remove_column, detail_column = st.columns(
                    [1, 10], vertical_alignment="center", gap="small"
                )
                with remove_column:
                    if st.button(
                        "×",
                        key=f"reasoning_remove_{scene_id}_{active_card}_{field_id}",
                        help=f"Remove {reasoning_source_label(field_id)}",
                    ):
                        active_idea["selected_ids"] = [
                            selected_id for selected_id in active_idea["selected_ids"]
                            if selected_id != field_id
                        ]
                        active_idea["selection_revision"] += 1
                        st.rerun()
                with detail_column:
                    st.markdown(sources[field_id])
        else:
            st.caption("Select details from the image above.")
        expectation_key = f"reasoning_link_{scene_id}_{active_card}_social_expectation"
        st.session_state.setdefault(expectation_key, active_idea["social_expectation"])
        active_idea["social_expectation"] = st.text_area(
            "State the social norm and why it matters here.",
            height=90,
            key=expectation_key,
        ).strip()

    links: list[dict[str, Any]] = []
    for index in range(st.session_state[count_key]):
        card_id = index + 1
        idea = idea_values[str(card_id)]
        selected_ids = [field_id for field_id in idea["selected_ids"] if field_id in sources]
        links.append(
            {
                "idea_id": f"R{card_id}",
                "selected_detail_ids": selected_ids,
                "selected_details": [
                    {"field_id": field_id, "text": sources[field_id]}
                    for field_id in selected_ids
                ],
                "social_expectation": str(idea["social_expectation"]).strip(),
                "social_norm": str(idea["social_expectation"]).strip(),
            }
        )

    st.session_state[idea_values_key] = idea_values
    add_column, remove_column, _ = st.columns([2, 1.5, 2])
    with add_column:
        if st.button(
            "Save idea and add another",
            disabled=st.session_state[count_key] >= 3,
            width="stretch",
        ):
            if (
                not active_idea["selected_ids"]
                or not active_idea["social_expectation"]
            ):
                st.warning("Select details and write a social norm before adding another idea.")
            else:
                active_idea["saved"] = True
                st.session_state[count_key] += 1
                st.session_state[pending_active_key] = st.session_state[count_key]
                st.rerun()
    with remove_column:
        if st.button("Remove last idea", disabled=st.session_state[count_key] <= 1):
            idea_values.pop(str(st.session_state[count_key]), None)
            st.session_state[count_key] -= 1
            st.session_state[pending_active_key] = min(
                active_card, st.session_state[count_key]
            )
            st.rerun()
    return links, sources


def render_compact_scene_review(
    study: dict[str, Any], scene_id: str
) -> None:
    """Show one low-effort review page before the current detailed pages."""
    scene = study["scenes"][scene_id]
    proposal_scene_id = scene.get("scene_state_id", scene_id)
    proposals = study.get("vlm_proposals", {}).get(proposal_scene_id, {})
    person_ids = reviewed_person_ids(scene)
    groups = compact_group_proposals(study, scene_id)
    raw_image_path = SAMPLE_DATA / scene["raw_image"]
    marked_image_path = SAMPLE_DATA / scene["image"]
    initialise_compact_review_fields(study, scene_id)

    st.subheader(f"1. {COMPACT_REVIEW_TITLE}")
    st.markdown("### Scene review")
    st.write(
        "Read the suggestions. Edit only information that is wrong or missing."
    )
    st.write(
        "This image shows what the robot sees. Imagine the robot at the "
        "bottom center of the image, facing forward."
    )

    st.image(numbered_people_image(str(marked_image_path), tuple(person_ids)), width=1200)
    _, _, robot_task = build_retrieval_context(study, scene_id)
    st.html(
        "<p>Current robot task: "
        f"<strong style='color: #c62828; font-weight: 800;'>"
        f"{html.escape(robot_task)}</strong></p>"
    )
    scene_description = st.text_area(
        "What kind of place is this?",
        key=f"compact_{scene_id}_scene_description",
        height=68,
    )
    scene_condition = st.text_area(
        "What is happening in the whole scene?",
        key=f"compact_{scene_id}_scene_condition",
        height=140,
    )

    with st.container(key=f"compact_people_review_{scene_id}"):
        st.html(
            """
            <style>
            [role="tablist"] [role="tab"] {
                min-height: 46px;
                min-width: 76px;
                margin-right: 6px;
                padding: 8px 20px;
                border: 2px solid var(--border-color, #b9cbd8);
                border-radius: 10px 10px 0 0;
                background: var(--secondary-background-color, #ffffff);
                color: var(--text-color, #17324d);
                font-size: 1.05rem !important;
                font-weight: 750 !important;
            }
            [role="tablist"] [role="tab"][aria-selected="true"] {
                border-color: #9f2638;
                background: #9f2638;
                color: #ffffff;
            }
            [role="tablist"] [data-baseweb="tab-highlight"] {
                display: none;
            }
            </style>
            """
        )
        st.markdown("### People review")
        person_tabs = st.tabs(
            person_ids, key=f"compact_people_review_tabs_{scene_id}"
        )
        compact_person_answers: dict[str, dict[str, Any]] = {}
        for person_id, person_tab in zip(person_ids, person_tabs):
            with person_tab:
                st.image(
                    focused_person_image(
                        str(marked_image_path), person_id
                    ),
                    width="stretch",
                )
                current_column, next_column = st.columns(2, gap="large")
                with current_column:
                    current_fields, changed_current_fields = (
                        render_compact_person_column(
                            scene_id,
                            person_id,
                            proposals.get(person_id, {}),
                            "current",
                            person_ids,
                            groups,
                        )
                    )
                with next_column:
                    next_fields, changed_next_fields = (
                        render_compact_person_column(
                            scene_id,
                            person_id,
                            proposals.get(person_id, {}),
                            "next",
                            person_ids,
                            groups,
                        )
                    )
                compact_person_answers[person_id] = {
                    "current_state": current_fields,
                    "possible_next_state": next_fields,
                    "changed_fields": {
                        "current": changed_current_fields,
                        "possible_next": changed_next_fields,
                    },
                }

    compact_group_answers = [
        {
            "group_id": group["group_id"],
            "member_ids": compact_group_member_ids(scene_id, group),
            "member_ids_text": ", ".join(
                compact_group_member_ids(scene_id, group)
            ),
            "shared_activity_or_relation": str(
                st.session_state.get(
                    f"compact_{scene_id}_{group['group_id']}_description",
                    group.get("shared_activity_or_relation", ""),
                )
            ).strip(),
        }
        for group in groups
    ]

    quality_rating = None
    weak_fields: list[str] = []
    if not DESIGNER_MODE:
        st.markdown("### Overall review")
        quality_rating = st.segmented_control(
            "How accurate are the suggestions overall?",
            options=(1, 2, 3, 4, 5),
            default=None,
            key=f"compact_{scene_id}_quality_rating",
            width="stretch",
        )
        weak_fields = st.multiselect(
            "Which parts need the most improvement?",
            options=(
                "Whole scene",
                "Roles",
                "Social cues",
                "Current activities",
                "Interactions with people",
                "Interactions with objects",
                "Nearby objects",
                "Interactions with the robot",
                "Movement",
                "Position relative to the robot",
                "Possible next activities",
                "Possible next movement",
                "Groups",
            ),
            key=f"compact_{scene_id}_weak_fields",
            placeholder="Optional",
        )

    empty_person_fields = [
        f"{person_id}: {field_name}"
        for person_id, person_answers in compact_person_answers.items()
        for state in ("current_state", "possible_next_state")
        for field_name, value in person_answers[state].items()
        if not value and field_name != "salient_objects"
    ]

    current_review = compact_review_record(
        study=study,
        scene_id=scene_id,
        scene_description=scene_description,
        scene_condition=scene_condition,
        person_answers=compact_person_answers,
        group_answers=compact_group_answers,
        quality_rating=quality_rating,
        weak_fields=weak_fields,
    )
    current_review_fingerprint = hashlib.sha256(
        json.dumps(
            current_review, ensure_ascii=False, sort_keys=True
        ).encode("utf-8")
    ).hexdigest()
    if (
        st.session_state.answers.get("compact_scene_review_confirmed")
        and st.session_state.answers.get("compact_scene_review_fingerprint")
        != current_review_fingerprint
    ):
        st.session_state.answers["compact_scene_review_confirmed"] = False

    if st.button("Confirm scene and people", type="primary"):
        if not DESIGNER_MODE and (not scene_description.strip() or not scene_condition.strip()):
            st.warning("Answer both scene questions before continuing.")
            return
        if not DESIGNER_MODE and quality_rating is None:
            st.warning("Rate the suggestions before continuing.")
            return
        if not DESIGNER_MODE and any(
            not group["shared_activity_or_relation"] for group in compact_group_answers
        ):
            st.warning("Describe each proposed group before continuing.")
            return
        if not DESIGNER_MODE and empty_person_fields:
            st.warning(
                "Keep an answer for every person field. If the image is "
                "unclear, write Cannot tell. Missing: "
                + ", ".join(empty_person_fields)
            )
            return
        st.session_state.answers["compact_scene_review"] = current_review
        st.session_state.answers["compact_scene_review_confirmed"] = True
        st.session_state.answers[
            "compact_scene_review_fingerprint"
        ] = current_review_fingerprint
        sync_compact_review_to_retrieval(study, scene_id, current_review)
        scene_state, scene_summary, robot_task = build_retrieval_context(
            study, scene_id
        )
        start_knowledge_review_job(
            "general",
            general_knowledge_payload(scene_id, scene_summary, robot_task, scene_state),
        )
        st.session_state.questionnaire_stage = 1
        st.session_state.sync_preview_stage = True
        st.rerun()

@st.fragment
def render_proxemic_score_controls(
    scene_id: str, person_ids: list[str], reasoning_fingerprint: str,
) -> bool:
    """Rerun the sliders without remounting the 3D preview above them."""
    scores_by_person = st.session_state.answers.setdefault(
        "proxemic_direction_scores", {}
    )
    if not isinstance(scores_by_person, dict):
        scores_by_person = {}
        st.session_state.answers["proxemic_direction_scores"] = scores_by_person
    for person_id in person_ids:
        saved = scores_by_person.get(person_id, {})
        for direction in ("front", "side", "rear"):
            key = f"proxemic_{scene_id}_{person_id}_{direction}"
            if key not in st.session_state:
                st.session_state[key] = float(saved.get(direction, 0.0))
    displayed_scores = {
        person_id: {
            direction: float(st.session_state[f"proxemic_{scene_id}_{person_id}_{direction}"])
            for direction in ("front", "side", "rear")
        }
        for person_id in person_ids
    }
    current_fingerprint = hashlib.sha256(json.dumps(
        {"reasoning": reasoning_fingerprint, "scores": displayed_scores},
        sort_keys=True,
    ).encode("utf-8")).hexdigest()
    ratings_saved = bool(
        st.session_state.answers.get("proxemic_direction_scores_fingerprint")
    )
    with st.container(key="proxemic_sliders"):
        for row_start in range(0, len(person_ids), 4):
            row_ids = person_ids[row_start:row_start + 4]
            for person_id, column in zip(row_ids, st.columns(4)):
                with column.container(border=True):
                    st.write(person_id)
                    for direction, label in (
                        ("front", "Front"),
                        ("side", "Both sides"),
                        ("rear", "Rear"),
                    ):
                        st.slider(
                            label,
                            min_value=0.0,
                            max_value=1.0,
                            step=0.05,
                            disabled=ratings_saved,
                            key=f"proxemic_{scene_id}_{person_id}_{direction}",
                        )
                    scores = {
                        direction: float(
                            st.session_state[f"proxemic_{scene_id}_{person_id}_{direction}"]
                        )
                        for direction in ("front", "side", "rear")
                    }
                    scores_by_person[person_id] = scores
    if st.button("Save space ratings", type="primary", disabled=ratings_saved):
        st.session_state.answers[
            "proxemic_direction_scores_fingerprint"
        ] = current_fingerprint
        st.rerun()
    return ratings_saved


def render_proxemic_annotation(
    scene_id: str, person_ids: list[str], reasoning_fingerprint: str,
    marked_image_path: Path, raw_image_path: Path,
) -> bool:
    """Show one stable 3D scene while the score controls rerun separately."""
    st.markdown("#### How much space should the robot leave around each person?")
    st.caption(
        "Score each direction from 0 to 1. A higher score means you want the robot "
        "to stay farther from that person in that direction."
    )
    scores_by_person = st.session_state.answers.setdefault(
        "proxemic_direction_scores", {}
    )
    if not isinstance(scores_by_person, dict):
        scores_by_person = {}
        st.session_state.answers["proxemic_direction_scores"] = scores_by_person
    for person_id in person_ids:
        saved = scores_by_person.get(person_id, {})
        for direction in ("front", "side", "rear"):
            key = f"proxemic_{scene_id}_{person_id}_{direction}"
            if key not in st.session_state:
                st.session_state[key] = float(saved.get(direction, 0.0))
    displayed_scores = {
        person_id: {
            direction: float(st.session_state[f"proxemic_{scene_id}_{person_id}_{direction}"])
            for direction in ("front", "side", "rear")
        }
        for person_id in person_ids
    }
    scene_markup, scene_height = proxemic_scene_html(
        person_ids, displayed_scores, PERSON_COLORS, raw_image_path
    )
    image_column, scene_column = st.columns(2, gap="medium")
    with image_column:
        st.image(numbered_people_image(str(marked_image_path), tuple(person_ids)), width="stretch")
    with scene_column:
        components.html(scene_markup, height=scene_height, scrolling=False)
    return render_proxemic_score_controls(
        scene_id, person_ids, reasoning_fingerprint
    )


def render_user_answer(study: dict[str, Any], scene_id: str) -> None:
    """Collect linked independent reasoning before system suggestions appear."""
    scene = study["scenes"][scene_id]
    person_ids = reviewed_person_ids(scene)
    marked_image_path = SAMPLE_DATA / scene["image"]
    raw_image_path = SAMPLE_DATA / scene["raw_image"]
    if not st.session_state.answers.get("compact_scene_review_confirmed"):
        st.info("Confirm the scene and people before writing your answer.")
        return

    scene_state, scene_summary, robot_task = build_retrieval_context(
        study, scene_id
    )
    st.subheader("2. User Answer")
    if not render_retrieval_plan_review(
        study, scene_id, st.session_state.answers["compact_scene_review"],
        robot_task, raw_image_path, marked_image_path,
    ):
        return


def render_space_and_action(study: dict[str, Any], scene_id: str) -> None:
    """Collect person-relative space ratings and the robot's next action."""
    if not st.session_state.answers.get("retrieval_plan_attention_check", {}).get("passed"):
        st.info("Complete the previous question before continuing.")
        return
    scene = study["scenes"][scene_id]
    person_ids = reviewed_person_ids(scene)
    marked_image_path = SAMPLE_DATA / scene["image"]
    raw_image_path = SAMPLE_DATA / scene["raw_image"]
    _, _, robot_task = build_retrieval_context(study, scene_id)
    st.subheader("3. Space and robot action")
    plan_answer = st.session_state.answers.get("retrieval_plan_review", {})
    detail_text = reviewed_reasoning_sources(
        st.session_state.answers["compact_scene_review"], person_ids, robot_task
    )
    reasoning_links = []
    for item in plan_answer.get("groups", []):
        if item.get("decision") not in ("Yes", "Partly", "Added"):
            continue
        selected_ids = [
            field_id for field_id in item.get("field_ids", [])
            if field_id in detail_text
        ]
        social_norm = str(item.get("social_information", "")).strip()
        if not selected_ids or not social_norm:
            continue
        reasoning_links.append({
            "idea_id": str(item["group_id"]),
            "selected_detail_ids": selected_ids,
            "selected_details": [
                {"field_id": field_id, "text": detail_text[field_id]}
                for field_id in selected_ids
            ],
            "social_expectation": social_norm,
            "social_norm": social_norm,
        })
    reasoning_fingerprint = hashlib.sha256(json.dumps(
        plan_answer, ensure_ascii=False, sort_keys=True,
    ).encode("utf-8")).hexdigest()
    if st.session_state.answers.get("user_reasoning_fingerprint") != reasoning_fingerprint:
        selected_detail_ids = list(dict.fromkeys(
            field_id for link in reasoning_links
            for field_id in link["selected_detail_ids"]
        ))
        selected_details = [
            {"field_id": field_id, "text": detail_text[field_id]}
            for field_id in selected_detail_ids
        ]
        decision_factors = "\n".join(
            item["text"] for item in selected_details
        )
        reasoning_answer = {
            "decision_factors": decision_factors.strip(),
            "decision_evidence": "",
            "selected_detail_ids": selected_detail_ids,
            "selected_details": selected_details,
            "linked_reasoning": reasoning_links,
            "selection_reasons": {},
            "scope_selections": [],
            "scope_reasoning": [],
            "social_expectations": [
                {
                    "idea_id": link["idea_id"],
                    "selected_detail_ids": link["selected_detail_ids"],
                    "social_expectation": link["social_expectation"],
                    "social_norm": link["social_norm"],
                }
                for link in reasoning_links
            ],
            "person_reasoning": {},
            "short_reason": "",
            "task_difference": "",
            "scene_social_norms": "\n".join(
                link["social_expectation"] for link in reasoning_links
            ),
            "answer_format": "reviewed_retrieval_social_norm_v1",
        }
        st.session_state.answers["independent_reasoning"] = reasoning_answer
        st.session_state.answers.pop("detail_knowledge_review", None)
        st.session_state.answers["independent_knowledge"] = decision_factors.strip()
        st.session_state.answers["reported_no_independent_knowledge"] = False
        st.session_state.answers["user_reasoning_fingerprint"] = reasoning_fingerprint
        detail_payload = detail_knowledge_payload(scene_id, robot_task)
        if detail_payload["ideas"]:
            start_knowledge_review_job("detail", detail_payload)

    if not render_proxemic_annotation(
        scene_id, person_ids, reasoning_fingerprint,
        marked_image_path, raw_image_path,
    ):
        return
    st.markdown("### What should the robot do next?")
    combination_options = [link["idea_id"] for link in reasoning_links]
    combination_labels = {
        link["idea_id"]: f"Combination {number}"
        for number, link in enumerate(reasoning_links, 1)
    }
    with st.container(border=True):
        for link in reasoning_links:
            sentences = []
            for detail in link["selected_details"]:
                sentence = detail["text"].split(": ", 1)[-1].strip()
                if sentence:
                    sentences.append(
                        sentence if sentence[-1] in ".!?" else sentence + "."
                    )
            st.markdown(
                "<p><strong>"
                f"{html.escape(combination_labels[link['idea_id']])}: "
                f"{html.escape(link['social_norm'])}"
                "</strong><br>"
                f"{html.escape(' '.join(sentences))}</p>",
                unsafe_allow_html=True,
            )
    st.markdown(f"**Current robot task:** {robot_task}")
    saved_instruction = st.session_state.answers.get(
        "independent_instruction", {}
    )
    if not isinstance(saved_instruction, dict):
        saved_instruction = {"motion": str(saved_instruction)}

    no_support_option = "__none_of_them_above__"

    def normalize_support_selection(widget_key: str) -> None:
        selected = st.session_state.get(widget_key, [])
        if no_support_option not in selected or len(selected) == 1:
            return
        st.session_state[widget_key] = (
            [no_support_option]
            if selected[-1] == no_support_option
            else [value for value in selected if value != no_support_option]
        )

    def supporting_combinations(answer_key: str) -> tuple[list[str], bool]:
        widget_key = f"instruction_{scene_id}_{answer_key}"
        default = [
            group_id for group_id in saved_instruction.get(answer_key, [])
            if group_id in combination_labels
        ]
        if saved_instruction.get(f"{answer_key}_none_of_them_above"):
            default = [no_support_option]
        selected = st.multiselect(
            "Select the combinations and social norms that support this answer.",
            options=[*combination_options, no_support_option],
            default=default,
            format_func=lambda group_id: (
                "None of them above" if group_id == no_support_option
                else combination_labels[group_id]
            ),
            key=widget_key,
            on_change=normalize_support_selection,
            args=(widget_key,),
        )
        return (
            [group_id for group_id in selected if group_id != no_support_option],
            no_support_option in selected,
        )

    motion_question = "Considering its next movement, what should the robot do to complete its task?"
    st.markdown(f"**{motion_question}**")
    motion = st.text_area(
        motion_question,
        value=str(saved_instruction.get("motion", "")),
        height=70,
        label_visibility="collapsed",
        placeholder=(
            "For example, the robot can continue, slow down, wait, stop, "
            "or change its route. Give your own answer."
        ),
        key=f"instruction_{scene_id}_motion",
    )
    motion_supporting_combinations, motion_no_support = supporting_combinations(
        "motion_supporting_combinations"
    )
    motion_reason = st.text_area(
        "Briefly explain why the robot should move this way.",
        value=str(saved_instruction.get("motion_reason", "")),
        height=70,
        key=f"instruction_{scene_id}_motion_reason",
    )
    communication_options = ("Yes", "No")
    communication_key = f"instruction_{scene_id}_communication_needed"
    if st.session_state.get(communication_key) not in (None, *communication_options):
        st.session_state.pop(communication_key)
    communication_question = "Does the robot need to say or signal anything?"
    st.markdown(f"**{communication_question}**")
    communication_needed = st.radio(
        communication_question,
        options=communication_options,
        index=(
            communication_options.index(saved_instruction["communication_needed"])
            if saved_instruction.get("communication_needed") in communication_options
            else None
        ),
        horizontal=True,
        label_visibility="collapsed",
        key=communication_key,
    )
    communication_people: list[str] = []
    communication = communication_purpose = ""
    communication_supporting_combinations: list[str] = []
    communication_no_support = False
    if communication_needed == "Yes":
        saved_communication_people = saved_instruction.get("communication_people")
        if not isinstance(saved_communication_people, list):
            saved_communication_people = [
                item.strip()
                for item in str(saved_instruction.get("communication_recipient", "")).split(",")
            ]
        communication_people = st.multiselect(
            "Who should the robot address?",
            options=person_ids,
            default=[
                person_id for person_id in saved_communication_people
                if person_id in person_ids
            ],
            key=f"instruction_{scene_id}_communication_people",
        )
        communication = st.text_area(
            "What should the robot say or signal?",
            value=str(saved_instruction.get("communication", "")),
            height=75,
            key=f"instruction_{scene_id}_communication",
        )
        communication_supporting_combinations, communication_no_support = supporting_combinations(
            "communication_supporting_combinations"
        )
        communication_purpose = st.text_area(
            "Briefly explain why the robot needs to communicate.",
            value=str(saved_instruction.get("communication_purpose", "")),
            height=75,
            key=f"instruction_{scene_id}_communication_purpose",
        )
    coordination_options = ("Yes", "No")
    coordination_key = f"instruction_{scene_id}_coordination_needed"
    if st.session_state.get(coordination_key) not in (None, *coordination_options):
        st.session_state.pop(coordination_key)
    coordination_question = "Does the robot need to coordinate its next move with anyone?"
    st.markdown(f"**{coordination_question}**")
    coordination_needed = st.radio(
        coordination_question,
        options=coordination_options,
        index=(
            coordination_options.index(saved_instruction["coordination_needed"])
            if saved_instruction.get("coordination_needed") in coordination_options
            else None
        ),
        horizontal=True,
        label_visibility="collapsed",
        key=coordination_key,
    )
    coordination_people: list[str] = []
    saved_coordination_people = saved_instruction.get(
        "coordination_people", []
    )
    if not isinstance(saved_coordination_people, list):
        saved_coordination_people = []
    coordination = coordination_reason = ""
    coordination_supporting_combinations: list[str] = []
    coordination_no_support = False
    if coordination_needed == "Yes":
        coordination_people = st.multiselect(
            "Who should the robot coordinate with?",
            options=person_ids,
            default=[
                person_id for person_id in saved_coordination_people
                if person_id in person_ids
            ],
            key=f"instruction_{scene_id}_coordination_people",
        )
        coordination = st.text_area(
            "What should the robot do to coordinate with them?",
            value=str(saved_instruction.get("coordination", "")),
            height=75,
            key=f"instruction_{scene_id}_coordination",
        )
        coordination_supporting_combinations, coordination_no_support = supporting_combinations(
            "coordination_supporting_combinations"
        )
        coordination_reason = st.text_area(
            "Briefly explain why the robot needs to coordinate.",
            value=str(saved_instruction.get("coordination_reason", "")),
            height=75,
            key=f"instruction_{scene_id}_coordination_reason",
        )

    if st.button("Save your instruction", type="primary"):
        if not DESIGNER_MODE and (not motion.strip() or not motion_reason.strip()):
            st.warning("Write the robot's next move and why it should make that move.")
            return
        if not DESIGNER_MODE and (communication_needed is None or coordination_needed is None):
            st.warning("Answer both instruction questions.")
            return
        if (
            not DESIGNER_MODE
            and communication_needed == "Yes"
            and (
                not communication_people
                or not communication.strip()
                or not communication_purpose.strip()
            )
        ):
            st.warning("Write who the robot should address, what it should say or signal, and why.")
            return
        if (
            not DESIGNER_MODE
            and coordination_needed == "Yes"
            and (not coordination_people or not coordination.strip() or not coordination_reason.strip())
        ):
            st.warning("Select who the robot should coordinate with. Write how and why.")
            return
        instruction_answer = {
            "motion": motion.strip(),
            "motion_reason": motion_reason.strip(),
            "motion_supporting_combinations": motion_supporting_combinations,
            "motion_supporting_combinations_none_of_them_above": motion_no_support,
            "communication_needed": communication_needed,
            "communication_recipient": (
                ", ".join(communication_people) if communication_needed == "Yes" else ""
            ),
            "communication_people": (
                communication_people if communication_needed == "Yes" else []
            ),
            "communication": communication.strip() if communication_needed == "Yes" else "",
            "communication_purpose": (
                communication_purpose.strip() if communication_needed == "Yes" else ""
            ),
            "communication_supporting_combinations": (
                communication_supporting_combinations
                if communication_needed == "Yes" else []
            ),
            "communication_supporting_combinations_none_of_them_above": (
                communication_no_support if communication_needed == "Yes" else False
            ),
            "coordination_needed": coordination_needed,
            "coordination_people": coordination_people if coordination_needed == "Yes" else [],
            "coordination": coordination.strip() if coordination_needed == "Yes" else "",
            "coordination_reason": (
                coordination_reason.strip() if coordination_needed == "Yes" else ""
            ),
            "coordination_supporting_combinations": (
                coordination_supporting_combinations
                if coordination_needed == "Yes" else []
            ),
            "coordination_supporting_combinations_none_of_them_above": (
                coordination_no_support if coordination_needed == "Yes" else False
            ),
            "answer_format": "user_answer_instruction_v5",
        }
        st.session_state.answers["independent_instruction"] = instruction_answer
        scene_state, scene_summary, robot_task = build_retrieval_context(
            study, scene_id
        )
        start_knowledge_review_job(
            "general",
            general_knowledge_payload(scene_id, scene_summary, robot_task, scene_state),
        )
        st.session_state.questionnaire_stage = 4
        st.session_state.sync_preview_stage = True
        st.rerun()

def initialise_person_fields(
    scene_id: str,
    person_ids: list[str],
) -> None:
    for person_id in person_ids:
        defaults = {
            "current_flagged_items": [],
            "current_contextual_role": "",
            "current_social_cues": "",
            "current_activity": "",
            "current_people_interaction": "",
            "current_object_interaction": "",
            "current_robot_interaction": "",
            "current_movement_status": "Cannot tell",
            "current_direction": "Cannot tell",
            "current_speed": "Cannot tell",
            "current_relative_position": "Cannot tell",
            "current_relative_distance": "Cannot tell",
            "current_route_relation": "Cannot tell",
            "next_flagged_items": [],
            "next_activity": "",
            "next_people_interaction": "",
            "next_object_interaction": "",
            "next_robot_interaction": "",
            "next_movement_trend": "Cannot tell",
            "next_direction": "Cannot tell",
            "next_speed": "Cannot tell",
            "next_relative_position": "Cannot tell",
            "next_relative_distance": "Cannot tell",
            "next_route_relation": "Cannot tell",
        }
        for field_name, value in defaults.items():
            st.session_state.setdefault(
                f"field_{scene_id}_{person_id}_{field_name}", value
            )


def readable_vlm_proposal_text(
    value: Any, field_name: str, when: str
) -> str:
    """Replace short VLM null values with complete, field-specific sentences."""
    raw = str(value or "").strip()
    normalised = raw.lower().strip(" .")
    short_nulls = {
        "none",
        "none visible",
        "non-visible",
        "not visible",
        "none observed",
        "not observed",
        "cannot tell",
        "cannot tell from this image",
        "not available",
        "vlm proposal not available",
    }
    prefix_null = next(
        (
            marker
            for marker in short_nulls
            if normalised.startswith(marker + ";")
        ),
        None,
    )
    if normalised not in short_nulls and prefix_null is None:
        return raw

    current_fallbacks = {
        "contextual_role": "This person's role in the scene is not clear.",
        "social_cues": (
            "No clear gaze, gesture, facial expression, or body-direction "
            "cue is visible."
        ),
        "activity": "This person's current activity is not clear.",
        "people_interaction": (
            "No clear interaction with other people is visible."
        ),
        "object_interaction": "No clear interaction with objects is visible.",
        "robot_interaction": (
            "No clear sign that this person notices or interacts with the "
            "robot is visible."
        ),
        "movement": "It is not clear whether this person is moving.",
        "spatial_relationship": (
            "This person's position relative to the robot is not clear."
        ),
    }
    next_fallbacks = {
        "activity": "It is not clear what this person may do next.",
        "people_interaction": (
            "It is not clear whether this person may interact with other "
            "people next."
        ),
        "object_interaction": (
            "It is not clear whether this person may interact with objects "
            "next."
        ),
        "robot_interaction": (
            "It is not clear whether this person may notice or interact "
            "with the robot next."
        ),
        "movement": "This person's likely next movement is not clear.",
        "spatial_relationship": (
            "This person's possible next position relative to the robot is "
            "not clear."
        ),
    }
    fallback = (
        current_fallbacks if when == "current" else next_fallbacks
    ).get(field_name, "This information is not clear from the image.")
    if prefix_null is None:
        return fallback

    detail = raw.split(";", 1)[1].strip()
    if not detail:
        return fallback
    detail = detail[0].upper() + detail[1:]
    if detail[-1] not in ".!?":
        detail += "."
    return fallback + " " + detail


def proposal_state(proposal: dict[str, Any], when: str) -> dict[str, str]:
    def proposal_text(field_name: str, source_name: str) -> str:
        return readable_vlm_proposal_text(
            proposal.get(source_name, "VLM proposal not available."),
            field_name,
            when,
        )

    if when == "current":
        return {
            "contextual_role": proposal_text(
                "contextual_role", "contextual_role"
            ),
            "social_cues": proposal_text(
                "social_cues", "current_social_cues"
            ),
            "activity": proposal_text("activity", "perception"),
            "people_interaction": proposal_text(
                "people_interaction", "current_people_interaction"
            ),
            "object_interaction": proposal_text(
                "object_interaction", "current_object_interaction"
            ),
            "robot_interaction": proposal_text(
                "robot_interaction", "current_robot_interaction"
            ),
            "movement": proposal_text("movement", "current_movement"),
            "spatial_relationship": proposal_text(
                "spatial_relationship", "current_spatial_relationship"
            ),
        }
    return {
        "activity": proposal_text("activity", "prediction"),
        "people_interaction": proposal_text(
            "people_interaction", "next_people_interaction"
        ),
        "object_interaction": proposal_text(
            "object_interaction", "next_object_interaction"
        ),
        "robot_interaction": proposal_text(
            "robot_interaction", "next_robot_interaction"
        ),
        "movement": proposal_text("movement", "next_movement"),
        "spatial_relationship": proposal_text(
            "spatial_relationship", "next_spatial_relationship"
        ),
    }


def collect_person_fields(
    scene_id: str,
    person_ids: list[str],
    proposals: dict[str, Any],
) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for person_id in person_ids:
        prefix = f"field_{scene_id}_{person_id}_"
        current = proposal_state(proposals.get(person_id, {}), "current")
        following = proposal_state(proposals.get(person_id, {}), "next")

        def reviewed_item(
            when: str,
            item_id: str,
            proposal_text: str,
            correction: Any,
        ) -> dict[str, Any]:
            flagged_items = st.session_state[f"{prefix}{when}_flagged_items"]
            if item_id in flagged_items:
                review = st.session_state.get(
                    f"{prefix}{when}_{item_id}_judgement", "Disagree"
                )
            else:
                review = "Agree"
            return {
                "proposal": proposal_text,
                "review": review,
                "correction": correction if review == "Disagree" else None,
            }

        fields[person_id] = {
            "current_state": {
                "contextual_role": reviewed_item(
                    "current",
                    "contextual_role",
                    current["contextual_role"],
                    st.session_state[f"{prefix}current_contextual_role"].strip(),
                ),
                "social_cues": reviewed_item(
                    "current",
                    "social_cues",
                    current["social_cues"],
                    st.session_state[f"{prefix}current_social_cues"].strip(),
                ),
                "activity": reviewed_item(
                    "current",
                    "activity",
                    current["activity"],
                    st.session_state[f"{prefix}current_activity"].strip(),
                ),
                "people_interaction": reviewed_item(
                    "current",
                    "people_interaction",
                    current["people_interaction"],
                    st.session_state[f"{prefix}current_people_interaction"].strip(),
                ),
                "object_interaction": reviewed_item(
                    "current",
                    "object_interaction",
                    current["object_interaction"],
                    st.session_state[f"{prefix}current_object_interaction"].strip(),
                ),
                "robot_interaction": reviewed_item(
                    "current",
                    "robot_interaction",
                    current["robot_interaction"],
                    st.session_state[f"{prefix}current_robot_interaction"].strip(),
                ),
                "movement": reviewed_item(
                    "current",
                    "movement",
                    current["movement"],
                    {
                        "movement_status": st.session_state[
                            f"{prefix}current_movement_status"
                        ],
                        "direction": st.session_state[f"{prefix}current_direction"],
                        "speed": st.session_state[f"{prefix}current_speed"],
                    },
                ),
                "spatial_relationship": reviewed_item(
                    "current",
                    "spatial_relationship",
                    current["spatial_relationship"],
                    {
                        "relative_position": st.session_state[
                            f"{prefix}current_relative_position"
                        ],
                        "relative_distance": st.session_state[
                            f"{prefix}current_relative_distance"
                        ],
                        "route_relation": st.session_state[
                            f"{prefix}current_route_relation"
                        ],
                    },
                ),
            },
            "possible_next_state": {
                "activity": reviewed_item(
                    "next",
                    "activity",
                    following["activity"],
                    st.session_state[f"{prefix}next_activity"].strip(),
                ),
                "people_interaction": reviewed_item(
                    "next",
                    "people_interaction",
                    following["people_interaction"],
                    st.session_state[f"{prefix}next_people_interaction"].strip(),
                ),
                "object_interaction": reviewed_item(
                    "next",
                    "object_interaction",
                    following["object_interaction"],
                    st.session_state[f"{prefix}next_object_interaction"].strip(),
                ),
                "robot_interaction": reviewed_item(
                    "next",
                    "robot_interaction",
                    following["robot_interaction"],
                    st.session_state[f"{prefix}next_robot_interaction"].strip(),
                ),
                "movement": reviewed_item(
                    "next",
                    "movement",
                    following["movement"],
                    {
                        "movement_trend": st.session_state[
                            f"{prefix}next_movement_trend"
                        ],
                        "direction": st.session_state[f"{prefix}next_direction"],
                        "speed": st.session_state[f"{prefix}next_speed"],
                    },
                ),
                "spatial_relationship": reviewed_item(
                    "next",
                    "spatial_relationship",
                    following["spatial_relationship"],
                    {
                        "relative_position": st.session_state[
                            f"{prefix}next_relative_position"
                        ],
                        "relative_distance": st.session_state[
                            f"{prefix}next_relative_distance"
                        ],
                        "route_relation": st.session_state[
                            f"{prefix}next_route_relation"
                        ],
                    },
                ),
            },
        }
    return fields


def format_group_members(groups: list[dict[str, Any]]) -> str:
    """Format group membership as short editable text."""
    formatted: list[str] = []
    for group in groups:
        members = [str(value) for value in group.get("member_ids", [])]
        if len(members) >= 2:
            formatted.append("(" + ", ".join(members) + ")")
    return ", ".join(formatted)


def parse_group_correction(
    text: str,
    person_ids: list[str],
    proposed_groups: list[list[str]] | None = None,
) -> list[list[str]]:
    """Parse compact group text while preserving only visible person IDs."""
    text = text.replace("，", ",").replace("、", ",")
    allowed = set(person_ids)

    def ids_in(value: str) -> list[str]:
        return [
            person_id
            for person_id in re.findall(r"P\d+", value, flags=re.IGNORECASE)
            if person_id in allowed
        ]

    excluded: set[frozenset[str]] = set()
    negative_pattern = re.compile(
        r"((?:P\d+\s*,\s*)+P\d+)\s+(?:is\s+|are\s+)?"
        r"not\s+(?:a\s+)?group",
        flags=re.IGNORECASE,
    )
    for match in negative_pattern.finditer(text):
        members = ids_in(match.group(1))
        if len(members) >= 2:
            excluded.add(frozenset(members))

    candidates: list[list[str]] = []
    parenthesised = re.findall(r"\(([^()]*)\)", text)
    if parenthesised:
        for value in parenthesised:
            if "not" in value.lower():
                continue
            members = list(dict.fromkeys(ids_in(value)))
            if len(members) >= 2:
                candidates.append(members)
    else:
        for value in re.split(r"[;\n]+", text):
            if "not" in value.lower():
                continue
            members = list(dict.fromkeys(ids_in(value)))
            if len(members) >= 2:
                candidates.append(members)
    if not candidates and excluded and proposed_groups:
        candidates = [
            list(members)
            for members in proposed_groups
            if frozenset(members) not in excluded
        ]

    groups: list[list[str]] = []
    seen: set[frozenset[str]] = set()
    for members in candidates:
        member_set = frozenset(members)
        if member_set in excluded or member_set in seen:
            continue
        seen.add(member_set)
        groups.append(members)
    return groups


def group_description_from_proposals(
    members: list[str], proposals: list[dict[str, Any]]
) -> str:
    """Reuse a proposal description only when the reviewed members match."""
    member_set = set(members)
    for proposal in proposals:
        proposal_members = {
            str(value) for value in proposal.get("member_ids", [])
        }
        if member_set == proposal_members:
            return str(
                proposal.get("shared_activity_or_relation", "")
            ).strip()
    return ""


def group_id_from_proposals(
    members: list[str], proposals: list[dict[str, Any]]
) -> str:
    """Preserve a proposal ID when the reviewed group keeps its members."""
    member_set = set(members)
    for proposal in proposals:
        if member_set == {
            str(value) for value in proposal.get("member_ids", [])
        }:
            return str(proposal.get("group_id", "")).strip()
    return ""


def render_social_group_review(
    scene_id: str,
    person_ids: list[str],
    image_path: Path,
    proposals: list[dict[str, Any]],
) -> dict[str, Any]:
    """Review each proposed group without editing unrelated groups."""
    valid_proposals: list[dict[str, Any]] = []
    for proposal_index, proposal in enumerate(proposals, 1):
        members = [
            value
            for value in map(str, proposal.get("member_ids", []))
            if value in person_ids
        ]
        if len(members) < 2:
            continue
        valid_proposals.append(
            {
                "group_id": str(
                    proposal.get("group_id", f"G{proposal_index}")
                ),
                "member_ids": members,
                "shared_activity_or_relation": str(
                    proposal.get("shared_activity_or_relation", "")
                ).strip(),
            }
        )

    st.markdown("### Review the proposed groups")
    proposal_reviews: list[dict[str, Any]] = []
    group_candidates: list[dict[str, Any]] = []
    unanswered_proposal_ids: list[str] = []
    other_group_review: dict[str, Any] = {
        "answer": None,
        "member_ids": [],
        "shared_activity_or_relation": "",
    }
    if valid_proposals:
        proposal_tabs = st.tabs(
            [
                *[str(group["group_id"]) for group in valid_proposals],
                "Others",
            ]
        )
        for proposal, proposal_tab in zip(
            valid_proposals, proposal_tabs[:-1]
        ):
            with proposal_tab:
                group_id = str(proposal["group_id"])
                members = list(proposal["member_ids"])
                # Keep every person ID visible in the original proposal image.
                st.image(str(image_path), width="stretch")
                st.write(
                    ", ".join(members)
                    + ": "
                    + proposal["shared_activity_or_relation"]
                )
                review = st.radio(
                    "Does this proposed group look correct?",
                    (*GROUP_REVIEW_OPTIONS[:2], "Not a group", "Cannot tell"),
                    index=None,
                    horizontal=True,
                    key=f"field_{scene_id}_{group_id}_group_review",
                )
                member_corrections: list[dict[str, Any]] = []
                if review == "Yes":
                    group_candidates.append(
                        {
                            **proposal,
                            "source": "vlm_proposal",
                            "review": review,
                        }
                    )
                elif review == "Needs changes":
                    changed_members = st.multiselect(
                        "Which people in this proposed group need a change?",
                        options=members,
                        key=f"field_{scene_id}_{group_id}_changed_members",
                    )
                    if not changed_members:
                        unanswered_proposal_ids.append(group_id)

                    retained_members = [
                        member
                        for member in members
                        if member not in changed_members
                    ]
                    if len(retained_members) >= 2:
                        group_candidates.append(
                            {
                                "group_id": group_id,
                                "member_ids": retained_members,
                                "shared_activity_or_relation": proposal[
                                    "shared_activity_or_relation"
                                ],
                                "source": "participant_correction",
                                "review": review,
                            }
                        )

                    for member in changed_members:
                        possible_partners = [
                            person_id
                            for person_id in person_ids
                            if person_id != member
                        ]
                        partners = st.multiselect(
                            f"Who is {member} acting together with?",
                            options=possible_partners,
                            key=(
                                f"field_{scene_id}_{group_id}_{member}_partners"
                            ),
                        )
                        relation = st.text_input(
                            f"What are {member} and these people doing together?",
                            key=(
                                f"field_{scene_id}_{group_id}_{member}_relation"
                            ),
                        ).strip()
                        corrected_members = list(
                            dict.fromkeys([member, *partners])
                        )
                        if partners:
                            st.image(
                                focused_people_image(
                                    str(image_path),
                                    tuple(corrected_members),
                                    soft_focus=False,
                                ),
                                width="stretch",
                            )
                        if not partners or not relation:
                            unanswered_proposal_ids.append(
                                f"{group_id}: {member}"
                            )
                        else:
                            group_candidates.append(
                                {
                                    "group_id": "",
                                    "member_ids": corrected_members,
                                    "shared_activity_or_relation": relation,
                                    "source": "participant_correction",
                                    "review": review,
                                }
                            )
                        member_corrections.append(
                            {
                                "person_id": member,
                                "partner_ids": partners,
                                "shared_activity_or_relation": relation,
                            }
                        )
                elif review is None:
                    unanswered_proposal_ids.append(group_id)

                proposal_reviews.append(
                    {
                        "group_id": group_id,
                        "member_ids": members,
                        "review": review,
                        "member_corrections": member_corrections,
                    }
                )

        with proposal_tabs[-1]:
            st.image(str(image_path), width="stretch")
            missed_group_answer = st.radio(
                "Did the system miss another group among the labelled people?",
                ("No", "Yes", "Cannot tell"),
                index=None,
                horizontal=True,
                key=f"field_{scene_id}_other_group_answer",
            )
            other_group_review["answer"] = missed_group_answer
            if missed_group_answer == "Yes":
                missed_group_text = st.text_input(
                    "Write the people in the missed group.",
                    placeholder="(P1, P3)",
                    key=f"field_{scene_id}_other_group_members",
                ).strip()
                missed_groups = parse_group_correction(
                    missed_group_text, person_ids
                )
                missed_members = missed_groups[0] if missed_groups else []
                missed_activity = st.text_input(
                    "What are these people doing together?",
                    key=f"field_{scene_id}_other_group_activity",
                ).strip()
                other_group_review.update(
                    {
                        "member_ids": missed_members,
                        "shared_activity_or_relation": missed_activity,
                        "raw_members": missed_group_text,
                    }
                )
                if len(missed_members) >= 2:
                    st.image(
                        focused_people_image(
                            str(image_path),
                            tuple(missed_members),
                            soft_focus=False,
                        ),
                        width="stretch",
                    )
                if len(missed_members) < 2 or not missed_activity:
                    unanswered_proposal_ids.append("Others")
                else:
                    group_candidates.append(
                        {
                            "group_id": "",
                            "member_ids": missed_members,
                            "shared_activity_or_relation": missed_activity,
                            "source": "participant_added_group",
                            "review": "Added by participant",
                        }
                    )
            elif missed_group_answer is None:
                unanswered_proposal_ids.append("Others")
    else:
        st.image(str(image_path), width="stretch")
        st.write("The system did not propose a group.")
        review = st.radio(
            "Do any reviewed people form a social group?",
            ("No", "Yes", "Cannot tell"),
            index=None,
            horizontal=True,
            key=f"field_{scene_id}_social_group_review",
        )
        correction_text = ""
        if review == "Yes":
            correction_key = f"field_{scene_id}_social_group_correction"
            correction_text = st.text_input(
                "Write the groups that you can see.",
                key=correction_key,
                placeholder="(P1, P2), (P3, P4)",
            ).strip()
            reviewed_members = parse_group_correction(
                correction_text, person_ids
            )
            for members in reviewed_members:
                group_candidates.append(
                    {
                        "group_id": "",
                        "member_ids": members,
                        "shared_activity_or_relation": "",
                        "source": "participant_correction",
                        "review": review,
                    }
                )
            if not correction_text:
                unanswered_proposal_ids.append("group review")
        elif review is None:
            unanswered_proposal_ids.append("group review")
        proposal_reviews.append(
            {
                "group_id": "",
                "member_ids": [],
                "review": review,
                "member_corrections": [],
            }
        )

    groups: list[dict[str, Any]] = []
    seen_member_sets: set[frozenset[str]] = set()
    used_group_ids: set[str] = set()
    for candidate in group_candidates:
        members = list(dict.fromkeys(candidate["member_ids"]))
        member_set = frozenset(members)
        if len(members) < 2 or member_set in seen_member_sets:
            continue
        seen_member_sets.add(member_set)
        group_id = str(candidate.get("group_id", "")).strip()
        if not group_id:
            group_id = group_id_from_proposals(members, valid_proposals)
        if not group_id or group_id in used_group_ids:
            group_number = 1
            while f"G{group_number}" in used_group_ids:
                group_number += 1
            group_id = f"G{group_number}"
        used_group_ids.add(group_id)
        groups.append(
            {
                "group_id": group_id,
                "member_ids": members,
                "shared_activity_or_relation": str(
                    candidate.get("shared_activity_or_relation", "")
                ).strip(),
                "source": candidate.get("source", "participant_correction"),
                "review": candidate.get("review"),
            }
        )

    reviews = [item.get("review") for item in proposal_reviews]
    if groups:
        answer = "Yes"
    elif reviews and all(value == "Cannot tell" for value in reviews):
        answer = "Cannot tell"
    elif any(value is None for value in reviews):
        answer = None
    else:
        answer = "No"

    return {
        "answer": answer,
        "review": "Per proposed group",
        "groups": groups,
        "proposal_groups": valid_proposals,
        "proposal_text": format_group_members(valid_proposals),
        "correction_text": "",
        "proposal_reviews": proposal_reviews,
        "other_group_review": other_group_review,
        "unanswered_proposal_ids": list(
            dict.fromkeys(unanswered_proposal_ids)
        ),
    }


def proposal_scene_state(
    study: dict[str, Any], scene_id: str
) -> dict[str, Any]:
    """Build the unedited state used when the designer opens step 3 directly."""
    scene = study["scenes"][scene_id]
    proposal_scene_id = scene.get("scene_state_id", scene_id)
    proposals = study.get("vlm_proposals", {}).get(proposal_scene_id, {})
    fields: dict[str, Any] = {}
    for person_id in reviewed_person_ids(scene):
        proposal = proposals.get(person_id, {})
        current = proposal_state(proposal, "current")
        following = proposal_state(proposal, "next")
        fields[person_id] = {
            "current_state": {
                item_id: {
                    "proposal": value,
                    "review": "Agree",
                    "correction": None,
                }
                for item_id, value in current.items()
            },
            "possible_next_state": {
                item_id: {
                    "proposal": value,
                    "review": "Agree",
                    "correction": None,
                }
                for item_id, value in following.items()
            },
        }
    return fields


def format_review_correction(value: Any) -> str:
    """Turn a structured participant correction into short readable text."""
    if isinstance(value, str):
        return value.strip() or "No replacement was provided."
    if not isinstance(value, dict):
        return str(value)

    if "movement_status" in value:
        parts = [f"This person is {str(value['movement_status']).lower()}."]
        direction = str(value.get("direction", "Cannot tell"))
        speed = str(value.get("speed", "Cannot tell"))
        if direction not in {"Cannot tell", "Not moving"}:
            parts.append(f"The person is moving {direction.lower()}.")
        if speed not in {"Cannot tell", "Not moving"}:
            parts.append(f"The person is moving at {speed.lower()} speed.")
        return " ".join(parts)
    if "movement_trend" in value:
        trend = str(value["movement_trend"])
        parts = (
            ["It is not possible to tell how this person can move next."]
            if trend == "Cannot tell"
            else [f"This person can {trend.lower()}."]
        )
        direction = str(value.get("direction", "Cannot tell"))
        speed = str(value.get("speed", "Cannot tell"))
        if direction not in {"Cannot tell", "Not moving"}:
            parts.append(f"The possible direction is {direction.lower()}.")
        if speed not in {"Cannot tell", "Not moving"}:
            parts.append(f"The possible speed is {speed.lower()}.")
        return " ".join(parts)
    if "relative_position" in value:
        details = [
            str(value[key]).lower()
            for key in ("relative_position", "relative_distance", "route_relation")
            if str(value.get(key, "Cannot tell")) != "Cannot tell"
        ]
        if not details:
            return "It is not possible to tell where this person is relative to the robot."
        return f"This person is {', '.join(details)}."
    return " ".join(str(item) for item in value.values()) + "."


def resolved_review_text(item: dict[str, Any]) -> str:
    """Use a correction when present and otherwise keep the VLM proposal."""
    proposal = str(item.get("proposal", "Not available.")).strip()
    review = item.get("review", "Agree")
    if review == "Disagree":
        return format_review_correction(item.get("correction"))
    if review == "Unsure":
        return f"Uncertain: {proposal}"
    return proposal


def person_recap_lines(person_state: dict[str, Any]) -> tuple[str, str]:
    """Join reviewed field values without exposing internal field names."""
    item_order = (
        "contextual_role",
        "social_cues",
        "activity",
        "people_interaction",
        "object_interaction",
        "robot_interaction",
        "movement",
        "spatial_relationship",
        "salient_objects",
    )

    def paragraph(state: dict[str, Any]) -> str:
        parts: list[str] = []
        for item_id in item_order:
            if item_id not in state:
                continue
            text = resolved_review_text(state[item_id])
            if item_id == "salient_objects":
                if text:
                    parts.append(
                        "Objects near this person that may matter to the "
                        f"robot: {text}."
                    )
                continue
            normalised = text.strip().lower().rstrip(".")
            if normalised in {
                "none",
                "cannot tell from this image",
                "not available",
                "vlm proposal not available",
            }:
                continue
            if text and text[0].islower():
                text = f"This person is {text}"
            parts.append(text)
        if not parts:
            return "No clear information was confirmed."
        return " ".join(parts)

    current = paragraph(person_state.get("current_state", {}))
    additional_information = str(
        person_state.get("additional_information", "")
    ).strip()
    if additional_information:
        current += " Additional information: " + additional_information
    return (
        current,
        paragraph(person_state.get("possible_next_state", {})),
    )


def build_scene_state_summary(
    scene_state: dict[str, Any], person_ids: list[str]
) -> str:
    """Create the stable text sent to the live knowledge retriever."""
    blocks: list[str] = []
    for person_id in person_ids:
        current, following = person_recap_lines(scene_state.get(person_id, {}))
        blocks.append(
            f"{person_id}\n[CURRENT]\n{current}\n[POSSIBLE NEXT]\n{following}"
        )
    return "\n\n".join(blocks)


def build_social_group_summary(review: dict[str, Any]) -> str:
    """Keep the original group proposal and the participant's final review."""
    answer = str(review.get("answer", "")).strip()
    lines: list[str] = []
    proposal_text = str(review.get("proposal_text", "")).strip()
    if proposal_text:
        lines.append("The system proposed these groups: " + proposal_text + ".")
    review_choice = str(review.get("review", "")).strip()
    proposal_reviews = review.get("proposal_reviews", [])
    if review_choice == "Per proposed group" and proposal_reviews:
        for item in proposal_reviews:
            group_id = str(item.get("group_id", "Group")).strip() or "Group"
            choice = str(item.get("review", "")).strip()
            if choice:
                lines.append(f"The participant reviewed {group_id} as {choice}.")
    elif review_choice == "Yes":
        lines.append("The participant agreed with the proposed groups.")
    elif review_choice == "Needs changes":
        correction_text = str(review.get("correction_text", "")).strip()
        if correction_text:
            lines.append("The participant wrote this correction: " + correction_text)
    elif answer == "No":
        lines.append("The participant did not confirm a social group.")
    elif answer == "Cannot tell":
        lines.append("The participant could not tell whether a social group exists.")

    for group in review.get("groups", []):
        members = [
            str(person_id).strip()
            for person_id in group.get("member_ids", [])
            if str(person_id).strip()
        ]
        if len(members) >= 2:
            description = str(
                group.get("shared_activity_or_relation", "")
            ).strip()
            statement = (
                f"{group.get('group_id', 'Group')}: "
                + ", ".join(members)
                + " appear to act together as a social group."
            )
            if description:
                statement += " " + description
            lines.append(statement)
    return "\n".join(lines)


def proposed_social_group_review(
    study: dict[str, Any], scene_id: str
) -> dict[str, Any]:
    """Use VLM groups only as an unsaved fallback in designer preview."""
    scene = study["scenes"][scene_id]
    proposal_scene_id = scene.get("scene_state_id", scene_id)
    person_ids = set(reviewed_person_ids(scene))
    raw_groups = study.get("vlm_group_proposals", {}).get(
        proposal_scene_id, []
    )
    groups: list[dict[str, Any]] = []
    for group_index, proposal in enumerate(raw_groups, 1):
        members = [
            str(value)
            for value in proposal.get("member_ids", [])
            if str(value) in person_ids
        ]
        if len(members) < 2:
            continue
        groups.append(
            {
                "group_id": str(proposal.get("group_id", f"G{group_index}")),
                "member_ids": members,
                "shared_activity_or_relation": str(
                    proposal.get("shared_activity_or_relation", "")
                ).strip(),
                "source": "vlm_proposal_designer_preview",
                "review": "Designer preview",
            }
        )
    return {
        "answer": "Yes" if groups else "Cannot tell",
        "review": "Designer preview",
        "groups": groups,
        "proposal_groups": groups,
        "proposal_text": format_group_members(groups),
        "correction_text": "",
        "proposal_reviews": [],
        "unanswered_proposal_ids": [],
    }


def build_retrieval_context(
    study: dict[str, Any], scene_id: str
) -> tuple[dict[str, Any], str, str]:
    """Use reviewed answers when available and VLM proposals otherwise."""
    scene = study["scenes"][scene_id]
    person_ids = reviewed_person_ids(scene)
    scene_state = st.session_state.answers.get("scene_state")
    if not scene_state:
        scene_state = proposal_scene_state(study, scene_id)

    summary_parts: list[str] = []
    whole_scene_check = st.session_state.answers.get("whole_scene_check", {})
    if whole_scene_check:
        agreement = whole_scene_check.get("agreement")
        if agreement is not None and int(agreement) >= 4:
            summary_parts.append(
                "Confirmed broad setting:\n"
                + str(whole_scene_check.get("spatial_setting", "")).strip()
            )
        elif whole_scene_check.get("check_type") == "counterfactual_change":
            summary_parts.append(
                "Stimulus broad setting:\n"
                + str(whole_scene_check.get("spatial_setting", "")).strip()
            )
    elif DESIGNER_MODE:
        summary_parts.append(
            "Stimulus broad setting:\n" + str(scene["spatial_setting"]).strip()
        )

    important_objects = str(
        whole_scene_check.get("important_objects", "")
        or st.session_state.get(f"field_{scene_id}_important_objects", "")
    ).strip()
    if important_objects:
        summary_parts.append(
            "Important objects identified in the scene:\n" + important_objects
        )

    summary_parts.append(build_scene_state_summary(scene_state, person_ids))
    social_group_review = st.session_state.answers.get("social_group_review", {})
    if not social_group_review and DESIGNER_MODE:
        social_group_review = proposed_social_group_review(study, scene_id)
        st.session_state.answers["social_group_review"] = social_group_review
    social_group_summary = build_social_group_summary(social_group_review)
    if social_group_summary:
        summary_parts.append("Reviewed social groups:\n" + social_group_summary)
    scene_notes = str(st.session_state.answers.get("scene_notes", "")).strip()
    if scene_notes:
        summary_parts.append("Other reviewed scene information:\n" + scene_notes)

    scene_summary = "\n\n".join(
        part for part in summary_parts if part.strip()
    )
    robot_task = scene.get("robot_task", study["robot_task"])
    st.session_state.answers["scene_state"] = scene_state
    st.session_state.answers["scene_state_summary"] = scene_summary
    return scene_state, scene_summary, robot_task


def build_reasoning_scopes(
    scene_state: dict[str, Any],
    scene_summary: str,
    group_review: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Keep scene, person, and reviewed-group knowledge searches separate."""
    def compact_text(value: str, limit: int = 80) -> str:
        """Keep the part of one reviewed field that helps semantic retrieval."""
        text = " ".join(str(value).split()).strip()
        if len(text) <= limit:
            return text
        shortened = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:")
        return shortened + "."

    def reviewed_field(
        person_state: dict[str, Any], section: str, field_id: str
    ) -> str:
        item = person_state.get(section, {}).get(field_id)
        if not isinstance(item, dict):
            return ""
        return compact_text(resolved_review_text(item))

    def person_retrieval_facts(
        person_id: str, person_state: dict[str, Any]
    ) -> str:
        """Build a compact query that retains human and social information."""
        current_fields = (
            "contextual_role",
            "social_cues",
            "activity",
            "people_interaction",
            "movement",
        )
        current = [
            reviewed_field(person_state, "current_state", field_id)
            for field_id in current_fields
        ]
        facts = compact_text(
            " ".join(value for value in current if value),
            limit=360,
        )
        return f"Reviewed facts about {person_id}: {facts}"

    person_facts = {
        str(person_id): person_retrieval_facts(
            str(person_id), person_state
        )
        for person_id, person_state in scene_state.items()
    }
    person_queries = {
        person_id: (
            facts
            + " Find semantically related knowledge in the combined graph."
        )
        for person_id, facts in person_facts.items()
    }
    scopes: list[dict[str, Any]] = [
        {
            "scope_id": "scene",
            "scope_type": "scene",
            "member_ids": [],
            "text": scene_summary,
            "retrieval_query": (
                "Reviewed whole-scene facts: "
                + " ".join(
                    compact_text(facts, limit=220)
                    for facts in person_facts.values()
                )
                + " Find semantically related knowledge in the combined graph."
            ),
        }
    ]
    for person_id, person_state in scene_state.items():
        current, following = person_recap_lines(person_state)
        scopes.append(
            {
                "scope_id": str(person_id),
                "scope_type": "person",
                "member_ids": [str(person_id)],
                "text": (
                    f"{person_id}\n[CURRENT]\n{current}\n"
                    f"[POSSIBLE NEXT]\n{following}"
                ),
                "retrieval_query": person_queries[str(person_id)],
            }
        )

    if group_review is None:
        group_review = st.session_state.answers.get(
            "social_group_review", {}
        )
    if group_review.get("answer") == "Yes":
        for group in group_review.get("groups", []):
            members = [
                str(person_id)
                for person_id in group.get("member_ids", [])
                if str(person_id) in scene_state
            ]
            if len(members) < 2:
                continue
            group_id = str(group.get("group_id", "Group"))
            description = str(
                group.get("shared_activity_or_relation", "")
            ).strip()
            member_facts = " ".join(
                compact_text(person_facts[member], limit=180)
                for member in members
                if member in person_facts
            )
            scopes.append(
                {
                    "scope_id": group_id,
                    "scope_type": "group",
                    "member_ids": members,
                    "text": (
                        f"{group_id}: {', '.join(members)} were reviewed as "
                        "people acting together as a social group. "
                        f"{description} {member_facts}"
                    ),
                    "retrieval_query": (
                        f"Reviewed group {group_id} includes "
                        f"{', '.join(members)}. Their shared activity or "
                        f"relationship is: {description}. {member_facts} "
                        "Find semantically related knowledge in the combined graph."
                    ),
                }
            )
    return scopes


def build_knowledge_retrieval_queries(
    scene_state: dict[str, Any],
    scene_summary: str,
    robot_task: str,
    group_review: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build retrieval queries only from reviewed page 1 and page 2 text."""
    queries: list[dict[str, Any]] = []

    def add_query(
        query_id: str,
        category: str,
        scope_id: str,
        field_ids: list[str],
        values: list[Any],
    ) -> None:
        text = " ".join(
            " ".join(str(value).split()).strip()
            for value in values
            if str(value or "").strip()
        ).strip()
        if not text:
            return
        queries.append(
            {
                "query_id": query_id,
                "category": category,
                "scope_id": scope_id,
                "field_ids": field_ids,
                "text": text,
            }
        )

    add_query(
        "scene-reviewed-summary",
        "reviewed_scene",
        "scene",
        ["whole_scene_check", "important_objects", "scene_notes"],
        [scene_summary],
    )
    add_query(
        "robot-task",
        "robot_task",
        "scene",
        ["robot_task"],
        [robot_task],
    )

    category_values: dict[str, list[str]] = {
        "contextual_role": [],
        "activity_and_interaction": [],
        "social_cues": [],
        "movement_and_spatial_relation": [],
        "possible_next": [],
    }
    for person_id, person_state in scene_state.items():
        person_id = str(person_id)

        def field(section: str, field_id: str) -> str:
            item = person_state.get(section, {}).get(field_id)
            if not isinstance(item, dict):
                return ""
            return resolved_review_text(item).strip()

        role = field("current_state", "contextual_role")
        activity = field("current_state", "activity")
        movement = field("current_state", "movement")
        current_interactions = [
            field("current_state", "people_interaction"),
            field("current_state", "object_interaction"),
            field("current_state", "robot_interaction"),
        ]
        social_cues = field("current_state", "social_cues")
        spatial = field("current_state", "spatial_relationship")
        possible_next = [
            field("possible_next_state", field_id)
            for field_id in (
                "activity",
                "people_interaction",
                "object_interaction",
                "robot_interaction",
                "movement",
                "spatial_relationship",
            )
        ]
        if role:
            category_values["contextual_role"].append(f"{person_id}: {role}")
        interaction_text = " ".join(
            value for value in [activity, *current_interactions] if value
        )
        if interaction_text:
            category_values["activity_and_interaction"].append(
                f"{person_id}: {interaction_text}"
            )
        if social_cues:
            category_values["social_cues"].append(
                f"{person_id}: {social_cues}"
            )
        movement_text = " ".join(value for value in [movement, spatial] if value)
        if movement_text:
            category_values["movement_and_spatial_relation"].append(
                f"{person_id}: {movement_text}"
            )
        next_text = " ".join(value for value in possible_next if value)
        if next_text:
            category_values["possible_next"].append(
                f"{person_id}: {next_text}"
            )

        # This is the small person-level combination requested for 4.1.
        # It contains only reviewed fields and does not expand or infer them.
        add_query(
            f"{person_id}-role-activity-movement",
            "person_composite",
            person_id,
            ["contextual_role", "activity", "movement"],
            [f"{person_id}: {value}" for value in (role, activity, movement) if value],
        )

    for category, values in category_values.items():
        add_query(
            f"all-{category}",
            category,
            "scene",
            [category],
            values,
        )

    if group_review is None:
        group_review = st.session_state.answers.get("social_group_review", {})
    if group_review.get("answer") == "Yes":
        group_values = []
        for group in group_review.get("groups", []):
            members = ", ".join(map(str, group.get("member_ids", [])))
            description = str(group.get("shared_activity_or_relation", "")).strip()
            if members:
                group_values.append(f"{members}: {description}".strip())
        add_query(
            "reviewed-groups",
            "social_groups",
            "scene",
            ["social_group_review"],
            group_values,
        )
    return queries


def run_knowledge_retrieval(
    *,
    image_id: str,
    scene_state: dict[str, Any],
    scene_summary: str,
    robot_task: str,
    top_k: int,
) -> None:
    """Run retrieval and store the candidates and retrieval evidence."""
    st.session_state.answers["retrieval_input"] = {
        "image_id": image_id,
        "scene_state": scene_state,
        "scene_summary": scene_summary,
        "social_group_review": st.session_state.answers.get(
            "social_group_review", {}
        ),
        "robot_task": robot_task,
        "top_k": top_k,
    }
    retriever = build_retriever(SAMPLE_DATA)
    candidates = retriever.retrieve(
        image_id=image_id,
        scene_state=scene_state,
        robot_task=robot_task,
        top_k=top_k,
        scene_summary=scene_summary,
    )
    st.session_state.answers["retrieved_candidates"] = [
        candidate.to_dict() for candidate in candidates
    ]
    st.session_state.answers["retrieval_metadata"] = getattr(
        retriever, "last_metadata", {}
    )
    st.session_state.answers.pop("preview_retrieval_error", None)


def run_reasoning_chain_generation(
    *,
    image_id: str,
    scene_state: dict[str, Any],
    scene_summary: str,
    robot_task: str,
    generation_knowledge: list[dict[str, Any]] | None,
    evidence_count: int,
) -> None:
    """Retrieve graph evidence and generate one complete reasoning chain."""
    request_payload = {
        "image_id": image_id,
        "scene_state": scene_state,
        "scene_summary": scene_summary,
        "robot_task": robot_task,
        "scopes": build_reasoning_scopes(scene_state, scene_summary),
        "generation_knowledge": generation_knowledge or [],
        "evidence_count": evidence_count,
    }
    result = build_reasoning_chain_generator().generate(**request_payload)
    st.session_state.answers["reasoning_generation_input"] = request_payload
    st.session_state.answers["reasoning_chain"] = result["reasoning_chain"]
    st.session_state.answers["reasoning_evidence"] = result["evidence"]
    st.session_state.answers["reasoning_retrieval_metadata"] = result[
        "retrieval"
    ]
    st.session_state.answers["reasoning_generation_metadata"] = result[
        "generation"
    ]
    st.session_state.answers.pop("reasoning_generation_error", None)


@st.cache_resource
def reasoning_background_executor() -> ThreadPoolExecutor:
    """Keep one small worker pool across Streamlit reruns."""
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="reasoning")


def _generate_reasoning_chain_in_background(
    request_payload: dict[str, Any],
) -> dict[str, Any]:
    """Call the retrieval service without touching Streamlit session state."""
    return build_reasoning_chain_generator().generate(**request_payload)


def _stream_reasoning_scopes_in_background(
    request_payload: dict[str, Any], event_queue: Queue,
) -> None:
    """Forward remote scope events without touching Streamlit state."""
    try:
        for event in build_reasoning_chain_generator().generate_scopes(
            **request_payload
        ):
            event_queue.put(event)
    except (RuntimeError, ValueError, OSError) as error:
        event_queue.put({"event": "error", "message": str(error)})


def reasoning_request_payload(
    *,
    image_id: str,
    scene_state: dict[str, Any],
    scene_summary: str,
    robot_task: str,
    generation_knowledge: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    retrieval_queries = build_knowledge_retrieval_queries(
        scene_state,
        scene_summary,
        robot_task,
    )
    return {
        "image_id": image_id,
        "scene_state": scene_state,
        "scene_summary": scene_summary,
        "robot_task": robot_task,
        "scopes": [
            {
                "scope_id": "scene",
                "scope_type": "scene",
                "member_ids": [],
                "text": scene_summary,
                "retrieval_queries": retrieval_queries,
            }
        ],
        "generation_knowledge": generation_knowledge or [],
        "evidence_count": int(
            st.session_state.get("reasoning_evidence_count", 10)
        ),
        "supplied_knowledge_only": False,
    }


def reviewed_knowledge_for_situated_reasoning() -> list[dict[str, Any]]:
    """Reuse page 4.1 output and ratings without running retrieval again."""
    review = st.session_state.answers.get("reasoning_knowledge_review", {})
    items = review.get("knowledge_items", []) if isinstance(review, dict) else []
    if not items:
        scene_step = reasoning_steps_from_state().get("scene", {})
        evidence_by_text = {
            str(item.get("text", "")).strip(): list(
                map(str, item.get("evidence_ids", []))
            )
            for item in scene_step.get("knowledge_evidence", [])
            if isinstance(item, dict)
        }
        items = [
            {
                "text": text,
                "reasonableness": None,
                "relevance": None,
                "evidence_ids": evidence_by_text.get(text, []),
            }
            for text in reasoning_text_items(scene_step.get("knowledge_items"))
        ]
    return [
        {
            "knowledge_id": f"REVIEWED-K{item_index}",
            "text": str(item.get("text", "")).strip(),
            "source_evidence_ids": list(map(str, item.get("evidence_ids", []))),
            "reasonableness": item.get("reasonableness"),
            "relevance": item.get("relevance"),
        }
        for item_index, item in enumerate(items, 1)
        if str(item.get("text", "")).strip()
    ]


def situated_reasoning_request_payload(
    *,
    image_id: str,
    scene_state: dict[str, Any],
    scene_summary: str,
    robot_task: str,
) -> dict[str, Any]:
    scopes = [
        scope
        for scope in build_reasoning_scopes(scene_state, scene_summary)
        if scope.get("scope_type") != "scene"
    ]
    return {
        "image_id": image_id,
        "scene_state": scene_state,
        "scene_summary": scene_summary,
        "robot_task": robot_task,
        "scopes": scopes,
        "generation_knowledge": reviewed_knowledge_for_situated_reasoning(),
        "evidence_count": int(
            st.session_state.get("reasoning_evidence_count", 10)
        ),
        "supplied_knowledge_only": True,
    }


def generation_materials_for_scene(
    study: dict[str, Any], scene_id: str
) -> dict[str, Any]:
    materials = study.get("generation_materials", {})
    if not isinstance(materials, dict):
        return {"knowledge": [], "instructions": []}
    scene_materials = materials.get(scene_id, {})
    if not isinstance(scene_materials, dict):
        return {"knowledge": [], "instructions": []}
    return scene_materials


def reasoning_request_fingerprint(request_payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        {
            "generation_version": REASONING_GENERATION_VERSION,
            "request": request_payload,
        },
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def start_reasoning_generation(
    request_payload: dict[str, Any],
) -> str:
    """Start one claim-generation job and reuse it across page reruns."""
    fingerprint = reasoning_request_fingerprint(request_payload)
    if (
        st.session_state.answers.get("reasoning_generation_fingerprint")
        == fingerprint
        and st.session_state.answers.get("reasoning_chain")
    ):
        return fingerprint

    if st.session_state.get("reasoning_future_fingerprint") != fingerprint:
        if (
            st.session_state.answers.get("reasoning_generation_fingerprint")
            != fingerprint
        ):
            st.session_state.answers.pop("reasoning_chain", None)
            st.session_state.answers.pop("reasoning_evidence", None)
            st.session_state.answers.pop("reasoning_retrieval_metadata", None)
            st.session_state.answers.pop("reasoning_generation_metadata", None)
            st.session_state.answers.pop("reasoning_partial_steps", None)
            st.session_state.answers.pop("reasoning_partial_evidence", None)
        event_queue: Queue = Queue()
        future = reasoning_background_executor().submit(
            _stream_reasoning_scopes_in_background,
            request_payload,
            event_queue,
        )
        st.session_state.reasoning_future = future
        st.session_state.reasoning_event_queue = event_queue
        st.session_state.reasoning_future_fingerprint = fingerprint
        st.session_state.answers.pop("reasoning_generation_error", None)
    return fingerprint


def collect_reasoning_generation(
    request_payload: dict[str, Any], *, wait: bool
) -> bool:
    """Store a completed background result. Wait only after the human submits."""
    fingerprint = start_reasoning_generation(request_payload)
    if (
        st.session_state.answers.get("reasoning_generation_fingerprint")
        == fingerprint
        and st.session_state.answers.get("reasoning_chain")
    ):
        return True

    event_queue = st.session_state.get("reasoning_event_queue")
    future = st.session_state.get("reasoning_future")
    if not isinstance(event_queue, Queue) or not isinstance(future, Future):
        return False

    deadline = time.monotonic() + 180 if wait else time.monotonic()
    while True:
        try:
            event = event_queue.get(
                timeout=max(0.0, deadline - time.monotonic()) if wait else 0
            )
        except Empty:
            break

        event_type = str(event.get("event", ""))
        if event_type == "scope":
            scope_id = str(event.get("scope_id", ""))
            if scope_id:
                partial_steps = st.session_state.answers.setdefault(
                    "reasoning_partial_steps", {}
                )
                partial_steps[scope_id] = event.get("reasoning_step", {})
                partial_evidence = st.session_state.answers.setdefault(
                    "reasoning_partial_evidence", {}
                )
                for item in event.get("evidence", []):
                    knowledge_id = str(item.get("knowledge_id", ""))
                    if knowledge_id:
                        partial_evidence[knowledge_id] = item
        elif event_type == "complete":
            result = event.get("result", {})
            if not isinstance(result, dict):
                st.session_state.answers["reasoning_generation_error"] = (
                    "The remote reasoning service returned an invalid result."
                )
                return False
            st.session_state.answers["reasoning_generation_input"] = request_payload
            st.session_state.answers["reasoning_chain"] = result["reasoning_chain"]
            st.session_state.answers["reasoning_evidence"] = result["evidence"]
            st.session_state.answers["reasoning_retrieval_metadata"] = result[
                "retrieval"
            ]
            st.session_state.answers["reasoning_generation_metadata"] = result[
                "generation"
            ]
            st.session_state.answers[
                "reasoning_generation_fingerprint"
            ] = fingerprint
            st.session_state.answers.pop("reasoning_generation_error", None)
            return True
        elif event_type == "error":
            st.session_state.answers["reasoning_generation_error"] = str(
                event.get("message", "The remote reasoning service failed.")
            )
            return False

        if not wait and event_queue.empty():
            break
        if wait and time.monotonic() >= deadline:
            break

    if future.done() and not st.session_state.answers.get(
        "reasoning_generation_error"
    ):
        try:
            future.result()
        except (RuntimeError, ValueError, OSError) as error:
            st.session_state.answers["reasoning_generation_error"] = str(error)
    return False


def start_situated_reasoning_generation(
    request_payload: dict[str, Any],
) -> str:
    """Start one 4.2 request that returns all person and group scopes."""
    fingerprint = reasoning_request_fingerprint(
        {**request_payload, "request_stage": "4.2"}
    )
    if (
        st.session_state.answers.get("situated_generation_fingerprint")
        == fingerprint
        and st.session_state.answers.get("situated_reasoning_chain")
    ):
        return fingerprint
    if st.session_state.get("situated_future_fingerprint") != fingerprint:
        future = reasoning_background_executor().submit(
            _generate_reasoning_chain_in_background,
            request_payload,
        )
        st.session_state.situated_future = future
        st.session_state.situated_future_fingerprint = fingerprint
        st.session_state.answers.pop("situated_generation_error", None)
        st.session_state.answers.pop("situated_reasoning_chain", None)
    return fingerprint


def collect_situated_reasoning_generation(
    request_payload: dict[str, Any], *, wait: bool = False,
) -> bool:
    fingerprint = start_situated_reasoning_generation(request_payload)
    if (
        st.session_state.answers.get("situated_generation_fingerprint")
        == fingerprint
        and st.session_state.answers.get("situated_reasoning_chain")
    ):
        return True
    future = st.session_state.get("situated_future")
    if not isinstance(future, Future):
        return False
    if not future.done() and not wait:
        return False
    try:
        result = future.result(timeout=180 if wait else 0)
    except (RuntimeError, ValueError, OSError, TimeoutError) as error:
        st.session_state.answers["situated_generation_error"] = str(error)
        return False
    st.session_state.answers["situated_reasoning_chain"] = result["reasoning_chain"]
    st.session_state.answers["situated_reasoning_evidence"] = result["evidence"]
    st.session_state.answers["situated_retrieval_metadata"] = result["retrieval"]
    st.session_state.answers["situated_generation_metadata"] = result["generation"]
    st.session_state.answers["situated_generation_input"] = request_payload
    st.session_state.answers["situated_generation_fingerprint"] = fingerprint
    st.session_state.answers.pop("situated_generation_error", None)
    return True


def instruction_request_payload(
    *,
    image_id: str,
    scene_state: dict[str, Any],
    scene_summary: str,
    robot_task: str,
) -> dict[str, Any]:
    """Use reviewed scene facts and the raw sources selected on page three."""
    return {
        "image_id": image_id,
        "scene_state": {
            person_id: {
                section: {
                    field_name: resolved_review_text(field)
                    for field_name, field in person.get(section, {}).items()
                    if isinstance(field, dict)
                }
                for section in ("current_state", "possible_next_state")
            }
            for person_id, person in scene_state.items()
            if isinstance(person, dict)
        },
        "scene_summary": scene_summary,
        "robot_task": robot_task,
        "knowledge": page_three_instruction_knowledge(),
        "instruction_count": 6,
    }


def page_three_knowledge_sections() -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Get generated knowledge without waiting for participant ratings."""
    sections = []
    for kind, answer_key in (
        ("general", "general_knowledge_review"),
        ("detail", "detail_knowledge_review"),
    ):
        result = knowledge_review_result(kind)
        section = result or st.session_state.answers.get(answer_key)
        if not section:
            return None
        sections.append(section)
    return sections[0], sections[1]


def page_three_instruction_knowledge() -> list[dict[str, str]]:
    """Resolve every displayed page-three item to its unmodified graph text."""
    sections = page_three_knowledge_sections()
    if sections is None:
        return []
    knowledge: list[dict[str, str]] = []
    seen: set[str] = set()
    for review in sections:
        raw_by_id = {
            str(record.get("source_id", "")): str(record.get("text", "")).strip()
            for group in review.get(
                "retrieved_records", review.get("retrieval", []),
            )
            for record in group.get("records", [])
        }
        items = review.get("knowledge_items")
        if items is None:
            items = [
                item
                for idea in review.get("ideas", [])
                for item in idea.get("knowledge", [])
            ]
        for item in items:
            source_id = str(item.get("source_id", "")).strip()
            if not source_id or source_id in seen:
                continue
            raw_text = raw_by_id.get(source_id, "")
            if not raw_text:
                raise ValueError(f"Raw graph knowledge is missing for {source_id}")
            knowledge.append({"knowledge_id": source_id, "text": raw_text})
            seen.add(source_id)
    return knowledge


def instruction_request_fingerprint(request_payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        {
            "generation_version": INSTRUCTION_GENERATION_VERSION,
            "request": request_payload,
        },
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _generate_instructions_in_background(
    request_payload: dict[str, Any],
) -> dict[str, Any]:
    return build_instruction_generator().generate(**request_payload)


@st.cache_resource
def instruction_background_executor() -> ThreadPoolExecutor:
    """Run instruction generation without waiting for reasoning jobs."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="instruction")


def start_instruction_generation(request_payload: dict[str, Any]) -> str:
    """Start instruction generation while the participant answers page 5."""
    fingerprint = instruction_request_fingerprint(request_payload)
    if (
        st.session_state.answers.get("instruction_generation_fingerprint")
        == fingerprint
        and st.session_state.answers.get("instruction_candidates")
    ):
        return fingerprint

    if st.session_state.get("instruction_future_fingerprint") != fingerprint:
        if (
            st.session_state.answers.get("instruction_generation_fingerprint")
            != fingerprint
        ):
            st.session_state.answers.pop("instruction_candidates", None)
            st.session_state.answers.pop("instruction_evidence", None)
            st.session_state.answers.pop("instruction_retrieval_metadata", None)
            st.session_state.answers.pop("instruction_generation_metadata", None)
        future = instruction_background_executor().submit(
            _generate_instructions_in_background, request_payload
        )
        st.session_state.instruction_future = future
        st.session_state.instruction_future_fingerprint = fingerprint
        st.session_state.answers.pop("instruction_generation_error", None)
    return fingerprint


def collect_instruction_generation(
    request_payload: dict[str, Any], *, wait: bool
) -> bool:
    """Store the generated instructions when the background job finishes."""
    fingerprint = start_instruction_generation(request_payload)
    if (
        st.session_state.answers.get("instruction_generation_fingerprint")
        == fingerprint
        and st.session_state.answers.get("instruction_candidates")
    ):
        return True

    future = st.session_state.get("instruction_future")
    if not isinstance(future, Future):
        return False
    if not wait and not future.done():
        return False
    try:
        result = future.result()
    except (RuntimeError, ValueError, OSError) as error:
        st.session_state.answers["instruction_generation_error"] = str(error)
        return False

    st.session_state.answers["instruction_generation_input"] = request_payload
    st.session_state.answers["instruction_candidates"] = result["instructions"]
    st.session_state.answers["instruction_evidence"] = result["evidence"]
    st.session_state.answers["instruction_retrieval_metadata"] = result[
        "retrieval"
    ]
    st.session_state.answers["instruction_generation_metadata"] = result[
        "generation"
    ]
    st.session_state.answers["instruction_generation_fingerprint"] = fingerprint
    st.session_state.answers.pop("instruction_generation_error", None)
    return True


def render_scene_state_recap(
    scene_state: dict[str, Any], person_ids: list[str]
) -> None:
    """Show the participant exactly what will be used for the next step."""
    st.markdown("#### Your reviewed answers")
    st.write("These notes include the suggestions you accepted and the changes you made.")
    for row_start in range(0, len(person_ids), 2):
        columns = st.columns(2, gap="medium")
        for column_index, person_id in enumerate(
            person_ids[row_start : row_start + 2]
        ):
            current, following = person_recap_lines(
                scene_state.get(person_id, {})
            )
            with columns[column_index]:
                with st.container(border=True):
                    st.markdown(
                        f"**{person_id}**\n\n"
                        f"- **Now:** {current}\n"
                        f"- **Possible next:** {following}"
                    )


REASONING_DETAIL_FIELDS = (
    "contextual_role",
    "social_cues",
    "activity",
    "people_interaction",
    "object_interaction",
    "robot_interaction",
    "movement",
    "spatial_relationship",
)


def reasoning_detail_options(
    scene_state: dict[str, Any], person_id: str, state_name: str
) -> dict[str, str]:
    """Return stable field IDs and the reviewed text shown to participants."""
    state = scene_state.get(person_id, {}).get(state_name, {})
    scope = "now" if state_name == "current_state" else "next"
    options: dict[str, str] = {}
    for field_name in REASONING_DETAIL_FIELDS:
        item = state.get(field_name)
        if not isinstance(item, dict):
            continue
        text = resolved_review_text(item).strip()
        if not text:
            continue
        option_id = f"{person_id}.{scope}.{field_name}"
        options[option_id] = text
    return options


def reasoning_detail_display_text(option_id: str, text: str) -> str:
    """Keep the field and time horizon visible beside every statement."""
    field_name = option_id.rsplit(".", 1)[-1]
    if ".now." in option_id:
        labels = {
            "contextual_role": "Role in this scene",
            "social_cues": "Visible social cues",
            "activity": "Doing now",
            "people_interaction": "Interacting with people now",
            "object_interaction": "Interacting with objects now",
            "robot_interaction": (
                "Noticing or interacting with the robot now"
            ),
            "movement": "Movement now",
            "spatial_relationship": "Position relative to the robot now",
        }
    elif ".next." in option_id:
        labels = {
            "activity": "May do next",
            "people_interaction": "May interact with other people next",
            "object_interaction": "May interact with objects next",
            "robot_interaction": (
                "May notice or interact with the robot next"
            ),
            "movement": "Likely movement next",
            "spatial_relationship": (
                "Possible position relative to the robot next"
            ),
        }
    else:
        labels = {
            "contextual_role": "Role in this scene",
            "social_cues": "Visible social cues",
        }
    label = labels.get(field_name)
    return f"{label}: {text}" if label else text


def render_reasoning_detail_selector(
    scene_id: str,
    scene_state: dict[str, Any],
    person_ids: list[str],
    social_group_review: dict[str, Any],
    image_path: Path,
    raw_image_path: Path,
    robot_task: str,
    *,
    disabled: bool = False,
) -> tuple[
    list[str],
    dict[str, str],
    dict[str, str],
    dict[str, str],
    dict[str, str],
]:
    """Review each person or confirmed group in matching tab panels."""
    selected_ids: list[str] = []
    option_text: dict[str, str] = {}
    selection_reasons: dict[str, str] = {}
    scope_reasons: dict[str, str] = {}
    scope_social_expectations: dict[str, str] = {}

    def render_scope_card(
        options: dict[str, str],
        scope_id: str,
        scope_label: str,
        *,
        is_group: bool = False,
    ) -> None:
        with st.container(border=True):
            st.markdown(f"**Current robot task:** {robot_task}")
            with st.container(height=300):
                sections = (
                    ("What can you see now?", ".now."),
                    ("What may happen next?", ".next."),
                    ("Social group", ".group."),
                )
                for section_title, marker in sections:
                    section_options = [
                        (option_id, text)
                        for option_id, text in options.items()
                        if marker in option_id
                    ]
                    if not section_options:
                        continue
                    st.markdown(f"**{section_title}**")
                    for option_id, text in section_options:
                        selected = st.checkbox(
                            reasoning_detail_display_text(option_id, text),
                            key=f"reasoning_choice_{scene_id}_{option_id}",
                            disabled=disabled,
                        )
                        if selected:
                            selected_ids.append(option_id)
            reason = st.text_area(
                (
                    f"Why do the selected details about {scope_label} matter "
                    "for the robot's next decision?"
                ),
                height=100,
                key=f"reasoning_scope_why_{scene_id}_{scope_id}",
                placeholder="Briefly explain why these details matter.",
                disabled=disabled,
            ).strip()
            expectation_subject = (
                "the people in this group" if is_group else scope_label
            )
            social_expectation = st.text_area(
                (
                    f"What might {expectation_subject} expect the robot to do "
                    "or avoid doing?"
                ),
                height=100,
                key=f"reasoning_scope_social_{scene_id}_{scope_id}",
                placeholder="Describe what the robot would be expected to do or avoid.",
                disabled=disabled,
            ).strip()
        scope_reasons[scope_id] = reason
        scope_social_expectations[scope_id] = social_expectation
        for option_id in options:
            if option_id in selected_ids:
                selection_reasons[option_id] = reason

    person_options_by_id: dict[str, dict[str, str]] = {}
    for person_id in person_ids:
        person_options: dict[str, str] = {}
        for state_name in ("current_state", "possible_next_state"):
            options = reasoning_detail_options(
                scene_state, person_id, state_name
            )
            person_options.update(options)
        person_options_by_id[person_id] = person_options
        option_text.update(person_options)

    group_options_by_person: dict[str, dict[str, str]] = {
        person_id: {} for person_id in person_ids
    }
    if social_group_review.get("answer") == "Yes":
        for group in social_group_review.get("groups", []):
            members = [
                str(value)
                for value in group.get("member_ids", [])
                if str(value).strip()
            ]
            if len(members) < 2:
                continue
            group_id = str(group.get("group_id", "Group"))
            description = str(
                group.get("shared_activity_or_relation", "")
            ).strip()
            for person_id in members:
                if person_id not in group_options_by_person:
                    continue
                other_members = [
                    value for value in members if value != person_id
                ]
                option_id = f"{person_id}.group.{group_id}"
                text = (
                    f"{person_id} is in {group_id} with "
                    + ", ".join(other_members)
                    + "."
                )
                if description:
                    text += f" They are {description}."
                group_options_by_person[person_id][option_id] = text
                option_text[option_id] = text

    for person_id, group_options in group_options_by_person.items():
        person_options_by_id[person_id].update(group_options)

    st.markdown(
        """
        <style>
        div[data-testid="stCheckbox"] {
            margin-bottom: -0.35rem;
        }
        div[data-testid="stCheckbox"] label {
            padding-top: 0.15rem;
            padding-bottom: 0.15rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    person_tabs = st.tabs(["Whole scene", *person_ids])
    with person_tabs[0]:
        st.image(str(raw_image_path), width="stretch")
        with st.container(border=True):
            st.markdown(f"**Current robot task:** {robot_task}")
            scene_social_norms = st.text_area(
                (
                    "Considering the whole scene and the current robot task, "
                    "what social rules should the robot follow?"
                ),
                height=120,
                key=f"reasoning_scope_social_{scene_id}_scene",
                placeholder=(
                    "Describe the social rules that should guide the robot in "
                    "this shared space."
                ),
                disabled=disabled,
            ).strip()
            scope_social_expectations["scene"] = scene_social_norms

    for person_id, person_tab in zip(person_ids, person_tabs[1:]):
        with person_tab:
            st.image(str(image_path), width="stretch")
            render_scope_card(
                person_options_by_id[person_id],
                person_id,
                person_id,
            )
    return (
        selected_ids,
        option_text,
        selection_reasons,
        scope_reasons,
        scope_social_expectations,
    )


def render_proposal(
    scene_id: str,
    person_id: str,
    when: str,
    proposal: dict[str, str],
) -> None:
    prefix = f"field_{scene_id}_{person_id}_"
    if when == "current":
        st.markdown("#### What can you see now?")
        items = (
            (
                "contextual_role",
                "Role in this scene",
                proposal["contextual_role"],
            ),
            (
                "social_cues",
                "Visible social cues",
                proposal["social_cues"],
            ),
            ("activity", "Doing now", proposal["activity"]),
            (
                "people_interaction",
                "Interacting with people",
                proposal["people_interaction"],
            ),
            (
                "object_interaction",
                "Interacting with objects",
                proposal["object_interaction"],
            ),
            (
                "robot_interaction",
                "Noticing or interacting with the robot",
                proposal["robot_interaction"],
            ),
            ("movement", "Movement", proposal["movement"]),
            (
                "spatial_relationship",
                "Position relative to the robot",
                proposal["spatial_relationship"],
            ),
        )
    else:
        st.markdown("#### What may happen next?")
        items = (
            ("activity", "May do next", proposal["activity"]),
            (
                "people_interaction",
                "May interact with other people",
                proposal["people_interaction"],
            ),
            (
                "object_interaction",
                "May interact with objects",
                proposal["object_interaction"],
            ),
            (
                "robot_interaction",
                "May notice or interact with the robot",
                proposal["robot_interaction"],
            ),
            ("movement", "Likely movement", proposal["movement"]),
            (
                "spatial_relationship",
                "Possible position relative to the robot",
                proposal["spatial_relationship"],
            ),
        )

    labels = {item_id: label for item_id, label, _ in items}
    for _, label, value in items:
        st.markdown(f"**{label}:** {value}")

    flagged_items = st.multiselect(
        "Which suggestions are not fully correct?",
        options=list(labels),
        format_func=labels.get,
        key=f"{prefix}{when}_flagged_items",
        help="Leave this empty if all suggestions are correct.",
        placeholder="Select only the suggestions that need review",
    )

    for item_id in flagged_items:
        with st.container(border=True):
            st.markdown(f"**Review: {labels[item_id]}**")
            review = st.radio(
                "What do you think about this suggestion?",
                FLAGGED_REVIEW_OPTIONS,
                horizontal=True,
                key=f"{prefix}{when}_{item_id}_judgement",
            )
            if review != "Disagree":
                continue

            if when == "current" and item_id == "contextual_role":
                st.text_input(
                    f"What role does {person_id} appear to have in this scene?",
                    key=f"{prefix}current_contextual_role",
                    placeholder="Write Cannot tell if the image is unclear.",
                )
            elif when == "current" and item_id == "social_cues":
                st.text_input(
                    f"What visible social cues does {person_id} show?",
                    key=f"{prefix}current_social_cues",
                    placeholder="Consider gaze, gestures, and body direction.",
                )
            elif when == "current" and item_id == "activity":
                st.text_area(
                    f"What is {person_id} doing now?",
                    key=f"{prefix}current_activity",
                )
            elif when == "current" and item_id == "people_interaction":
                st.text_input(
                    f"Who is {person_id} interacting with now, and how?",
                    key=f"{prefix}current_people_interaction",
                )
            elif when == "current" and item_id == "object_interaction":
                st.text_input(
                    f"Which objects is {person_id} interacting with now, and how?",
                    key=f"{prefix}current_object_interaction",
                )
            elif when == "current" and item_id == "robot_interaction":
                st.text_input(
                    f"How is {person_id} noticing, responding to, or interacting with the robot now?",
                    key=f"{prefix}current_robot_interaction",
                )
            elif when == "current" and item_id == "movement":
                movement, direction, speed = st.columns(3)
                with movement:
                    st.selectbox(
                        "Does this person seem to be moving?",
                        MOVEMENT_STATUS_OPTIONS,
                        key=f"{prefix}current_movement_status",
                    )
                with direction:
                    st.selectbox(
                        "Which direction?",
                        CURRENT_DIRECTION_OPTIONS,
                        key=f"{prefix}current_direction",
                    )
                with speed:
                    st.selectbox(
                        "How fast?", SPEED_OPTIONS, key=f"{prefix}current_speed"
                    )
            elif when == "current" and item_id == "spatial_relationship":
                position, distance, route = st.columns(3)
                with position:
                    st.selectbox(
                        f"Where is {person_id} relative to the robot?",
                        RELATIVE_POSITION_OPTIONS,
                        key=f"{prefix}current_relative_position",
                    )
                with distance:
                    st.selectbox(
                        f"How far is {person_id} from the robot?",
                        RELATIVE_DISTANCE_OPTIONS,
                        key=f"{prefix}current_relative_distance",
                    )
                with route:
                    st.selectbox(
                        "Where is this person relative to the area directly ahead?",
                        CURRENT_ROUTE_RELATION_OPTIONS,
                        key=f"{prefix}current_route_relation",
                    )
            elif when == "next" and item_id == "activity":
                st.text_area(
                    f"What may {person_id} do next?",
                    key=f"{prefix}next_activity",
                )
            elif when == "next" and item_id == "people_interaction":
                st.text_input(
                    f"Who may {person_id} interact with next, and how?",
                    key=f"{prefix}next_people_interaction",
                )
            elif when == "next" and item_id == "object_interaction":
                st.text_input(
                    f"Which objects may {person_id} interact with next, and how?",
                    key=f"{prefix}next_object_interaction",
                )
            elif when == "next" and item_id == "robot_interaction":
                st.text_input(
                    f"How may {person_id} notice, respond to, or interact with the robot next?",
                    key=f"{prefix}next_robot_interaction",
                )
            elif item_id == "movement":
                movement, direction, speed = st.columns(3)
                with movement:
                    st.selectbox(
                        "How may the movement change?",
                        MOVEMENT_TREND_OPTIONS,
                        key=f"{prefix}next_movement_trend",
                    )
                with direction:
                    st.selectbox(
                        "Likely direction",
                        CURRENT_DIRECTION_OPTIONS,
                        key=f"{prefix}next_direction",
                    )
                with speed:
                    st.selectbox(
                        "Likely speed", SPEED_OPTIONS, key=f"{prefix}next_speed"
                    )
            else:
                position, distance, route = st.columns(3)
                with position:
                    st.selectbox(
                        f"Where may {person_id} be relative to the robot?",
                        RELATIVE_POSITION_OPTIONS,
                        key=f"{prefix}next_relative_position",
                    )
                with distance:
                    st.selectbox(
                        f"How far may {person_id} be from the robot?",
                        RELATIVE_DISTANCE_OPTIONS,
                        key=f"{prefix}next_relative_distance",
                    )
                with route:
                    st.selectbox(
                        "How may this person relate to the area directly ahead?",
                        NEXT_ROUTE_RELATION_OPTIONS,
                        key=f"{prefix}next_route_relation",
                    )


def render_person_card(
    scene_id: str,
    person_id: str,
    image_path: Path,
    proposal: dict[str, Any],
) -> None:
    st.image(
        focused_person_image(str(image_path), person_id),
        caption=f"The highlighted person is {person_id}.",
        width="stretch",
    )
    st.markdown(f"### Person {person_id}")
    current_column, next_column = st.columns(2, gap="large")
    with current_column:
        render_proposal(
            scene_id, person_id, "current", proposal_state(proposal, "current")
        )

    with next_column:
        render_proposal(scene_id, person_id, "next", proposal_state(proposal, "next"))


def render_scene_state(study: dict[str, Any], scene_id: str) -> None:
    scene = study["scenes"][scene_id]
    condition_kind = scene_condition_kind(scene)
    proposal_scene_id = scene.get("scene_state_id", scene_id)
    proposals = study.get("vlm_proposals", {}).get(proposal_scene_id, {})
    group_proposals = study.get("vlm_group_proposals", {}).get(
        proposal_scene_id, []
    )
    person_ids = reviewed_person_ids(scene)
    initialise_person_fields(scene_id, person_ids)

    st.subheader("2. Review each person")
    social_counterfactual_score: int | None = None
    if condition_kind == "social":
        social_counterfactual_score = render_counterfactual_comparison(
            study, scene_id, "person_review"
        )
    st.markdown(
        f"**Review all {len(person_ids)} people, then open the Group tab.** "
        "A selected person will be highlighted only in that person's tab."
    )
    st.markdown(
        """
        <style>
        div[data-baseweb="tab-list"] {
            gap: 0.6rem;
            padding: 0.55rem;
            margin-bottom: 0.7rem;
            border: 1px solid rgba(128, 128, 128, 0.45);
            border-radius: 0.65rem;
            background: rgba(128, 128, 128, 0.08);
        }
        button[role="tab"] {
            min-width: 5rem;
            min-height: 2.8rem;
            padding: 0.6rem 1rem;
            border: 1px solid rgba(128, 128, 128, 0.45);
            border-radius: 0.45rem;
            font-weight: 700;
        }
        button[role="tab"][aria-selected="true"] {
            border-color: #ff4b4b;
            background: rgba(255, 75, 75, 0.14);
            color: #ff6b6b;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    image_path = SAMPLE_DATA / scene["image"]
    review_tabs = st.tabs([*person_ids, "Group"])
    person_tabs = review_tabs[:-1]
    group_tab = review_tabs[-1]
    for person_id, person_tab in zip(person_ids, person_tabs):
        with person_tab:
            render_person_card(
                scene_id,
                person_id,
                image_path,
                proposals.get(person_id, {}),
            )
            st.text_area(
                f"Is there any important information about {person_id} "
                "that the suggestions above did not cover?",
                key=f"field_{scene_id}_{person_id}_additional_information",
                height=90,
            )

    with group_tab:
        social_group_review = render_social_group_review(
            scene_id,
            person_ids,
            image_path,
            group_proposals,
        )
    if st.button("Save these answers and continue", type="primary"):
        if condition_kind == "social" and social_counterfactual_score is None:
            st.warning("Rate how clearly the social change is visible.")
            return
        if social_group_review["answer"] is None:
            st.warning("Answer the question about people acting together.")
            return
        if social_group_review["unanswered_proposal_ids"]:
            st.warning(
                "Review each proposed group: "
                + ", ".join(
                    social_group_review["unanswered_proposal_ids"]
                )
            )
            return
        incomplete_groups = [
            group["group_id"]
            for group in social_group_review["groups"]
            if len(group["member_ids"]) < 2
        ]
        if incomplete_groups:
            st.warning(
                "Select at least two people for: " + ", ".join(incomplete_groups)
            )
            return
        scene_state = collect_person_fields(
            scene_id, person_ids, proposals
        )
        for person_id in person_ids:
            scene_state[person_id]["additional_information"] = str(
                st.session_state.get(
                    f"field_{scene_id}_{person_id}_additional_information",
                    "",
                )
            ).strip()
        st.session_state.answers["scene_state"] = scene_state
        st.session_state.answers["person_review_selection"] = {
            "reviewed_person_ids": person_ids,
            "omitted_person_ids": [
                person_id
                for person_id in scene.get("person_ids", [])
                if person_id not in person_ids
            ],
            "maximum_reviewed_people": MAX_REVIEWED_PEOPLE,
        }
        st.session_state.answers["social_group_review"] = social_group_review
        st.session_state.answers.pop("scene_notes", None)
        if social_counterfactual_score is not None:
            save_counterfactual_check(
                study,
                scene_id,
                "person_review",
                social_counterfactual_score,
            )
        scene_state, scene_summary, robot_task = build_retrieval_context(
            study, scene_id
        )
        start_reasoning_generation(
            reasoning_request_payload(
                image_id=scene_id,
                scene_state=scene_state,
                scene_summary=scene_summary,
                robot_task=robot_task,
                generation_knowledge=generation_materials_for_scene(
                    study, scene_id
                ).get("knowledge", []),
            )
        )
        st.session_state.questionnaire_stage = 3
        st.rerun()


def render_independent_knowledge(study: dict[str, Any], scene_id: str) -> None:
    scene = study["scenes"][scene_id]
    person_ids = reviewed_person_ids(scene)
    scene_state, scene_summary, robot_task = build_retrieval_context(
        study, scene_id
    )
    request_payload = reasoning_request_payload(
        image_id=scene_id,
        scene_state=scene_state,
        scene_summary=scene_summary,
        robot_task=robot_task,
        generation_knowledge=generation_materials_for_scene(
            study, scene_id
        ).get("knowledge", []),
    )
    start_reasoning_generation(request_payload)

    st.subheader(
        "3. Imagine that you are controlling the robot from this camera view. "
        "Think through the robot's next decision."
    )

    saved_reasoning = st.session_state.answers.get("independent_reasoning", {})
    independent_saved = bool(saved_reasoning)
    locked = independent_saved and not DESIGNER_MODE

    (
        selected_detail_ids,
        detail_text,
        selection_reasons,
        scope_reasons,
        scope_social_expectations,
    ) = render_reasoning_detail_selector(
        scene_id,
        scene_state,
        person_ids,
        st.session_state.answers.get("social_group_review", {}),
        SAMPLE_DATA / scene["image"],
        SAMPLE_DATA / scene["raw_image"],
        robot_task,
        disabled=locked,
    )

    group_review = st.session_state.answers.get("social_group_review", {})
    group_members = {
        str(group.get("group_id", "Group")): [
            str(value) for value in group.get("member_ids", [])
        ]
        for group in group_review.get("groups", [])
    }

    selected_scope_ids: list[str] = []
    if scope_social_expectations.get("scene", "").strip():
        selected_scope_ids.append("scene")
    for option_id in selected_detail_ids:
        scope_id = option_id.split(".", 1)[0]
        if scope_id in person_ids and scope_id not in selected_scope_ids:
            selected_scope_ids.append(scope_id)
        elif option_id.startswith("group."):
            group_id = option_id.removeprefix("group.")
            if group_id not in selected_scope_ids:
                selected_scope_ids.append(group_id)
    for person_id in person_ids:
        if (
            scope_reasons.get(person_id, "").strip()
            or scope_social_expectations.get(person_id, "").strip()
        ) and person_id not in selected_scope_ids:
            selected_scope_ids.append(person_id)
    for group_id in group_members:
        if (
            scope_reasons.get(group_id, "").strip()
            or scope_social_expectations.get(group_id, "").strip()
        ) and group_id not in selected_scope_ids:
            selected_scope_ids.append(group_id)

    scope_selections: dict[str, dict[str, Any]] = {}
    for scope_id in selected_scope_ids:
        if scope_id == "scene":
            scope_type = "scene"
            members = []
        elif scope_id in group_members:
            scope_type = "group"
            members = group_members[scope_id]
        else:
            scope_type = "person"
            members = [scope_id]
        scope_selections[scope_id] = {
            "scope_id": scope_id,
            "scope_type": scope_type,
            "member_ids": members,
            "selected_detail_ids": [
                value
                for value in selected_detail_ids
                if (
                    value.startswith(f"{scope_id}.")
                    or value == f"group.{scope_id}"
                )
            ],
            "reasons_by_detail_id": {
                value: selection_reasons.get(value, "")
                for value in selected_detail_ids
                if (
                    value.startswith(f"{scope_id}.")
                    or value == f"group.{scope_id}"
                )
            },
            "overall_reason": (
                scope_reasons.get(scope_id, "")
                or (
                    scope_reasons.get("groups", "")
                    if scope_type == "group"
                    else ""
                )
            ),
            "social_expectation": (
                scope_social_expectations.get(scope_id, "")
                or (
                    scope_social_expectations.get("groups", "")
                    if scope_type == "group"
                    else ""
                )
            ),
        }

    task_difference = ""
    if scene.get("condition_type") == "robot_task":
        st.markdown("##### The image is unchanged, but the robot task is different")
        st.write(f"Earlier task: {study['robot_task']}")
        st.write(f"Current task: {robot_task}")
        task_difference = st.text_area(
            "Does the new task change how you understand the situation or what you would consider? If yes, briefly explain what changes.",
            height=100,
            key=f"reasoning_{scene_id}_task_difference",
            disabled=locked,
        )

    submitted = False
    if not locked:
        submitted = st.button(
            "Save my reasoning and continue",
            type="primary",
        )
    else:
        st.success("Your independent reasoning is saved.")
    if submitted:
        if not scope_social_expectations.get("scene", "").strip():
            st.warning(
                "Describe the social rules for the whole scene before "
                "continuing."
            )
            return
        if not selected_detail_ids:
            st.warning("Select at least one statement before continuing.")
            return
        selected_details = [
            {
                "field_id": option_id,
                "text": detail_text[option_id],
                "reason": selection_reasons.get(option_id, ""),
            }
            for option_id in selected_detail_ids
        ]
        decision_factors = "\n".join(
            item["text"] for item in selected_details
        )
        decision_evidence_parts: list[str] = []
        for scope in scope_selections.values():
            reason = str(scope.get("overall_reason", "")).strip()
            if reason and reason not in decision_evidence_parts:
                decision_evidence_parts.append(reason)
        decision_evidence = "\n".join(decision_evidence_parts)
        st.session_state.answers["independent_reasoning"] = {
            "decision_factors": decision_factors.strip(),
            "decision_evidence": decision_evidence,
            "selected_detail_ids": selected_detail_ids,
            "selected_details": selected_details,
            "selection_reasons": selection_reasons,
            "scope_selections": list(scope_selections.values()),
            "scope_reasoning": [
                {
                    "scope_id": scope["scope_id"],
                    "scope_type": scope["scope_type"],
                    "member_ids": scope["member_ids"],
                    "overall_reason": scope["overall_reason"],
                    "social_expectation": scope["social_expectation"],
                }
                for scope in scope_selections.values()
            ],
            "social_expectations": [
                {
                    "scope_id": scope["scope_id"],
                    "scope_type": scope["scope_type"],
                    "member_ids": scope["member_ids"],
                    "social_expectation": scope["social_expectation"],
                }
                for scope in scope_selections.values()
            ],
            "person_reasoning": {},
            "short_reason": decision_evidence,
            "task_difference": task_difference.strip(),
            "scene_social_norms": scope_social_expectations.get(
                "scene", ""
            ).strip(),
        }
        st.session_state.answers["independent_knowledge"] = decision_factors.strip()
        st.session_state.answers["reported_no_independent_knowledge"] = False
        collect_reasoning_generation(request_payload, wait=False)
        st.session_state.questionnaire_stage = 4
        st.rerun()


def reasoning_text_items(value: Any) -> list[str]:
    """Return complete participant-facing statements from one model field."""
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value or "").strip()
    return [text] if text else []


def render_reasoning_step_text(
    step: dict[str, Any], scope_type: str,
) -> None:
    """Render one scope while its ratings are not available yet."""
    if scope_type == "scene":
        st.markdown("**Relevant guidance**")
        for item in reasoning_text_items(step.get("knowledge_items")):
            st.markdown(f"- {item}")
        return
    st.markdown("**Key details in this situation**")
    st.write(str(step.get("condition", "")).strip())
    st.markdown("**What people may expect**")
    st.write(str(step.get("social_expectation", "")).strip())
    st.markdown("**What the robot should do**")
    st.write(str(step.get("navigation_principle", "")).strip())


@st.fragment(run_every=1.0)
def render_reasoning_stream_status(
    study: dict[str, Any], request_payload: dict[str, Any], scene_id: str,
) -> None:
    """Refresh the page as each remote scope becomes available."""
    if collect_reasoning_generation(request_payload, wait=False):
        st.rerun()
    generation_error = st.session_state.answers.get(
        "reasoning_generation_error"
    )
    if generation_error:
        st.error(generation_error)
        return

    partial_steps = st.session_state.answers.get(
        "reasoning_partial_steps", {}
    )
    scopes = request_payload.get("scopes", [])
    total = max(1, len(scopes))
    st.progress(len(partial_steps) / total)
    scene = study["scenes"][scene_id]
    image_path = SAMPLE_DATA / scene["image"]
    labels = [
        "Whole scene"
        if str(scope.get("scope_id", "scene")) == "scene"
        else str(scope.get("scope_id", "scene"))
        for scope in scopes
    ]
    tabs = st.tabs(labels)
    for scope, tab in zip(scopes, tabs):
        scope_id = str(scope.get("scope_id", "scene"))
        scope_type = str(scope.get("scope_type", "scene"))
        member_ids = tuple(str(value) for value in scope.get("member_ids", []))
        with tab:
            if scope_type == "scene":
                st.image(
                    str(SAMPLE_DATA / scene["raw_image"]), width="stretch"
                )
            elif scope_type == "group":
                st.image(
                    focused_people_image(
                        str(image_path), member_ids, soft_focus=True
                    ),
                    width="stretch",
                )
            else:
                st.image(
                    focused_person_image(
                        str(image_path), scope_id, soft_focus=True
                    ),
                    width="stretch",
                )
            step = partial_steps.get(scope_id)
            if not isinstance(step, dict):
                st.info("Preparing this card.")
                continue
            render_reasoning_step_text(step, scope_type)


def reasoning_steps_from_state() -> dict[str, dict[str, Any]]:
    """Return every complete scope that is available now."""
    steps: dict[str, dict[str, Any]] = {}
    partial = st.session_state.answers.get("reasoning_partial_steps", {})
    if isinstance(partial, dict):
        steps.update(
            {
                str(scope_id): step
                for scope_id, step in partial.items()
                if isinstance(step, dict)
            }
        )
    chain = st.session_state.answers.get("reasoning_chain", {})
    if isinstance(chain, dict):
        for step in chain.get("reasoning_steps", []):
            scope_ids = [str(value) for value in step.get("scope_ids", [])]
            if scope_ids:
                steps[scope_ids[0]] = step
    return steps


@st.fragment(run_every=1.0)
def render_knowledge_review_live(
    request_payload: dict[str, Any], scene_id: str,
) -> None:
    """Show ratings as soon as the whole-scene knowledge is ready."""
    collect_reasoning_generation(request_payload, wait=False)
    generation_error = st.session_state.answers.get("reasoning_generation_error")
    if generation_error:
        st.error(generation_error)
        return

    step = reasoning_steps_from_state().get("scene")
    if not isinstance(step, dict):
        st.info("Preparing the relevant guidance.")
        return

    items = reasoning_text_items(step.get("knowledge_items"))
    if not items:
        st.error("No relevant guidance was returned.")
        return

    evidence_for_text = {
        str(item.get("text", "")).strip(): [
            str(value) for value in item.get("evidence_ids", [])
        ]
        for item in step.get("knowledge_evidence", [])
        if isinstance(item, dict) and str(item.get("text", "")).strip()
    }
    review_options = (1, 2, 3, 4, 5)
    with st.form(f"knowledge_review_form_{scene_id}"):
        reviews: list[dict[str, Any]] = []
        for item_index, item in enumerate(items, 1):
            with st.container(border=True):
                st.write(item)
                columns = st.columns(2, gap="large")
                with columns[0]:
                    reasonable = st.segmented_control(
                        "Reasonable",
                        options=review_options,
                        default=None,
                        key=f"knowledge_{scene_id}_{item_index}_reasonable",
                        width="stretch",
                    )
                with columns[1]:
                    relevant = st.segmented_control(
                        "Relevant here",
                        options=review_options,
                        default=None,
                        key=f"knowledge_{scene_id}_{item_index}_relevant",
                        width="stretch",
                    )
            reviews.append(
                {
                    "text": item,
                    "reasonableness": reasonable,
                    "relevance": relevant,
                    "evidence_ids": evidence_for_text.get(item, []),
                }
            )
        submitted = st.form_submit_button(
            "Save these ratings and continue", width="stretch"
        )
    if submitted:
        if not DESIGNER_MODE and any(
            item["reasonableness"] is None or item["relevance"] is None
            for item in reviews
        ):
            st.warning("Give both ratings for every item before continuing.")
            return
        st.session_state.answers["reasoning_knowledge_review"] = {
            "scope_id": "scene",
            "knowledge_items": reviews,
            "step_evidence_ids": [
                str(value) for value in step.get("evidence_ids", [])
            ],
        }
        st.session_state.questionnaire_stage = 5
        st.rerun()


def render_knowledge_review(study: dict[str, Any], scene_id: str) -> None:
    scene = study["scenes"][scene_id]
    scene_state, scene_summary, robot_task = build_retrieval_context(
        study, scene_id
    )
    request_payload = reasoning_request_payload(
        image_id=scene_id,
        scene_state=scene_state,
        scene_summary=scene_summary,
        robot_task=robot_task,
        generation_knowledge=generation_materials_for_scene(
            study, scene_id
        ).get("knowledge", []),
    )
    start_reasoning_generation(request_payload)
    st.subheader("4.1 Review social norms and relevant guidance")
    st.image(str(SAMPLE_DATA / scene["raw_image"]), width="stretch")
    st.markdown(f"**Current robot task:** {robot_task}")
    render_knowledge_review_live(request_payload, scene_id)


@st.cache_data
def idea_knowledge_image(
    marked_image_path: str,
    raw_image_path: str,
    all_people: tuple[str, ...],
    selected_people: tuple[str, ...],
    scene_selected: bool,
) -> bytes:
    """Emphasize selected people; keep the whole background when scene is selected."""
    if not selected_people:
        return Path(raw_image_path).read_bytes()
    if not scene_selected:
        return focused_people_image(marked_image_path, selected_people)
    image = Image.open(raw_image_path).convert("RGB")
    marked = Image.open(marked_image_path).convert("RGB")
    boxes = reasoning_person_boxes(marked_image_path, all_people)
    draw = ImageDraw.Draw(image)
    for box in boxes:
        left = round(box["left"] * image.width / 100)
        top = round(box["top"] * image.height / 100)
        right = round((box["left"] + box["width"]) * image.width / 100)
        bottom = round((box["top"] + box["height"]) * image.height / 100)
        bounds = (left, top, right, bottom)
        if box["id"] in selected_people:
            draw.rectangle(bounds, outline=person_color(box["id"]), width=10)
        else:
            crop = image.crop(bounds)
            crop = ImageEnhance.Color(crop).enhance(0.12)
            crop = ImageEnhance.Brightness(crop).enhance(0.72)
            image.paste(crop, bounds)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def continue_after_knowledge_review(
    study: dict[str, Any], scene_id: str,
) -> None:
    """Move on when both knowledge sets exist, even without ratings."""
    if page_three_knowledge_sections() is None:
        st.rerun()
        return
    scene_state, scene_summary, robot_task = build_retrieval_context(
        study, scene_id
    )
    start_instruction_generation(instruction_request_payload(
        image_id=scene_id,
        scene_state=scene_state,
        scene_summary=scene_summary,
        robot_task=robot_task,
    ))
    st.session_state.questionnaire_stage = 7
    st.session_state.sync_preview_stage = True
    st.rerun()


def render_general_knowledge_section(
    study: dict[str, Any], scene_id: str, scene: dict[str, Any],
    options: tuple[int, ...],
) -> None:
    """Keep the scene and the reviewed general knowledge visible."""
    general_review = st.session_state.answers.get("general_knowledge_review")
    st.markdown("### 3.1 General knowledge")
    st.image(str(SAMPLE_DATA / scene["raw_image"]), width="stretch")
    if general_review:
        for item in general_review.get("knowledge_items", []):
            with st.container(border=True):
                st.write(item["text"])
                left, right = st.columns(2)
                with left:
                    st.write(f"Reasonable: {item.get('reasonableness') or '—'}")
                with right:
                    st.write(f"Relevant here: {item.get('relevance') or '—'}")
        return
    try:
        result = knowledge_review_result("general")
    except (RuntimeError, ValueError) as exc:
        st.error(str(exc))
        return
    if result is None:
        st.info("Preparing knowledge from the reviewed scene.")
        return
    knowledge = next((
        idea.get("knowledge", []) for idea in result.get("ideas", [])
        if idea.get("idea_id") == "scene"
    ), [])
    if len(knowledge) != 6:
        st.error("The knowledge service did not return six source-linked items.")
        return
    with st.form(f"general_knowledge_form_{scene_id}"):
        reviews = []
        for index, item in enumerate(knowledge, 1):
            with st.container(border=True):
                st.write(item["text"])
                left, right = st.columns(2)
                with left:
                    reasonable = st.segmented_control(
                        "Reasonable", options=options, default=None,
                        key=f"general_knowledge_{scene_id}_{index}_reasonable",
                        width="stretch",
                    )
                with right:
                    relevant = st.segmented_control(
                        "Relevant here", options=options, default=None,
                        key=f"general_knowledge_{scene_id}_{index}_relevant",
                        width="stretch",
                    )
            reviews.append({
                **item, "reasonableness": reasonable, "relevance": relevant,
            })
        submitted = st.form_submit_button("Save general knowledge ratings")
    if submitted:
        if not DESIGNER_MODE and any(
            row["reasonableness"] is None or row["relevance"] is None
            for row in reviews
        ):
            st.warning("Rate all six items before saving.")
            return
        st.session_state.answers["general_knowledge_review"] = {
            "knowledge_items": reviews,
            "retrieval": result.get("retrieved_records", []),
            "generation": {
                "model_profile": result.get("model_profile"),
                "retrieval_elapsed_ms": result.get("retrieval_elapsed_ms"),
                "generation_elapsed_ms": result.get("generation_elapsed_ms"),
            },
        }
        st.session_state.answers["reasoning_knowledge_review"] = {
            "scope_id": "scene", "knowledge_items": [
                {
                    "text": row["text"],
                    "evidence_ids": [row["source_id"]],
                    "reasonableness": row["reasonableness"],
                    "relevance": row["relevance"],
                }
                for row in reviews
            ],
        }
        st.rerun()


@st.fragment(run_every=1.0)
def render_new_knowledge_live(
    study: dict[str, Any], scene_id: str,
) -> None:
    scene = study["scenes"][scene_id]
    options = (1, 2, 3, 4, 5)
    render_general_knowledge_section(study, scene_id, scene, options)
    if not st.session_state.answers.get("general_knowledge_review"):
        return
    st.markdown("### 3.2 Detail knowledge")
    reasoning = st.session_state.answers.get("independent_reasoning", {})
    links = [
        link for link in reasoning.get("linked_reasoning", [])
        if link.get("selected_details") and link.get("social_norm")
    ]
    if not links:
        st.info("No complete ideas were saved on the previous page.")
        return
    try:
        result = knowledge_review_result("detail")
    except (RuntimeError, ValueError) as exc:
        st.error(str(exc))
        return
    if result is None:
        st.info("Preparing knowledge for each idea.")
        return
    knowledge_by_idea = {
        str(item.get("idea_id", "")): item.get("knowledge", [])
        for item in result.get("ideas", [])
    }
    all_people = tuple(reviewed_person_ids(scene))
    with st.form(f"detail_knowledge_form_{scene_id}"):
        reviews = []
        columns = st.columns(2, gap="medium")
        for index, link in enumerate(links):
            idea_id = str(link.get("idea_id", f"R{index + 1}"))
            knowledge = knowledge_by_idea.get(idea_id, [])
            selected_ids = [str(value) for value in link.get("selected_detail_ids", [])]
            selected_people = tuple(person_id for person_id in all_people if any(
                field_id.startswith(person_id + ".") for field_id in selected_ids
            ))
            scene_selected = any(field_id.startswith("scene.") for field_id in selected_ids)
            with columns[index % 2]:
                with st.container(border=True):
                    st.markdown(f"#### Idea {index + 1}")
                    st.image(idea_knowledge_image(
                        str(SAMPLE_DATA / scene["image"]),
                        str(SAMPLE_DATA / scene["raw_image"]),
                        all_people, selected_people, scene_selected,
                    ), width="stretch")
                    st.markdown("**Details you selected**")
                    for detail in link.get("selected_details", []):
                        st.write(f"• {detail['text']}")
                    st.markdown("**Social norm you proposed**")
                    st.write(link["social_norm"])
                    st.markdown("**Knowledge from the graph**")
                    if len(knowledge) != 2:
                        st.warning("Two source-linked items were not returned for this idea.")
                    for item_index, item in enumerate(knowledge, 1):
                        st.write(item["text"])
                        left, right = st.columns(2)
                        with left:
                            reasonable = st.segmented_control(
                                f"Reasonable · {item_index}", options=options,
                                default=None,
                                key=f"detail_knowledge_{scene_id}_{idea_id}_{item_index}_reasonable",
                                width="stretch",
                            )
                        with right:
                            relevant = st.segmented_control(
                                f"Relevant here · {item_index}", options=options,
                                default=None,
                                key=f"detail_knowledge_{scene_id}_{idea_id}_{item_index}_relevant",
                                width="stretch",
                            )
                        reviews.append({
                            "idea_id": idea_id, **item,
                            "reasonableness": reasonable, "relevance": relevant,
                            "selected_detail_ids": selected_ids,
                        })
        submitted = st.form_submit_button("Save these ratings")
    if submitted:
        if any(len(knowledge_by_idea.get(str(link.get("idea_id", "")), [])) != 2 for link in links):
            st.warning("Wait for two knowledge items for each idea.")
            return
        if not DESIGNER_MODE and any(
            row["reasonableness"] is None or row["relevance"] is None
            for row in reviews
        ):
            st.warning("Rate both knowledge items for each idea.")
            return
        st.session_state.answers["detail_knowledge_review"] = {
            "knowledge_items": reviews,
            "retrieval": result.get("retrieved_records", []),
            "generation": {
                "model_profile": result.get("model_profile"),
                "retrieval_elapsed_ms": result.get("retrieval_elapsed_ms"),
                "generation_elapsed_ms": result.get("generation_elapsed_ms"),
            },
        }
        continue_after_knowledge_review(study, scene_id)


def ensure_page_three_knowledge_jobs(
    study: dict[str, Any], scene_id: str,
) -> None:
    scene_state, scene_summary, robot_task = build_retrieval_context(study, scene_id)
    if not st.session_state.answers.get("general_knowledge_review"):
        start_knowledge_review_job(
            "general", general_knowledge_payload(scene_id, scene_summary, robot_task, scene_state),
        )
    if not st.session_state.answers.get("detail_knowledge_review"):
        detail_payload = detail_knowledge_payload(scene_id, robot_task)
        if detail_payload["ideas"]:
            start_knowledge_review_job("detail", detail_payload)


def render_b0_direct_knowledge_review(
    study: dict[str, Any], scene_id: str,
) -> None:
    try:
        knowledge, _, source = load_offline_reviews(
            st.session_state.get("active_group", "sample"),
            scene_id,
            str(study["scenes"][scene_id].get("image_sha256", "")),
            str(study["scenes"][scene_id].get("offline_review_path", "")),
        )
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Offline claims are unavailable: {exc}")
        return
    scene = study["scenes"][scene_id]
    cards = knowledge["answer"]["knowledge_items"]
    st.subheader("4. Review the following claims")
    st.image(numbered_people_image(str(SAMPLE_DATA / scene["image"]),
                                   tuple(reviewed_person_ids(scene))), width="stretch")
    reviews: list[dict[str, Any]] = []
    with st.container():
        for index, card in enumerate(cards, 1):
            with st.container(border=True):
                st.write(card["text"])
                left, right = st.columns(2)
                with left:
                    reasonable = st.segmented_control(
                        "How reasonable is this claim?",
                        options=[1, 2, 3, 4, 5], default=None,
                        key=f"b0_pilot_knowledge_{index}_reasonable",
                        width="stretch",
                    )
                with right:
                    relevant = st.segmented_control(
                        "How relevant is it to this image?",
                        options=[1, 2, 3, 4, 5], default=None,
                        key=f"b0_pilot_knowledge_{index}_relevant",
                        width="stretch",
                    )
                reviews.append({
                    "card_id": f"K{index}", "text": card["text"],
                    "knowledge_ids": card["knowledge_ids"],
                    "field_ids": card["field_ids"],
                    "scope_ids": card["scope_ids"],
                    "reasonableness": reasonable, "relevance": relevant,
                })
        coverage = st.slider(
            "About what percentage of the important social norms and social information in this scene do these claims cover?",
            min_value=0, max_value=100, value=50, step=1,
        )
        missing_text = ""
        if coverage is not None and coverage < 100:
            earlier_norms = list(dict.fromkeys(
                str(group.get("social_information", "")).strip()
                for group in st.session_state.answers.get(
                    "retrieval_plan_review", {}
                ).get("groups", [])
                if group.get("decision") in ("Yes", "Partly", "Added")
                and str(group.get("social_information", "")).strip()
            ))
            missing_key = f"b0_pilot_missing_knowledge_{scene_id}"
            st.session_state.setdefault(
                missing_key,
                str(st.session_state.answers.get(
                    "b0_direct_knowledge_review", {}
                ).get("missing_knowledge_text", "")),
            )
            if earlier_norms:
                selected_norm = st.selectbox(
                    "Use a social norm you wrote earlier (optional)",
                    options=["", *earlier_norms],
                    format_func=lambda value: (
                        "Select an earlier idea" if not value else value
                    ),
                    key=f"b0_pilot_earlier_norm_{scene_id}",
                )
                if st.button(
                    "Add to answer",
                    disabled=not selected_norm,
                    key=f"b0_pilot_add_earlier_norm_{scene_id}",
                ):
                    current = st.session_state[missing_key].strip()
                    if selected_norm not in current:
                        st.session_state[missing_key] = "\n".join(
                            part for part in (current, selected_norm) if part
                        )
                    st.rerun()
            missing_text = st.text_area(
                "What important social norm or social information is missing? (optional)",
                key=missing_key, height=80,
            )
        submitted = st.button("Save and continue", type="primary")
    if not submitted:
        return
    if not DESIGNER_MODE and any(
        row["reasonableness"] is None or row["relevance"] is None
        for row in reviews
    ):
        st.warning("Give both scores for every claim.")
        return
    st.session_state.answers["b0_direct_knowledge_review"] = {
        "knowledge_items": reviews,
        "knowledge_coverage_percent": coverage,
        "missing_knowledge_text": missing_text.strip(),
        "offline_source": source,
        "model_profile": knowledge.get("model", ""),
    }
    st.session_state.questionnaire_stage = 7
    st.session_state.sync_preview_stage = True
    st.rerun()


def render_new_knowledge_review(study: dict[str, Any], scene_id: str) -> None:
    render_b0_direct_knowledge_review(study, scene_id)


@st.fragment(run_every=1.0)
def render_situated_generation_wait(
    request_payload: dict[str, Any],
) -> None:
    """Refresh until one request returns all person and group cards."""
    if collect_situated_reasoning_generation(request_payload, wait=False):
        st.rerun()
    st.info("Preparing all person and group cards together.")


@st.fragment(run_every=1.0)
def render_knowledge_generation_wait_only(
    request_payload: dict[str, Any],
) -> None:
    """Refresh 4.2 when a designer opened it before 4.1 finished."""
    if collect_reasoning_generation(request_payload, wait=False):
        st.rerun()
    st.info("Preparing the relevant guidance first.")


def render_situated_reasoning_review(
    study: dict[str, Any], scene_id: str
) -> None:
    scene = study["scenes"][scene_id]
    image_path = SAMPLE_DATA / scene["image"]
    scene_state, scene_summary, robot_task = build_retrieval_context(
        study, scene_id
    )
    knowledge_request = reasoning_request_payload(
        image_id=scene_id,
        scene_state=scene_state,
        scene_summary=scene_summary,
        robot_task=robot_task,
        generation_knowledge=generation_materials_for_scene(
            study, scene_id
        ).get("knowledge", []),
    )
    collect_reasoning_generation(knowledge_request, wait=False)

    st.subheader("4.2 Review people and groups")
    generation_error = st.session_state.answers.get("situated_generation_error")
    if generation_error:
        st.error(generation_error)
        if st.button("Try again", type="primary"):
            st.session_state.answers.pop("situated_generation_error", None)
            st.session_state.pop("situated_future", None)
            st.session_state.pop("situated_future_fingerprint", None)
            st.rerun()
        return

    if not st.session_state.answers.get("reasoning_chain"):
        render_knowledge_generation_wait_only(knowledge_request)
        return
    request_payload = situated_reasoning_request_payload(
        image_id=scene_id,
        scene_state=scene_state,
        scene_summary=scene_summary,
        robot_task=robot_task,
    )
    collect_situated_reasoning_generation(request_payload, wait=False)
    chain = st.session_state.answers.get("situated_reasoning_chain", {})
    if not chain:
        render_situated_generation_wait(request_payload)
        return

    review_options = (1, 2, 3, 4, 5)
    def paragraph(parts: list[Any]) -> str:
        sentences: list[str] = []
        for part in parts:
            text = str(part or "").strip()
            if not text:
                continue
            text = text.rstrip(" ,;:")
            if text[-1] not in ".!?":
                text += "."
            sentences.append(text)
        return " ".join(sentences)

    reasoning_steps = chain.get("reasoning_steps", [])
    reviewed_groups = {
        str(group.get("group_id", "Group")): [
            str(value) for value in group.get("member_ids", [])
        ]
        for group in st.session_state.answers.get(
            "social_group_review", {}
        ).get("groups", [])
    }
    reviewed_people = [str(value) for value in scene_state]
    expected_scope_ids = [*reviewed_people, *reviewed_groups]
    steps_by_scope: dict[str, dict[str, Any]] = {}
    duplicate_scope_ids: list[str] = []
    for step in reasoning_steps:
        scope_ids = [str(value) for value in step.get("scope_ids", [])]
        if not scope_ids:
            continue
        scope_id = scope_ids[0]
        if scope_id in steps_by_scope:
            duplicate_scope_ids.append(scope_id)
        steps_by_scope[scope_id] = step

    missing_scope_ids = [
        scope_id for scope_id in expected_scope_ids if scope_id not in steps_by_scope
    ]
    if missing_scope_ids or duplicate_scope_ids:
        problem_parts: list[str] = []
        if missing_scope_ids:
            problem_parts.append("missing " + ", ".join(missing_scope_ids))
        if duplicate_scope_ids:
            problem_parts.append("repeated " + ", ".join(duplicate_scope_ids))
        st.error(
            "The system reasoning is incomplete: "
            + "; ".join(problem_parts)
            + ". Generate it again before a participant reviews it."
        )
        if st.button("Generate the complete reasoning again", type="primary"):
            st.session_state.answers.pop("situated_reasoning_chain", None)
            st.session_state.answers.pop(
                "situated_generation_fingerprint", None
            )
            st.session_state.pop("situated_future", None)
            st.session_state.pop("situated_future_fingerprint", None)
            start_situated_reasoning_generation(request_payload)
            st.rerun()
        return

    with st.form("reasoning_chain_review_form"):
        step_reviews: list[dict[str, Any]] = []
        scope_tabs = st.tabs(expected_scope_ids)
        for step_index, scope_id in enumerate(expected_scope_ids, 1):
            step = steps_by_scope[scope_id]
            step_id = str(step.get("step_id", f"RS{step_index}"))
            scope_ids = [str(value) for value in step.get("scope_ids", [])]
            with scope_tabs[step_index - 1]:
                with st.container(border=True):
                    st.markdown(f"### {scope_id}")
                    if scope_id in reviewed_groups:
                        st.image(
                            focused_people_image(
                                str(image_path),
                                tuple(reviewed_groups[scope_id]),
                                soft_focus=True,
                            ),
                            width="stretch",
                        )
                    else:
                        st.image(
                            focused_person_image(
                                str(image_path), scope_id, soft_focus=True
                            ),
                            width="stretch",
                        )
                    st.markdown(f"**Current robot task:** {robot_task}")
                    if scope_id in reviewed_groups:
                        st.caption(
                            "People in this group: "
                            + ", ".join(reviewed_groups[scope_id])
                        )
                    st.markdown("**1. Key details in this situation**")
                    st.write(paragraph([step.get("condition", "")]))
                    condition_accuracy = st.segmented_control(
                        "Accurate",
                        options=review_options,
                        default=None,
                        key=f"review_chain_{step_id}_condition_accuracy",
                        width="stretch",
                    )

                    st.markdown("**2. What people may expect**")
                    st.write(paragraph([step.get("social_expectation", "")]))
                    social_expectation_reasonableness = st.segmented_control(
                        "Reasonable",
                        options=review_options,
                        default=None,
                        key=(
                            f"review_chain_{step_id}_"
                            "social_expectation_reasonableness"
                        ),
                        width="stretch",
                    )

                    st.markdown("**3. What the robot should do**")
                    st.write(paragraph([step.get("navigation_principle", "")]))
                    navigation_principle_reasonableness = st.segmented_control(
                        "Reasonable",
                        options=review_options,
                        default=None,
                        key=(
                            f"review_chain_{step_id}_"
                            "navigation_principle_reasonableness"
                        ),
                        width="stretch",
                    )
                    correction = st.text_area(
                        "If this is wrong or incomplete, briefly correct it.",
                        height=120,
                        key=f"review_chain_{step_id}_correction",
                    )
                step_reviews.append(
                    {
                        "step_id": step_id,
                        "scope_type": str(step.get("scope_type", "scene")),
                        "scope_ids": scope_ids,
                        "navigation_rules": reasoning_text_items(
                            step.get("navigation_rules")
                        ),
                        "evidence_ids": [
                            str(value)
                            for value in step.get("evidence_ids", [])
                        ],
                        "condition_accuracy": condition_accuracy,
                        "social_expectation_reasonableness": (
                            social_expectation_reasonableness
                        ),
                        "navigation_principle_reasonableness": (
                            navigation_principle_reasonableness
                        ),
                        "correction": correction.strip(),
                    }
                )
        submitted = st.form_submit_button("Save the reasoning review and continue")
    if submitted:
        missing_ratings: list[str] = []
        for value in step_reviews:
            if any(
                value[field_name] is None
                for field_name in (
                    "condition_accuracy",
                    "social_expectation_reasonableness",
                    "navigation_principle_reasonableness",
                )
            ):
                missing_ratings.append(value["step_id"])
        if not DESIGNER_MODE and missing_ratings:
            st.warning(
                "Give all ratings for each card before continuing: "
                + ", ".join(missing_ratings)
            )
            return
        st.session_state.answers["reasoning_chain_review"] = {
            "chain_id": chain.get("chain_id", "RCHAIN1"),
            "reasoning_chain": chain,
            "knowledge_review": st.session_state.answers.get(
                "reasoning_knowledge_review", {}
            ),
            "step_reviews": step_reviews,
        }
        st.session_state.questionnaire_stage = 6
        st.rerun()


INSTRUCTION_TYPE_LABELS = {
    "motion": "Movement",
    "communication": "Communication",
    "coordination": "Coordination with people",
}

PARTICIPANT_INSTRUCTION_CATEGORIES = {
    1: "not_suitable",
    2: "not_applicable",
    3: "acceptable",
    4: "preferred",
}


def participant_instruction_text(value: Any) -> str:
    """Remove source notes that participants must not see."""
    text = str(value or "").strip()
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.split(
        r"(?i)\bdata\s*:?\s*sources?\s*:", text, maxsplit=1
    )[0]
    return re.sub(r"\s+", " ", text).strip()


def participant_reason_text(value: Any) -> str:
    """Return only the first plain sentence of a candidate reason."""
    text = participant_instruction_text(value)
    first_sentence = re.match(r"^.*?\.", text)
    if first_sentence:
        return first_sentence.group(0).strip()
    return text


def combined_instruction_candidates(
    study: dict[str, Any], scene_id: str, live_candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Combine live RAG candidates with instructions from stimulus generation."""
    live: list[dict[str, Any]] = []
    for item in live_candidates:
        candidate = dict(item)
        source_id = str(candidate.get("instruction_id", ""))
        candidate["instruction_id"] = f"live-{source_id}"
        candidate["source_instruction_id"] = source_id
        candidate["origin"] = "live_graph_rag"
        candidate["legacy_category"] = str(
            candidate.get("system_category", "")
        )
        candidate["legacy_reason"] = str(candidate.get("system_reason", ""))
        live.append(candidate)

    original = [
        dict(item)
        for item in generation_materials_for_scene(study, scene_id).get(
            "instructions", []
        )
    ]
    combined: list[dict[str, Any]] = []
    for index in range(max(len(live), len(original))):
        if index < len(live):
            combined.append(live[index])
        if index < len(original):
            combined.append(original[index])
    for display_order, candidate in enumerate(combined, start=1):
        candidate["display_order"] = display_order
    return combined


def render_independent_instruction(
    study: dict[str, Any], scene_id: str
) -> None:
    scene = study["scenes"][scene_id]
    person_ids = reviewed_person_ids(scene)
    scene_state, scene_summary, robot_task = build_retrieval_context(
        study, scene_id
    )
    st.subheader("5. What should the robot do next?")
    st.image(numbered_people_image(str(SAMPLE_DATA / scene["image"]),
                                   tuple(person_ids)), width="stretch")
    st.markdown(f"**Current robot task:** {robot_task}")

    saved_instruction = st.session_state.answers.get("independent_instruction", {})
    if not isinstance(saved_instruction, dict):
        saved_instruction = {"motion": str(saved_instruction)}
    independent_saved = bool(saved_instruction.get("motion"))
    locked = independent_saved and not DESIGNER_MODE

    motion = st.text_area(
        "To complete this task, what should the robot do next?",
        value=str(saved_instruction.get("motion", "")),
        height=100,
        placeholder=(
            "For example, the robot could continue, slow down, wait, stop, "
            "or change its route. Give your own answer."
        ),
        disabled=locked,
        key=f"instruction_{scene_id}_motion",
    )

    communication_needed = st.radio(
        "Should the robot say or signal anything to anyone?",
        options=("Yes", "No", "Not sure"),
        index=(
            ("Yes", "No", "Not sure").index(
                saved_instruction.get("communication_needed")
            )
            if saved_instruction.get("communication_needed")
            in ("Yes", "No", "Not sure")
            else None
        ),
        horizontal=True,
        disabled=locked,
        key=f"instruction_{scene_id}_communication_needed",
    )
    communication = st.text_input(
        "If yes, what should the robot say or signal?",
        value=str(saved_instruction.get("communication", "")),
        disabled=locked or communication_needed != "Yes",
        key=f"instruction_{scene_id}_communication",
    )
    communication_purpose = st.text_input(
        "Why should the robot communicate?",
        value=str(saved_instruction.get("communication_purpose", "")),
        disabled=locked or communication_needed != "Yes",
        key=f"instruction_{scene_id}_communication_purpose",
    )

    coordination_needed = st.radio(
        "Does the robot need to change when or where it moves because of another person?",
        options=("Yes", "No", "Not sure"),
        index=(
            ("Yes", "No", "Not sure").index(
                saved_instruction.get("coordination_needed")
            )
            if saved_instruction.get("coordination_needed")
            in ("Yes", "No", "Not sure")
            else None
        ),
        horizontal=True,
        disabled=locked,
        key=f"instruction_{scene_id}_coordination_needed",
    )
    coordination_people: list[str] = []
    saved_coordination_people = saved_instruction.get("coordination_people", [])
    if coordination_needed == "Yes":
        st.write("Select each person involved.")
        columns = st.columns(min(4, max(1, len(person_ids))))
        for index, person_id in enumerate(person_ids):
            with columns[index % len(columns)]:
                if st.checkbox(
                    person_id,
                    value=person_id in saved_coordination_people,
                    disabled=locked,
                    key=f"instruction_{scene_id}_{person_id}_coordination",
                ):
                    coordination_people.append(person_id)
    coordination = st.text_input(
        "If yes, what should the robot change about when or where it moves?",
        value=str(saved_instruction.get("coordination", "")),
        disabled=locked or coordination_needed != "Yes",
        key=f"instruction_{scene_id}_coordination",
    )

    submit_independent = st.button(
        "Save and continue",
        type="primary",
        disabled=locked,
    )

    if submit_independent:
        if not motion.strip():
            st.warning("Enter one short movement instruction before continuing.")
            return
        if communication_needed is None or coordination_needed is None:
            st.warning("Answer both yes, no, or not sure questions.")
            return
        if communication_needed == "Yes" and not communication.strip():
            st.warning("Enter what the robot should communicate.")
            return
        if coordination_needed == "Yes" and not coordination.strip():
            st.warning("Enter how the robot should coordinate.")
            return
        st.session_state.answers["independent_instruction"] = {
            "motion": motion.strip(),
            "communication_needed": communication_needed,
            "communication": communication.strip(),
            "communication_purpose": communication_purpose.strip(),
            "coordination_needed": coordination_needed,
            "coordination_people": coordination_people,
            "coordination": coordination.strip(),
        }
        st.session_state.questionnaire_stage = 7
        st.rerun()


@st.fragment(run_every=1.0)
def wait_for_page_three_knowledge() -> None:
    if page_three_knowledge_sections() is not None:
        st.rerun()
    st.info("Preparing knowledge for the possible actions.")


def render_b0_direct_instruction_review(
    study: dict[str, Any], scene_id: str,
) -> None:
    try:
        knowledge, instruction_result, source = load_offline_reviews(
            st.session_state.get("active_group", "sample"),
            scene_id,
            str(study["scenes"][scene_id].get("image_sha256", "")),
            str(study["scenes"][scene_id].get("offline_review_path", "")),
        )
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Offline actions are unavailable: {exc}")
        return
    if (
        not DESIGNER_MODE
        and not st.session_state.answers.get("b0_direct_knowledge_review")
    ):
        st.info("Review the claims before reviewing possible actions.")
        return
    scene = study["scenes"][scene_id]
    cards = knowledge["answer"]["knowledge_items"]
    actions = instruction_result["answer"]["instructions"]
    st.subheader("5. Instruction review")
    st.image(numbered_people_image(str(SAMPLE_DATA / scene["image"]),
                                   tuple(reviewed_person_ids(scene))), width="stretch")
    _, _, robot_task = build_retrieval_context(study, scene_id)
    st.markdown(f"**Current robot task:** {robot_task}")
    with st.container(border=True):
        for index, card in enumerate(cards, 1):
            st.write(f"Claim {index}: {card['text']}")
    labels = {
        f"K{index}": f"Claim {index}"
        for index, card in enumerate(cards, 1)
    }
    reviews: list[dict[str, Any]] = []
    for index, action in enumerate(actions, 1):
        with st.container(border=True):
            st.markdown(f"**{action['type'].capitalize()}: {action['instruction']}**")
            claimed_cards = [
                f"K{card_index}"
                for card_index, card in enumerate(cards, 1)
                if set(card["knowledge_ids"]) & set(action["knowledge_ids"])
            ]
            left, right = st.columns(2)
            with left:
                score = st.segmented_control(
                    "How reasonable is this action?",
                    options=[1, 2, 3, 4, 5], default=None,
                    key=f"b0_pilot_action_{index}_reasonable",
                    width="stretch",
                )
            with right:
                selected_labels = st.multiselect(
                    "Which claims support this action?",
                    options=[*labels.values(), "None of the above"],
                    key=f"b0_pilot_action_{index}_support",
                )
            selected_card_ids = [
                card_id for card_id, label in labels.items()
                if label in selected_labels
            ]
            no_support = "None of the above" in selected_labels
            reason = ""
            if score in (1, 2) or no_support:
                reason = st.text_area(
                    "Briefly explain your rating or why no claim supports it.",
                    key=f"b0_pilot_action_{index}_reason", height=80,
                ).strip()
            reviews.append({
                "instruction_id": f"I{index}",
                "instruction_type": action["type"],
                "text": action["instruction"],
                "model_reason": action["why"],
                "model_knowledge_ids": action["knowledge_ids"],
                "model_field_ids": action["field_ids"],
                "model_cited_card_ids": claimed_cards,
                "participant_score": score,
                "participant_supporting_card_ids": selected_card_ids,
                "participant_supports_none": no_support,
                "participant_reason": reason,
            })
    if not st.button("Save my review", type="primary"):
        return
    if not DESIGNER_MODE:
        for index, review in enumerate(reviews, 1):
            if review["participant_score"] is None:
                st.warning(f"Rate action {index} before continuing.")
                return
            if not review["participant_supporting_card_ids"] and not review["participant_supports_none"]:
                st.warning(f"Select supporting claims for action {index}.")
                return
            if review["participant_supporting_card_ids"] and review["participant_supports_none"]:
                st.warning(f"For action {index}, select claims or None of the above.")
                return
            if (review["participant_score"] in (1, 2) or review["participant_supports_none"]) and not review["participant_reason"]:
                st.warning(f"Briefly explain your answer for action {index}.")
                return
    st.session_state.answers["candidate_instruction_reviews"] = reviews
    st.session_state.answers["b0_direct_instruction_pilot"] = {
        "offline_source": source,
        "model": instruction_result.get("model", ""),
    }
    if DESIGNER_MODE:
        st.session_state.questionnaire_stage = 8
        st.rerun()
    st.session_state.questionnaire_stage = 8
    st.rerun()


def render_instruction_review(study: dict[str, Any], scene_id: str) -> None:
    render_b0_direct_instruction_review(study, scene_id)


def finish_questionnaire(study: dict[str, Any], scene_id: str) -> None:
    """Save the complete response only after the image comparisons."""
    if not DESIGNER_MODE and not st.session_state.get("preview_only", False):
        scene = study["scenes"][scene_id]
        payload = {
            "schema_version": "0.8",
            "study_id": study["study_id"],
            "consent": st.session_state.get("consent_record", {}),
            "robot_attitude": st.session_state.get("robot_attitude", ""),
            "image_id": scene_id,
            "source_custom_id": scene.get("source_custom_id", ""),
            "image_sha256": scene.get("image_sha256", ""),
            "proposal_source": study.get("proposal_source", ""),
            "condition_type": scene["condition_type"],
            "robot_task": scene.get("robot_task", study.get("robot_task", "")),
            "answers": st.session_state.answers,
        }
        st.session_state.setdefault("pending_response_id", uuid4().hex)
        try:
            stored = save_response(
                payload, response_id=st.session_state.pending_response_id
            )
        except ResponseStorageError:
            st.error(
                "Your response was not confirmed in the secure store. "
                "Your answers are still here. Please try again."
            )
            return
        st.session_state.pending_response_id = stored.response_id
        st.session_state.saved_response_id = stored.response_id
        st.session_state.saved_response_backend = stored.backend
        st.session_state.saved_response_json = stored.json_text
    st.session_state.questionnaire_stage = len(STAGES) + 1
    st.rerun()


def render_counterfactual_scene_review(
    study: dict[str, Any], scene_id: str,
) -> None:
    """Compare the selected image with every available image in its group."""
    st.subheader("6. Compare related images")
    main_scene = study["scenes"][scene_id]

    def robot_task(scene: dict[str, Any]) -> str:
        return str(scene.get("robot_task") or study.get("robot_task", "")).strip()

    def same_image(scene: dict[str, Any]) -> bool:
        main_hash = str(main_scene.get("image_sha256", ""))
        other_hash = str(scene.get("image_sha256", ""))
        return (
            main_scene.get("raw_image") == scene.get("raw_image")
            or bool(main_hash and other_hash and main_hash == other_hash)
        )

    def task_only_comparison(scene: dict[str, Any]) -> bool:
        return (
            robot_task(main_scene) != robot_task(scene)
            and same_image(scene)
            and "robot_task" in (
                main_scene.get("condition_type"), scene.get("condition_type")
            )
        )

    other_ids = [
        other_id for other_id, other in study["scenes"].items()
        if other_id != scene_id
        and other.get("review_availability", "ready") == "ready"
        and (SAMPLE_DATA / str(other.get("raw_image", ""))).is_file()
    ]
    other_ids.sort(key=lambda other_id: (
        0 if task_only_comparison(study["scenes"][other_id])
        else 1 if study["scenes"][other_id].get("condition_type") == "robot_task"
        else 2
    ))
    if not other_ids:
        st.info("There are no other images in this group to compare.")
        if st.button("Finish questionnaire", type="primary"):
            finish_questionnaire(study, scene_id)
        return

    reviewed_main_text = str(
        st.session_state.answers.get("compact_scene_review", {})
        .get("scene", {}).get("reviewed_condition", "")
    ).strip() or str(main_scene.get("whole_scene_description", "")).strip()
    saved_reviews = st.session_state.answers.setdefault(
        "counterfactual_scene_reviews", {}
    )
    index = min(
        max(int(st.session_state.get("counterfactual_index", 0)), 0),
        len(other_ids) - 1,
    )
    st.session_state.counterfactual_index = index
    other_id = other_ids[index]
    other_scene = study["scenes"][other_id]
    saved = saved_reviews.get(other_id, {})
    proposed_text = str(other_scene.get("whole_scene_description", "")).strip()
    if not proposed_text:
        for matching_id, matching_scene in study["scenes"].items():
            if matching_id != other_id and (
                matching_scene.get("raw_image") == other_scene.get("raw_image")
            ):
                proposed_text = str(
                    matching_scene.get("whole_scene_description", "")
                ).strip()
                if proposed_text:
                    break
    main_task = robot_task(main_scene)
    other_task = robot_task(other_scene)
    task_changed = main_task != other_task
    task_only = task_only_comparison(other_scene)

    st.markdown(f"**Main image description:** {reviewed_main_text}")
    with st.form(f"compare_{scene_id}_{other_id}", enter_to_submit=False):
        if task_only:
            _, image_column, _ = st.columns([1, 3, 1])
            with image_column:
                st.markdown("**Main image**")
                st.image(str(SAMPLE_DATA / main_scene["raw_image"]), width="stretch")
            st.markdown(f"**Main robot task: {main_task}**")
            st.markdown(f"**Counterfactual robot task: {other_task}**")
            st.markdown(
                '<p style="color:#c62838;font-size:1.25rem;font-weight:700;'
                'margin:1rem 0 .5rem">Now focus on the counterfactual robot task.</p>',
                unsafe_allow_html=True,
            )
            description = proposed_text
        else:
            left, right = st.columns(2, gap="medium")
            with left:
                st.markdown("**Main image**")
                st.image(str(SAMPLE_DATA / main_scene["raw_image"]), width="stretch")
            with right:
                st.markdown("**Counterfactual image**")
                st.image(str(SAMPLE_DATA / other_scene["raw_image"]), width="stretch")
            st.markdown(
                '<p style="color:#c62838;font-size:1.25rem;font-weight:700;'
                'margin:1rem 0 .5rem">Now focus on the counterfactual image.</p>',
                unsafe_allow_html=True,
            )
            if task_changed:
                st.markdown(f"**Main robot task:** {main_task}")
                st.markdown(f"**Counterfactual robot task:** {other_task}")
            description = st.text_area(
                "Does this description match the counterfactual image? Edit it if needed.",
                value=str(saved.get("reviewed_description", proposed_text)),
                height=90,
            )
        difference = st.text_input(
            "What is the most obvious difference caused by the new robot task?"
            if task_only else
            "What is the most obvious difference between the two images?",
            value=str(saved.get("most_obvious_difference", "")),
        )
        social_change = st.text_input(
            "What is the most obvious change in social norms or social information caused by the new robot task?"
            if task_only else
            "What is the most obvious change in social norms or social information between the two images?",
            value=str(saved.get("social_change", "")),
        )
        movement = st.text_input(
            "What should the robot do next?"
            if task_only else
            "What should the robot do next in the counterfactual image?",
            value=str(saved.get("movement", "")),
            placeholder="For example, the robot can continue, slow down, wait, stop, or change its route. Give your own answer.",
        )
        communication = st.text_input(
            "Does the robot need to say or signal anything?"
            if task_only else
            "Does the robot need to say or signal anything? If so, what?",
            value=str(saved.get("communication", "")),
        )
        coordination = st.text_input(
            "Does the robot need to coordinate with anyone?"
            if task_only else
            "Does the robot need to coordinate with anyone? If so, how?",
            value=str(saved.get("coordination", "")),
        )
        submitted = st.form_submit_button(
            "Save and next image" if index < len(other_ids) - 1
            else "Save and finish",
            type="primary",
        )
    if index > 0 and st.button("Previous image"):
        st.session_state.counterfactual_index = index - 1
        st.rerun()
    if not submitted:
        return
    if not DESIGNER_MODE and not all(
        item.strip() for item in (
            description, difference, social_change, movement,
            communication, coordination,
        )
    ):
        st.warning("Answer every question. Write No if no communication or coordination is needed.")
        return
    saved_reviews[other_id] = {
        "comparison_type": "robot_task" if task_only else "image",
        "main_image_id": scene_id,
        "other_image_id": other_id,
        "main_image_sha256": main_scene.get("image_sha256", ""),
        "other_image_sha256": other_scene.get("image_sha256", ""),
        "reviewed_main_description": reviewed_main_text,
        "main_robot_task": main_task,
        "other_robot_task": other_task,
        "proposed_other_description": proposed_text,
        "reviewed_description": description.strip(),
        "description_reviewed": not task_only,
        "most_obvious_difference": difference.strip(),
        "social_change": social_change.strip(),
        "movement": movement.strip(),
        "communication": communication.strip(),
        "coordination": coordination.strip(),
    }
    if index < len(other_ids) - 1:
        st.session_state.counterfactual_index = index + 1
        st.rerun()
    finish_questionnaire(study, scene_id)


def render_prolific_exit(url: str, message: str, *, auto_redirect: bool) -> None:
    """Send a Prolific participant to one fixed completion path."""
    st.info(message)
    st.link_button("Return to Prolific", url, type="primary")
    if auto_redirect:
        st.html(
            f"<script>window.location.replace({json.dumps(url)});</script>",
            unsafe_allow_javascript=True,
        )


def render_complete() -> None:
    if DESIGNER_MODE or st.session_state.get("preview_only", False):
        st.success("Sample preview complete. No response was saved.")
        if st.button("Start another sample"):
            reset_for_scene(
                st.session_state.scene_id,
                clear_saved=True,
            )
            st.rerun()
        return
    st.success("Your response was saved. Thank you.")
    st.caption(f"Submission receipt: {st.session_state.saved_response_id}")
    st.download_button(
        "Download a copy of your response (optional)",
        data=st.session_state.saved_response_json,
        file_name=f"{st.session_state.saved_response_id}.json",
        mime="application/json",
    )
    if st.session_state.get("prolific_entry", False):
        render_prolific_exit(
            PROLIFIC_COMPLETION_URL,
            "Returning to Prolific now.",
            auto_redirect=True,
        )


def render_page_zero(formal_mode: bool) -> None:
    """Collect active consent and eligibility before displaying study material."""
    terminal_result = st.session_state.get("page_zero_result")
    if terminal_result == "no_consent":
        render_prolific_exit(
            PROLIFIC_NO_CONSENT_URL, "You did not consent. No answers were saved.",
            auto_redirect=st.session_state.get("prolific_entry", False),
        )
        return
    if terminal_result == "screened_out":
        render_prolific_exit(
            PROLIFIC_SCREENOUT_URL, "This study is not a match for you. No answers were saved.",
            auto_redirect=st.session_state.get("prolific_entry", False),
        )
        return
    st.title("0. Study information and consent")
    consent_ready = CONSENT_FINALIZED and APPROVED_CONSENT_FILE.is_file()
    prolific_entry = formal_mode and bool(re.fullmatch(
        r"[A-Za-z0-9]{24}", str(st.query_params.get("PROLIFIC_PID", "")).strip()
    ))
    preview_only = formal_mode and not prolific_entry
    st.subheader("Background")
    st.write(
        "You will review AI-generated images of indoor places shared by people and a robot, "
        "such as hospitals and university campuses. You will describe what you see, "
        "explain which social norms the robot should follow, and say how it should move "
        "to continue its task. You will also review possible robot actions and related images."
    )
    st.write(
        "Robots can help in busy places. In a hospital, a robot might deliver supplies "
        "or medicine, or help someone find a room. To do that well, it needs to notice "
        "people and respect the space around them."
    )
    st.video(INTRO_VIDEO_URL, width=880)
    st.subheader("Study information and consent")
    st.write("Read the information on this page before you decide.")
    if consent_ready:
        st.markdown(APPROVED_CONSENT_FILE.read_text(encoding="utf-8"))
    else:
        st.write(
            "Taking part is your choice. Close this page to stop before you submit. "
            "If you submit, we save your answers and submission time in a private research database. "
            "We do not save your name or Prolific ID with your answers. "
            "Do not include identifying details in your answers. "
            "Because we cannot link a saved response back to you, we may not be able to remove it later. "
            "Results may appear in a thesis or publication without naming you. "
            "The payment is shown on Prolific."
        )
        st.markdown(
            "Questions about the study? Contact Li Xiangqi at "
            "[xiangqi.1.li@kcl.ac.uk](mailto:xiangqi.1.li@kcl.ac.uk) or "
            "Dr Oya Celiktutan at "
            "[oya.celiktutan@kcl.ac.uk](mailto:oya.celiktutan@kcl.ac.uk)."
        )
    st.write("Select Yes only if you understand the information above and choose to take part.")

    consent = st.radio(
        "Do you agree to take part in this study?",
        ("Yes", "No"),
        index=None,
        key="consent_choice",
        horizontal=True,
    )
    attitude = st.radio(
        "How do you feel about robots operating in spaces shared with people?",
        ATTITUDE_OPTIONS,
        index=None,
        key="attitude_choice",
    )
    selection = (consent, attitude)
    if (st.session_state.get("page_zero_selection") != selection
            and st.session_state.get("page_zero_result") not in {"no_consent", "screened_out"}):
        st.session_state.pop("page_zero_result", None)
    submitted = st.button("Continue", type="primary")
    if submitted:
        st.session_state.page_zero_selection = selection
        if consent is None:
            st.session_state.page_zero_result = "missing_consent"
        elif consent == "No":
            st.session_state.page_zero_result = "no_consent"
        elif attitude is None:
            st.session_state.page_zero_result = "missing_attitude"
        elif attitude == ATTITUDE_OPTIONS[-1]:
            st.session_state.page_zero_result = "screened_out"
        else:
            st.session_state.page_zero_result = "eligible"
        if st.session_state.page_zero_result in {"no_consent", "screened_out"}:
            st.query_params["exit"] = st.session_state.page_zero_result
            st.rerun()
    result = st.session_state.get("page_zero_result")
    if result in {"missing_consent", "missing_attitude"}:
        st.warning("Please answer both questions before continuing.")
        return
    if result == "no_consent":
        render_prolific_exit(
            PROLIFIC_NO_CONSENT_URL,
            "You did not consent. No answers were saved.",
            auto_redirect=prolific_entry,
        )
        return
    if result == "screened_out":
        render_prolific_exit(
            PROLIFIC_SCREENOUT_URL,
            "This study is not a match for you. No answers were saved.",
            auto_redirect=prolific_entry,
        )
        return
    if result != "eligible":
        return
    if formal_mode and not preview_only and not consent_ready:
        st.error("The study information is not ready for Prolific participants.")
        return
    st.session_state.consent_record = {
        "agreed": True,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "information_version": "sample-v1" if not consent_ready else "approved-v1",
    }
    st.session_state.robot_attitude = attitude
    st.session_state.preview_only = preview_only
    st.session_state.prolific_entry = prolific_entry
    st.session_state.page_zero_complete = True
    st.rerun()


def _dataset_setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, "")).strip()
    except (FileNotFoundError, KeyError, AttributeError):
        return ""


def render_dataset_image_entry() -> None:
    """Use the same questionnaire pages for every prepared dataset image."""
    token = _dataset_setting("HF_TOKEN")
    repo = _dataset_setting("HF_DATASET_REPO") or DEFAULT_HF_DATASET_REPO
    use_local = not token and MAINTAINED_DATA_ROOT.is_dir()
    try:
        if use_local:
            keys = image_keys_from_folder(MAINTAINED_DATA_ROOT)
        else:
            keys = image_keys_from_repo(token, repo)
    except Exception:
        st.error("The private image Dataset is not available. Please try again later.")
        return
    if not keys:
        st.error("No questionnaire images are available yet.")
        return
    requested_scene = str(st.query_params.get("scene", ""))
    requested_image = str(st.query_params.get("image", ""))
    requested_group = (
        f"{requested_scene.split('_', 1)[0]}/{requested_scene}"
        if requested_scene else ""
    )
    requested_key = (requested_group, requested_image)
    if requested_key not in keys and not DESIGNER_MODE:
        st.error("This image link is not valid. Please use the link supplied for the study.")
        return
    if requested_key not in keys and DESIGNER_MODE:
        first_group, first_image = keys[0]
        st.query_params["scene"] = first_group.split("/", 1)[1]
        st.query_params["image"] = first_image
        st.rerun()
    selected = requested_key if requested_key in keys else keys[0]
    if DESIGNER_MODE:
        options = [f"{group}/{image_id}" for group, image_id in keys]
        selected_option = st.sidebar.selectbox(
            "Image", options, index=keys.index(selected),
            key=f"dataset_image_menu_{requested_scene}_{requested_image}",
        )
        selected = tuple(selected_option.rsplit("/", 1))
        scene_name = selected[0].split("/", 1)[1]
        if (requested_scene, requested_image) != (scene_name, selected[1]):
            st.query_params["scene"] = scene_name
            st.query_params["image"] = selected[1]
    group, image_id = selected
    dataset = None if use_local else PrivateImageDataset(token, repo)

    def selected_file(file_group: str, file_image: str, suffix: str) -> Path:
        if use_local:
            return MAINTAINED_DATA_ROOT / file_group / f"{file_image}{suffix}"
        assert dataset is not None
        return dataset.file(file_group, file_image, suffix)

    try:
        image_ids = [candidate_id for candidate_group, candidate_id in keys
                     if candidate_group == group]
        study = build_dataset_study(
            group, image_ids,
            lambda candidate_id, suffix: selected_file(group, candidate_id, suffix),
        )
    except Exception:
        logging.exception("Could not load the selected questionnaire image group")
        st.error("This image group could not be loaded. Please try again later.")
        return
    if not DESIGNER_MODE:
        st.html("<style>[data-testid='stSidebar'], "
                "[data-testid='collapsedControl'] {display:none!important}</style>")
        if storage_backend() != "supabase" or not storage_is_ready():
            st.error("The secure response store is not ready. This questionnaire is closed.")
            return
    if st.session_state.get("active_group") != group:
        for state_key in list(st.session_state):
            if state_key not in {
                "access_granted", "page_zero_complete", "consent_record",
                "robot_attitude", "prolific_entry", "preview_only",
            }:
                del st.session_state[state_key]
        st.session_state.active_group = group
    st.session_state.dataset_study = study
    initialise_state(study)
    st.session_state.setdefault("page_zero_complete", False)
    if not st.session_state.page_zero_complete:
        render_page_zero(not DESIGNER_MODE)
        return
    scene = study["scenes"][image_id]
    if scene["review_availability"] != "ready":
        st.image(scene["raw_image"], width="stretch")
        st.warning(
            "This image is not ready for the questionnaire. "
            "Its reviewed people or offline proposal is missing or does not match the image."
        )
        return
    if st.session_state.scene_id != image_id:
        reset_for_scene(image_id, study)
    render_questionnaire_body(study, image_id)


def render_questionnaire_body(study: dict[str, Any], scene_id: str) -> None:
    """Render the single six-page body used by B0 and prepared dataset images."""
    first_stage = first_stage_for_scene(study, scene_id)
    visible_stages = [
        stage for stage in VISIBLE_DESIGN_STAGES if stage >= first_stage
    ]
    if not DESIGNER_MODE and st.session_state.questionnaire_stage in visible_stages[1:]:
        if st.button("← Back one step"):
            current_index = visible_stages.index(
                st.session_state.questionnaire_stage
            )
            st.session_state.questionnaire_stage = visible_stages[
                current_index - 1
            ]
            st.rerun()
    stage = st.session_state.questionnaire_stage
    if DESIGNER_MODE:
        render_preview_navigation(first_stage)
    if stage in visible_stages:
        st.progress((visible_stages.index(stage) + 1) / len(visible_stages))
    if stage == 0:
        render_compact_scene_review(study, scene_id)
    elif stage == 1:
        render_user_answer(study, scene_id)
    elif stage == 2:
        render_space_and_action(study, scene_id)
    elif stage == 3:
        render_independent_knowledge(study, scene_id)
    elif stage == 4:
        render_new_knowledge_review(study, scene_id)
    elif stage == 5:
        render_situated_reasoning_review(study, scene_id)
    elif stage == 6:
        render_independent_instruction(study, scene_id)
    elif stage == 7:
        render_instruction_review(study, scene_id)
    elif stage == 8:
        render_counterfactual_scene_review(study, scene_id)
    else:
        render_complete()


def main() -> None:
    global DESIGNER_MODE
    DESIGNER_MODE = (
        os.getenv("KNOW2SOCNAV_DESIGNER_MODE", "0") == "1"
        or str(st.query_params.get("designer", "")).strip() == "1"
    )
    st.set_page_config(
        page_title="Know2SocNav questionnaire", layout="wide",
        initial_sidebar_state="expanded" if DESIGNER_MODE else "collapsed",
    )
    exit_reason = str(st.query_params.get("exit", "")).strip()
    exit_paths = {
        "no_consent": (PROLIFIC_NO_CONSENT_URL, "You did not consent. No answers were saved."),
        "screened_out": (PROLIFIC_SCREENOUT_URL, "This study is not a match for you. No answers were saved."),
        "attention_failed": (PROLIFIC_ATTENTION_URL, "The attention check was not passed. No response was saved."),
    }
    if exit_reason in exit_paths:
        url, message = exit_paths[exit_reason]
        prolific_entry = bool(re.fullmatch(
            r"[A-Za-z0-9]{24}", str(st.query_params.get("PROLIFIC_PID", "")).strip()
        ))
        render_prolific_exit(url, message, auto_redirect=prolific_entry)
        return
    if "scene" in st.query_params or "image" in st.query_params:
        render_dataset_image_entry()
        return
    formal_mode = PUBLIC_B0_MODE or (
        not MAINTAINED_DATA_ROOT.is_dir()
        and os.getenv("KNOW2SOCNAV_ALLOW_LOCAL_SAMPLE", "0") != "1"
    )
    if formal_mode and (storage_backend() != "supabase" or not storage_is_ready()):
        st.error("The secure response store is not ready. This questionnaire is closed.")
        st.stop()
    st.html("""<style>
        [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }
        div[data-testid="stElementContainer"]:has(div[data-testid="stImage"]) {
            width: 100% !important;
            max-width: 100% !important;
            align-self: stretch !important;
        }
        div[data-testid="stElementContainer"]:has(div[data-testid="stImage"])
        div[data-testid="stFullScreenFrame"] {
            width: 100% !important;
        }
        div[data-testid="stElementContainer"]:has(div[data-testid="stImage"])
        div[data-testid="stFullScreenFrame"] > div {
            width: 100% !important;
            justify-content: center !important;
        }
        div[data-testid="stImage"] {
            width: min(100%, 900px) !important;
            max-width: 900px !important;
            margin-left: auto !important;
            margin-right: auto !important;
        }
        div[data-testid="stImage"] img {
            display: block;
            max-width: 100%;
            height: auto;
            margin-inline: auto;
        }
    </style>""")
    expected_password = os.getenv("KNOW2SOCNAV_ACCESS_PASSWORD", "").strip()
    if not expected_password and ACCESS_PASSWORD_FILE.is_file():
        expected_password = ACCESS_PASSWORD_FILE.read_text(encoding="utf-8").strip()
    if expected_password and not st.session_state.get("access_granted", False):
        st.title("Questionnaire access")
        submitted_password = st.text_input("Password", type="password")
        if st.button("Open questionnaire", type="primary"):
            if hmac.compare_digest(submitted_password, expected_password):
                st.session_state.access_granted = True
                st.rerun()
            else:
                st.error("The password is not correct.")
        return

    catalog = () if formal_mode else group_catalog()
    catalog_by_key = {item["group_key"]: item for item in catalog}
    if formal_mode:
        selected_group = "sample"
    else:
        selected_group = st.session_state.get("group_selector", "sample")
        if selected_group not in {"sample", *catalog_by_key}:
            selected_group = "sample"
            st.session_state.group_selector = "sample"
    if st.session_state.get("active_group") != selected_group:
        for key in list(st.session_state):
            if key not in {"access_granted", "group_selector"}:
                del st.session_state[key]
        st.session_state.active_group = selected_group

    study = load_study()
    initialise_state(study)
    if st.session_state.pop("sync_preview_stage", False):
        st.session_state.preview_stage = (
            st.session_state.questionnaire_stage
        )

    scene_ids = ["B0"] if formal_mode else list(study["scenes"])
    if formal_mode:
        selected_scene = "B0"
    else:
        selected_scene = st.session_state.get("scene_selector", st.session_state.scene_id)
        if selected_scene not in scene_ids:
            selected_scene = study["default_image_id"]
    if selected_scene != st.session_state.last_scene_id:
        reset_for_scene(selected_scene, study)
        st.rerun()
    scene_id = st.session_state.scene_id
    availability = study["scenes"][scene_id].get("review_availability", "ready")
    if availability != "ready":
        st.image(str(SAMPLE_DATA / study["scenes"][scene_id]["raw_image"]),
                 width="stretch")
        st.warning(
            "This image is pending review and cannot be answered yet. "
            f"Reason: {availability.replace('_', ' ')}."
        )
        return
    first_stage = first_stage_for_scene(study, scene_id)
    visible_stages = [
        stage for stage in VISIBLE_DESIGN_STAGES if stage >= first_stage
    ]
    if DESIGNER_MODE:
        with st.expander("Designer controls"):
            st.selectbox(
                "Image group", ["sample", *catalog_by_key],
                format_func=lambda group_key: (
                    "Existing sample" if group_key == "sample" else
                    f"{group_key} ({catalog_by_key[group_key]['ready_count']}/"
                    f"{catalog_by_key[group_key]['image_count']} ready)"
                ),
                key="group_selector",
            )
            st.selectbox(
                "Questionnaire image", scene_ids,
                index=scene_ids.index(selected_scene),
                format_func=lambda item: study["scenes"][item]["display_name"],
                key="scene_selector",
            )
            st.selectbox(
                "Preview section", options=visible_stages,
                format_func=lambda stage: (
                    f"1. {COMPACT_REVIEW_TITLE}" if stage == 0 else
                    "2. User Answer" if stage == 1 else
                    "3. Space and robot action" if stage == 2 else
                    "4. Review claims" if stage == 4 else
                    "5. Instruction review" if stage == 7 else
                    "6. Compare related images" if stage == 8 else
                    f"{STAGE_NUMBERS[stage - 1]}. {STAGES[stage - 1]}"
                ),
                key="preview_stage", on_change=select_preview_stage,
            )
    if not st.session_state.page_zero_complete:
        render_page_zero(formal_mode)
        return
    if st.session_state.get("attention_failed", False):
        render_prolific_exit(
            PROLIFIC_ATTENTION_URL,
            "The attention check was not passed. No response was saved.",
            auto_redirect=st.session_state.get("prolific_entry", False),
        )
        return
    render_questionnaire_body(study, scene_id)


if __name__ == "__main__":
    main()

