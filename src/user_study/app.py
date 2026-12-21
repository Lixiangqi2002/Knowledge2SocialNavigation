"""Run the image-specific Know2SocNav questionnaire with Streamlit."""

from __future__ import annotations

import base64
import copy
from datetime import datetime, timezone
import hashlib
import html
import json
import logging
from io import BytesIO
import mimetypes
import os
from pathlib import Path
import re
import sys
from urllib.parse import parse_qs, urlparse
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from scipy import ndimage
import streamlit as st
import streamlit.components.v1 as components


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from user_study.maintained_catalog import DATA_ROOT as MAINTAINED_DATA_ROOT, person_color as maintained_person_color
from user_study.storage import (
    ResponseStorageError,
    save_response,
    save_progress,
    storage_backend,
    storage_is_ready,
    validated_prolific_pid,
)
from user_study.participant_privacy import NOTICE_VERSION, participant_text
from user_study.participant_intro import INFORMATION_SUMMARY, INTRO_PARAGRAPHS, SUMMARY_VERSION, full_information_text
from user_study.proxemic_3d import scene_html as proxemic_scene_html
from user_study.offline_reviews import load_offline_reviews
from user_study.private_dataset import (
    DEFAULT_REPO as DEFAULT_HF_DATASET_REPO,
    PrivateImageDataset,
)
from user_study.dataset_study import build_dataset_study
from user_study.release_catalog import DEFAULT_REVISION, read_catalog, group_entry
from user_study.bundles import bundle_catalog, bundle_for, bundle_metadata
from user_study.comparison_text import description_from_scene, edited_description


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
ASSET_ROOT = Path()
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
VISIBLE_DESIGN_STAGES = (0, 1, 2, 4, 8)
DESIGNER_MODE = os.getenv("KNOW2SOCNAV_DESIGNER_MODE", "0") == "1"
PARTICIPANT_INFORMATION_FILE = HERE / "participant_information.md"
INTRO_VIDEO_URL = "https://www.youtube.com/watch?v=ugOHxveRiyM"
PROLIFIC_NO_CONSENT_URL = "https://app.prolific.com/submissions/complete?cc=C1FLU6PE"
PROLIFIC_SCREENOUT_URL = "https://app.prolific.com/submissions/complete?cc=CII5ZLNK"
PROLIFIC_ATTENTION_URL = "https://app.prolific.com/submissions/complete?cc=C1E1NEOX"
PROLIFIC_COMPLETION_URL = "https://app.prolific.com/submissions/complete?cc=CHFT2RMF"
ATTITUDE_OPTIONS = (
    "Very positive",
    "Somewhat positive",
    "Neither positive nor negative",
    "Somewhat negative",
    "I do not want robots to operate in spaces shared with people",
)
MAX_REVIEWED_PEOPLE = 30
TEXT_WORD_LIMIT = 25
SOCIAL_INFORMATION_WORD_LIMIT = TEXT_WORD_LIMIT
REASONING_GENERATION_VERSION = "reasoning-chain-v26-general-norm-quota-4-1"
INSTRUCTION_GENERATION_VERSION = "instruction-generation-v6-page-three-knowledge"
ACCESS_PASSWORD_FILE = REPO_ROOT / ".streamlit" / "access_password"
PERSON_COLORS = (
    (255, 35, 70), (0, 115, 255), (0, 190, 65), (175, 20, 255),
    (255, 120, 0), (230, 200, 0), (255, 0, 190), (0, 210, 225),
)


def start_knowledge_review_job(
    kind: str, payload: dict[str, Any],
) -> None:
    # The questionnaire only reads claims prepared before publication.
    # Participant edits never start retrieval or model calls.
    return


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
            position: absolute; padding: 0; border: 2px solid transparent;
            border-radius: 5px; background: transparent;
            cursor: pointer; touch-action: manipulation;
        }
        .reasoning-hotspot:hover, .reasoning-hotspot:focus-visible,
        .reasoning-hotspot.active {
            border-color: var(--person-color); box-shadow: 0 0 0 1px white;
        }
        .reasoning-hotspot.has-selection {
            border-color: var(--person-color);
        }
        .reasoning-hotspot.has-selection span { box-shadow: 0 0 0 3px white, 0 0 0 5px #217a4c; }
        .reasoning-hotspot span {
            position: absolute; top: 35%; left: 50%; transform: translate(-50%, -50%);
            width: 30px; height: 30px; display: grid; place-items: center;
            border: 2px solid white; border-radius: 50%;
            color: white; background: var(--person-color);
            font: 700 17px sans-serif; line-height: 1; text-shadow: 0 1px 2px #17202a;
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
        .reasoning-selected { grid-column: 1 / -1; line-height: 1.45; }
        .reasoning-selected h4 { margin: 0 0 6px; font: 700 15px sans-serif; }
        .reasoning-selected ul { margin: 0; padding-left: 22px; }
        .reasoning-selected li { padding: 5px 0; overflow-wrap: anywhere; }
        .reasoning-selected .selected-detail { display: flex; align-items: start; gap: 10px; }
        .reasoning-remove { flex: 0 0 auto; margin-left: auto; padding: 0 7px;
            border: 1px solid #b8bbc2; border-radius: 5px; background: transparent;
            color: var(--st-text-color); cursor: pointer; font: 700 18px sans-serif; }
        .reasoning-remove:hover { border-color: #a8273f; color: #a8273f; }
        .reasoning-selected-empty { margin: 0; font: 13px sans-serif; opacity: .8; }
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
            const fieldRevision = JSON.stringify([
                data.boxes, data.fields_by_scope, data.other_scopes, data.plain_fields
            ]);
            // A field click updates Python state, but must not replace the image.
            if (sameIdea && prior.dataset.fieldRevision === fieldRevision
                    && prior.querySelector('img').getAttribute('src') === data.image) return;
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
            wrapper.dataset.fieldRevision = fieldRevision;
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
            const selectedSection = document.createElement('section');
            selectedSection.className = 'reasoning-selected';
            selectedSection.setAttribute('aria-label', 'Selected details');
            const selectedTitle = document.createElement('h4');
            selectedTitle.textContent = 'Selected details';
            const selectedList = document.createElement('ul');
            const emptySelection = document.createElement('p');
            emptySelection.className = 'reasoning-selected-empty';
            emptySelection.textContent = 'Select a field above to add it here. Use × to remove a selected field.';
            selectedSection.append(selectedTitle, selectedList, emptySelection);
            const sync = () => setStateValue('selection', {
                ids: [...selected], scope, revision: data.selection_revision
            });
            const renderSelected = () => {
                wrapper.dataset.selectedIds = JSON.stringify([...selected]);
                for (const [personId, button] of buttons) {
                    button.classList.toggle('has-selection', [...selected].some(id => id.startsWith(personId + '.')));
                }
                selectedList.replaceChildren();
                emptySelection.hidden = selected.size > 0;
                for (const fieldId of selected) {
                    const field = data.fields_by_id[fieldId];
                    const item = document.createElement('li');
                    item.dataset.fieldId = fieldId;
                    const contents = document.createElement('div');
                    contents.className = 'selected-detail';
                    const text = document.createElement('span');
                    text.textContent = field.full_text;
                    const remove = document.createElement('button');
                    remove.type = 'button';
                    remove.className = 'reasoning-remove';
                    remove.textContent = '×';
                    remove.setAttribute('aria-label', 'Remove ' + field.full_text);
                    remove.onclick = () => {
                        selected.delete(fieldId);
                        renderPanel(); renderSelected(); sync();
                    };
                    contents.append(text, remove);
                    item.appendChild(contents);
                    selectedList.appendChild(item);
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
                    row.dataset.fieldId = field.id;
                    row.setAttribute('aria-label', field.full_text);
                    row.setAttribute('aria-pressed', selected.has(field.id) ? 'true' : 'false');
                    row.classList.toggle('selected', selected.has(field.id));
                    const mark = document.createElement('span');
                    mark.className = 'mark';
                    mark.textContent = selected.has(field.id) ? '☑' : '□';
                    const body = document.createElement('span');
                    const description = document.createElement('small');
                    description.textContent = field.text;
                    const label = document.createElement('strong');
                    label.textContent = field.source_label + ':';
                    body.append(label, description);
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
                label.textContent = box.id.replace(/^P#?/, '');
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
            wrapper.append(visual, panel, selectedSection);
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
    """Return the current image menu selection."""
    return st.session_state.dataset_study


def reviewed_person_ids(scene: dict[str, Any]) -> list[str]:
    """Use every person in the curated review order."""
    person_ids = scene.get("review_person_ids", scene.get("person_ids", []))
    return [str(person_id) for person_id in person_ids]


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
    radius = max(16, round(image.width * 0.018))
    label = re.sub(r"^P#?", "", person_id) or person_id
    font_size = round(radius * 1.45)
    font_path = HERE / "assets" / "DejaVuSans-Bold.ttf"
    font = ImageFont.truetype(str(font_path), font_size)
    # Keep two-digit IDs inside the same-sized badge as single-digit IDs.
    while draw.textbbox((0, 0), label, font=font)[2] > radius * 1.55 and font_size > 10:
        font_size -= 1
        font = ImageFont.truetype(str(font_path), font_size)
    ring = max(2, round(image.width * 0.0025))
    # The dark edge remains visible against bright doorways and white clothing.
    draw.ellipse((center_x - radius - ring - 1, center_y - radius - ring - 1,
                  center_x + radius + ring + 1, center_y + radius + ring + 1), fill="#17202a")
    draw.ellipse((center_x - radius - ring, center_y - radius - ring,
                  center_x + radius + ring, center_y + radius + ring), fill="white")
    draw.ellipse((center_x - radius, center_y - radius,
                  center_x + radius, center_y + radius), fill=person_color(person_id))
    bounds = draw.textbbox((0, 0), label, font=font)
    draw.text((center_x - (bounds[2] - bounds[0]) / 2 - bounds[0],
               center_y - (bounds[3] - bounds[1]) / 2 - bounds[1]),
              label, font=font, fill="white", stroke_width=1, stroke_fill="#17202a")


@st.cache_data(max_entries=32)
def numbered_people_image(
    marked_image_path: str,
    person_ids: tuple[str, ...],
    marker_style_version: str = "large-bold-v2",
) -> bytes:
    """Show numbered dots on the original RGB without boxes or external labels."""
    image = _raw_image_for_marked(marked_image_path)
    for person_id in person_ids:
        _draw_person_dot(image, person_id, _person_box(marked_image_path, person_id, image))
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


@st.cache_data(max_entries=32)
def focused_people_image(
    image_path: str,
    person_ids: tuple[str, ...],
    soft_focus: bool = False,
    marker_style_version: str = "large-bold-v2",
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


@st.cache_data(max_entries=32)
def focused_person_image(
    image_path: str, person_id: str, soft_focus: bool = False,
    marker_style_version: str = "large-bold-v2",
) -> bytes:
    """Keep one selected person vivid and mute the rest of the marked scene."""
    return focused_people_image(image_path, (person_id,), soft_focus)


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
        st.session_state.preview_stage = -1 if DESIGNER_MODE else 0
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
    st.session_state.setdefault("preview_stage", -1 if DESIGNER_MODE else st.session_state.questionnaire_stage)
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
    st.session_state.preview_stage = -1 if DESIGNER_MODE else first_stage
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
    if st.session_state.get("active_bundle"):
        pages = [-1, 0, 1, 2, 4, 8, 100, 101, 102, 104, 108]
        current = st.session_state.get("bundle_page", -1)
        st.session_state.bundle_page = pages[min(max(pages.index(current)+offset, 0),len(pages)-1)]
        return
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
            disabled=current_stage == visible_stages[-1],
            on_click=move_preview_stage,
            args=(1,),
            width="stretch",
        )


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
                final_fields[field_name] = limited_text_area(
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
                limited_text_area(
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
                limited_text_input(
                    f"Correct {label_by_field[field_name]}",
                    key=(
                        f"compact_{scene_id}_{person_id}_{when}_{field_name}"
                    ),
                    placeholder="Separate object names with commas.",
                )
            ))
        else:
            final_fields[field_name] = limited_text_area(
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
        "rating_scope": "per_person",
        "weak_field_question_shown": False,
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


@st.cache_data(max_entries=32)
def reasoning_image_data(image_path: str) -> str:
    mime_type = mimetypes.guess_type(image_path)[0] or "image/png"
    encoded = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


@st.cache_data(max_entries=32)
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


def word_count(text: str) -> int:
    """Count space-separated words, including IDs and hyphenated words as one."""
    return len(text.split())


def study_image(image: Any) -> None:
    """Center a single study image at about half the desktop content width."""
    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        st.image(image, width=600)


def limited_text_area(label: str, *, key: str, limit: int = TEXT_WORD_LIMIT, original_text: str | None = None, **kwargs: Any) -> str:
    text = st.text_area(label, key=key, help=f"Maximum {limit} words. The count updates when you leave this box.", **kwargs)
    untouched = original_text is not None and text.strip() == original_text.strip()
    if untouched and word_count(text) > limit:
        st.caption(f"Original suggestion. If you change it, use at most {limit} words.")
    else:
        st.caption(f"{word_count(text)} / {limit} words")
    if word_count(text) > limit and not untouched:
        st.warning(f"Use no more than {limit} words before saving. Your text has not been cut.")
    return text


def limited_text_input(label: str, *, key: str, **kwargs: Any) -> str:
    text = st.text_input(label, key=key, help=f"Maximum {TEXT_WORD_LIMIT} words.", **kwargs)
    st.caption(f"{word_count(text)} / {TEXT_WORD_LIMIT} words")
    if word_count(text) > TEXT_WORD_LIMIT:
        st.warning(f"Use no more than {TEXT_WORD_LIMIT} words before saving. Your text has not been cut.")
    return text


def detail_source_label(field_id: str) -> str:
    scope = "Scene" if field_id.startswith("scene.") else field_id.split(".", 1)[0]
    return f"{scope} · {reasoning_source_label(field_id)}"


def checkbox_option_key(key: str, option: str) -> str:
    return f"{key}_check_{hashlib.sha256(option.encode()).hexdigest()[:12]}"


def update_checkbox_selection(key: str, clicked: str, options: list[str], exclusive: str | None) -> None:
    if st.session_state.get(checkbox_option_key(key, clicked)):
        if clicked == exclusive:
            for option in options:
                if option != exclusive:
                    st.session_state[checkbox_option_key(key, option)] = False
        elif exclusive is not None:
            st.session_state[checkbox_option_key(key, exclusive)] = False
    st.session_state[key] = [option for option in options if st.session_state.get(checkbox_option_key(key, option))]


def checkbox_selection(
    label: str, *, options: list[str], key: str, default: list[str] | None = None,
    format_func: Any = str, exclusive: str | None = None,
) -> list[str]:
    """Show choices in horizontal rows instead of hiding them in a dropdown."""
    initial = [option for option in st.session_state.get(key, default or []) if option in options]
    st.markdown(label)
    st.html("""<style>
        [class*="st-key-checkbox_row_"] [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important; gap: 4px 20px !important;
        }
        [class*="st-key-checkbox_row_"] [data-testid="stColumn"] {
            flex: 0 0 auto !important; width: auto !important; min-width: 0 !important;
        }
        [class*="st-key-checkbox_row_"] [data-testid="stCheckbox"] {
            width: max-content !important;
        }
    </style>""")
    with st.container(key=f"checkbox_row_{key}"):
        for start in range(0, len(options), 7):
            row = options[start:start + 7]
            for column, option in zip(st.columns(len(row)), row):
                option_key = checkbox_option_key(key, option)
                st.session_state.setdefault(option_key, option in initial)
                with column:
                    st.checkbox(format_func(option), key=option_key, on_change=update_checkbox_selection,
                                args=(key, option, options, exclusive))
    selected = [option for option in options if st.session_state.get(checkbox_option_key(key, option))]
    st.session_state[key] = selected
    return selected


def reasoning_picker_fields(sources: dict[str, str]) -> tuple[dict[str, list[dict[str, str]]], dict[str, dict[str, str]]]:
    """Keep every field's complete page-one label and reviewed sentence."""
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
            "source_label": source_text.split(": ", 1)[0], "full_text": source_text,
        }
        fields_by_scope.setdefault(scope, []).append(field)
        fields_by_id[field_id] = field
    return fields_by_scope, fields_by_id


def social_information_too_long(text: str) -> bool:
    return word_count(text) > SOCIAL_INFORMATION_WORD_LIMIT


def social_information_input(label: str, *, key: str) -> str:
    """Keep the full answer while preventing saves above the word limit."""
    return limited_text_area(label, key=key, limit=SOCIAL_INFORMATION_WORD_LIMIT, height=80)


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

    fields_by_scope, fields_by_id = reasoning_picker_fields(sources)

    st.caption("All detail sets are shown below. Review each one, then save this page once.")

    # Keep both the original proposals and the participant's edits.
    for item in groups:
        item.setdefault("proposed_search_phrases", copy.deepcopy(item["search_phrases"]))
        item.setdefault("proposed_review_field_ids", list(dict.fromkeys(
            review_id(fid) for fid in item.get("proposal_field_ids", [])
            if review_id(fid) in sources
        )))

    def render_group(item: dict[str, Any], number: int, *, added: bool = False) -> None:
        group_id = item["group_id"]
        with st.container(border=True, key=f"detail_card_{scene_id}_{group_id}"):
            st.markdown(f"#### {'Added details' if added else 'Details and keywords'} {number}")
            original_ids = item["proposed_review_field_ids"]
            original_phrases = item["proposed_search_phrases"]
            original_text = ", ".join(p["text"].strip() for p in original_phrases if p.get("text", "").strip())
            selected_ids = [fid for fid in item["field_ids"] if fid in sources]
            if not added:
                source_people = tuple(dict.fromkeys(
                    fid.split(".", 1)[0] for fid in original_ids
                    if fid.split(".", 1)[0] in person_ids
                ))
                study_image(focused_people_image(str(marked_image_path), source_people) if source_people else str(raw_image_path))
                if st.session_state.get(f"retrieval_plan_{scene_id}_{group_id}_decision", item.get("decision")) != "Partly":
                    for field_id in original_ids:
                        field = fields_by_id[field_id]
                        st.markdown(f"- **{field['source_label']}:** {field['text']}")
                st.markdown(f"**Keywords:** {original_text or 'No keywords provided.'}")
                decision_key = f"retrieval_plan_{scene_id}_{group_id}_decision"
                stored_decision = item.get("decision")
                st.session_state.setdefault(decision_key, stored_decision if stored_decision in ("Yes", "No", "Partly") else None)
                decision = st.segmented_control(
                    "Do these details and keywords suggest a social norm or social information?",
                    options=("Yes", "No", "Partly"), key=decision_key, default=None, width="stretch",
                )
                item["decision"] = decision or "Unanswered"
            else:
                decision = "Added"
                item["decision"] = decision

            keyword_key = f"retrieval_plan_{scene_id}_{group_id}_keywords"
            st.session_state.setdefault(keyword_key, ", ".join(
                p["text"].strip() for p in item["search_phrases"] if p.get("text", "").strip()
            ))
            if added or decision == "Partly":
                initial_scope = "Scene" if not selected_ids or selected_ids[0].startswith("scene.") else selected_ids[0].split(".", 1)[0]
                result = REASONING_IMAGE_PICKER(
                    data={
                        "image": reasoning_image_data(str(raw_image_path)),
                        "boxes": reasoning_person_boxes(str(marked_image_path), tuple(person_ids)),
                        "other_scopes": ["Scene", *person_ids],
                        "fields_by_scope": fields_by_scope, "fields_by_id": fields_by_id,
                        "selected_ids": selected_ids, "selection_revision": 4,
                        "scope": initial_scope, "plain_fields": True,
                        "idea_key": f"retrieval:{scene_id}:{group_id}",
                    }, key=f"retrieval_plan_picker_{scene_id}_{group_id}",
                )
                selection = result.get("selection")
                if isinstance(selection, dict) and selection.get("revision") == 4:
                    selected_ids = list(dict.fromkeys(fid for fid in selection.get("ids", []) if fid in sources))
                item["field_ids"] = selected_ids
                keyword_text = limited_text_input("Keywords", key=keyword_key, placeholder="Separate keywords with commas.")
                keywords = list(dict.fromkeys(word.strip() for word in keyword_text.split(",") if word.strip()))
                old_by_text = {p.get("text", "").strip().casefold(): p for p in original_phrases}
                item["search_phrases"] = []
                for index, word in enumerate(keywords, 1):
                    prior = old_by_text.get(word.casefold(), {})
                    item["search_phrases"].append({
                        "phrase_id": prior.get("phrase_id", f"{group_id}-K{index}"), "text": word,
                        "source_field_ids": [fid for fid in prior.get("source_field_ids", []) if fid in selected_ids] or selected_ids[:],
                    })
                item["keyword_word_count"] = word_count(keyword_text)
            else:
                item["field_ids"] = original_ids[:]
                item["search_phrases"] = copy.deepcopy(original_phrases)
                item["keyword_word_count"] = 0
            if decision in ("Yes", "Partly", "Added"):
                social_key = f"retrieval_plan_{scene_id}_{group_id}_social_info"
                st.session_state.setdefault(social_key, item.get("social_information", ""))
                item["social_information"] = social_information_input("Briefly state the social information this suggests.", key=social_key)
            else:
                item["social_information"] = ""

    proposed_groups = [item for item in groups if not item["group_id"].startswith("U")]
    for number, item in enumerate(proposed_groups, 1):
        render_group(item, number)

    st.markdown("### Is there anything else you want to add?")
    missing_key = f"retrieval_plan_{scene_id}_missing_group_answer"
    st.session_state.setdefault(missing_key, plan.get("missing_group_answer"))
    missing_answer = st.radio(
        "Is there anything else you want to add?", options=("No", "Yes"),
        index=None, horizontal=True, key=missing_key, label_visibility="collapsed",
    )
    plan["missing_group_answer"] = missing_answer
    if missing_answer == "Yes":
        # Migrate an unfinished addition from the former paged UI.
        if plan.get("draft"):
            draft = plan.pop("draft")
            if not any(g["group_id"] == draft["group_id"] for g in groups):
                groups.append(draft)
                plan["next_added_id"] = max(plan["next_added_id"], int(draft["group_id"][1:]) + 1)
        if not any(g["group_id"].startswith("U") for g in groups):
            groups.append({
                "group_id": f"U{plan['next_added_id']}", "proposal_field_ids": [],
                "proposed_review_field_ids": [], "proposed_search_phrases": [],
                "field_ids": [], "search_phrases": [], "social_information": "", "decision": "Added",
            })
            plan["next_added_id"] += 1
        additions = [item for item in groups if item["group_id"].startswith("U")]
        for number, item in enumerate(additions, 1):
            item.setdefault("proposed_review_field_ids", [])
            item.setdefault("proposed_search_phrases", [])
            render_group(item, number, added=True)
        if st.button("Add another answer", key=f"retrieval_plan_{scene_id}_add_another"):
            groups.append({
                "group_id": f"U{plan['next_added_id']}", "proposal_field_ids": [],
                "proposed_review_field_ids": [], "proposed_search_phrases": [],
                "field_ids": [], "search_phrases": [], "social_information": "", "decision": "Added",
            })
            plan["next_added_id"] += 1
            st.rerun()
    active_groups = [g for g in groups if missing_answer == "Yes" or not g["group_id"].startswith("U")]
    answer = {
        "answer_format": "retrieval_plan_review_v5_all_cards",
        "proposal_fingerprint": fingerprint, "missing_group_answer": missing_answer,
        "groups": [{
            "group_id": item["group_id"], "decision": item.get("decision", "Unanswered"),
            "proposal_field_ids": item["proposal_field_ids"], "field_ids": item["field_ids"],
            "search_phrases": item["search_phrases"], "social_information": item.get("social_information", ""),
        } for item in active_groups],
    }
    attention_answer = st.radio(
        "Attention check: Please select No.", options=("Yes", "No", "Not sure"),
        index=None, horizontal=True, key=f"retrieval_plan_{scene_id}_attention",
    )
    if not st.button("Save and continue", type="primary", key=f"retrieval_plan_{scene_id}_attention_save"):
        return False
    if not accept_attention_check("page_2", attention_answer, "No"):
        return False
    if any(social_information_too_long(g.get("social_information", "")) or g.get("keyword_word_count", 0) > TEXT_WORD_LIMIT for g in active_groups):
        st.warning("Shorten each written answer to 25 words before saving.")
        return False
    if not DESIGNER_MODE:
        if missing_answer is None:
            st.warning("Answer whether anything else is missing before continuing.")
            return False
        for number, item in enumerate(active_groups, 1):
            if item.get("decision") not in ("Yes", "No", "Partly", "Added"):
                st.warning(f"Review detail set {number} before continuing.")
                return False
            if item["decision"] in ("Yes", "Partly", "Added") and not item.get("social_information", "").strip():
                st.warning(f"Write the social information for detail set {number}.")
                return False
            if item["decision"] in ("Partly", "Added") and (not item["field_ids"] or not item["search_phrases"]):
                st.warning(f"Select details and keywords for detail set {number}.")
                return False
    st.session_state.answers["retrieval_plan_review"] = answer
    st.session_state.answers["retrieval_plan_attention_check"] = {
        "instruction": "Please select No.", "selected": attention_answer,
        "passed": attention_answer == "No" or DESIGNER_MODE,
    }
    if not persist_progress("page_2_all_details"):
        return False
    st.session_state[f"retrieval_plan_saved_{scene_id}"] = hashlib.sha256(json.dumps(answer, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    st.session_state.questionnaire_stage = 2
    st.session_state.sync_preview_stage = True
    st.rerun()
    return False


@st.fragment
def render_person_overall_rating(scene_id: str, person_id: str) -> int | None:
    """Update only the score, without rebuilding tabs or reloading person images."""
    st.markdown(f"#### Overall review for {person_id}")
    return st.segmented_control(
        f"How accurate are the suggestions for {person_id} overall?",
        options=(1, 2, 3, 4, 5), default=None,
        key=f"compact_{scene_id}_{person_id}_quality_rating", width="stretch",
    )


def person_edits_too_long(
    scene_id: str, person_id: str, current: list[str], next_fields: list[str],
    groups: list[dict[str, Any]],
) -> bool:
    keys = [f"compact_{scene_id}_{person_id}_{when}_{field}"
            for when, fields in (("current", current), ("next", next_fields))
            for field in fields]
    if "social_group" in current:
        keys.extend(f"compact_{scene_id}_{group['group_id']}_description" for group in groups)
    return any(word_count(str(st.session_state.get(key, ""))) > TEXT_WORD_LIMIT for key in keys)


def render_compact_scene_review(
    study: dict[str, Any], scene_id: str
) -> None:
    """Show one low-effort review page before the current detailed pages."""
    scene = study["scenes"][scene_id]
    proposal_scene_id = scene.get("scene_state_id", scene_id)
    proposals = study.get("vlm_proposals", {}).get(proposal_scene_id, {})
    person_ids = reviewed_person_ids(scene)
    groups = compact_group_proposals(study, scene_id)
    raw_image_path = ASSET_ROOT / scene["raw_image"]
    marked_image_path = ASSET_ROOT / scene["image"]
    initialise_compact_review_fields(study, scene_id)

    st.subheader(f"1. {COMPACT_REVIEW_TITLE}")
    if not render_robot_attitude_gate():
        return
    st.markdown("### Scene review")
    st.write(
        "Read the suggestions. Edit only information that is wrong or missing."
    )
    st.write(
        "This image shows what the robot sees. Imagine the robot at the "
        "bottom center of the image, facing forward."
    )

    study_image(numbered_people_image(str(marked_image_path), tuple(person_ids)))
    _, _, robot_task = build_retrieval_context(study, scene_id)
    st.html(
        "<p>Current robot task: "
        f"<strong style='color: #c62828; font-weight: 800;'>"
        f"{html.escape(robot_task)}</strong></p>"
    )
    scene_description = limited_text_area(
        "What kind of place is this?",
        key=f"compact_{scene_id}_scene_description",
        height=68,
        original_text=str(scene.get("spatial_setting", "")),
    )
    scene_condition = limited_text_area(
        "What is happening in the whole scene?",
        key=f"compact_{scene_id}_scene_condition",
        height=140,
        original_text=str(scene.get("whole_scene_description", scene.get("target_condition", ""))),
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
        people_scroll_slot = st.empty()
        if st.session_state.pop(f"scroll_people_{scene_id}", False):
            with people_scroll_slot:
                st.html("<script>requestAnimationFrame(()=>document.getElementById('people-review')?.scrollIntoView({block:'start',behavior:'instant'}));</script>", unsafe_allow_javascript=True)
        tab_key = f"compact_people_review_tabs_{scene_id}"
        pending_tab = st.session_state.pop(f"next_person_tab_{scene_id}", None)
        tab_revision_key = f"{tab_key}_revision"
        if pending_tab in person_ids:
            st.session_state[tab_revision_key] = int(st.session_state.get(tab_revision_key, 0)) + 1
            st.session_state[tab_key] = pending_tab
        tab_widget_key = f"{tab_key}_v{st.session_state.get(tab_revision_key, 0)}"
        completed_people = st.session_state.answers.setdefault("reviewed_person_ids", [])
        person_tabs = st.tabs(
            person_ids, key=tab_widget_key, on_change="rerun",
            default=st.session_state.get(tab_key, person_ids[0] if person_ids else None),
        ) if person_ids else []
        if person_ids:
            st.session_state[tab_key] = st.session_state[tab_widget_key]
        compact_person_answers: dict[str, dict[str, Any]] = {}
        for person_id, person_tab in zip(person_ids, person_tabs):
            with person_tab:
                study_image(focused_person_image(str(marked_image_path), person_id))
                st.caption(f"Person {person_ids.index(person_id) + 1} of {len(person_ids)}")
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
                person_rating = render_person_overall_rating(scene_id, person_id)
                compact_person_answers[person_id]["overall_quality_rating"] = person_rating
                person_index = person_ids.index(person_id)
                if person_index < len(person_ids) - 1:
                    if st.button("Next person", type="primary", key=f"next_person_{scene_id}_{person_id}"):
                        missing = [name for state in (current_fields, next_fields)
                                   for name, value in state.items() if not value and name != "salient_objects"]
                        if person_rating is None and not DESIGNER_MODE:
                            st.warning(f"Give an overall score for {person_id} before continuing.")
                        elif person_edits_too_long(scene_id, person_id, changed_current_fields, changed_next_fields, groups):
                            st.warning("Shorten each correction to 25 words before continuing.")
                        elif missing and not DESIGNER_MODE:
                            st.warning("Complete this person's corrections before continuing. Write Cannot tell if needed.")
                        else:
                            newly_completed = person_id not in completed_people
                            if newly_completed:
                                completed_people.append(person_id)
                            st.session_state.answers.setdefault("person_review_steps", {})[person_id] = compact_person_answers[person_id]
                            if persist_progress(f"page_1_person_{person_id}"):
                                st.session_state[f"next_person_tab_{scene_id}"] = person_ids[person_index + 1]
                                st.session_state[f"scroll_people_{scene_id}"] = True
                                st.rerun()
                            elif newly_completed:
                                completed_people.remove(person_id)

    at_last_person = not person_ids or st.session_state.get(tab_key) == person_ids[-1]
    earlier_people_done = all(pid in completed_people for pid in person_ids[:-1])
    can_finish_people = at_last_person and earlier_people_done
    if at_last_person and not earlier_people_done:
        st.info("Review and save every earlier person with Next person before continuing to page 2.")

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

    if not can_finish_people:
        return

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
        quality_rating=None,
        weak_fields=[],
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

    if st.button("Save and continue", type="primary", key=f"finish_people_{scene_id}"):
        if not DESIGNER_MODE and (not scene_description.strip() or not scene_condition.strip()):
            st.warning("Answer both scene questions before continuing.")
            return
        if not DESIGNER_MODE and any(person["overall_quality_rating"] is None for person in compact_person_answers.values()):
            st.warning("Give an overall score for every person before continuing.")
            return
        if any(person_edits_too_long(scene_id, pid, item["changed_fields"]["current"], item["changed_fields"]["possible_next"], groups)
               for pid, item in compact_person_answers.items()):
            st.warning("Shorten each correction to 25 words before continuing.")
            return
        original_scene = {
            "description": str(scene.get("spatial_setting", "")).strip(),
            "condition": str(scene.get("whole_scene_description", scene.get("target_condition", ""))).strip(),
        }
        if any(word_count(text) > TEXT_WORD_LIMIT and text.strip() != original_scene[name]
               for name, text in (("description", scene_description), ("condition", scene_condition))):
            st.warning("Shorten each scene answer you changed to 25 words before continuing.")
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
        st.session_state.answers["reviewed_person_ids"] = list(person_ids)
        st.session_state.answers["compact_scene_review_confirmed"] = True
        st.session_state.answers[
            "compact_scene_review_fingerprint"
        ] = current_review_fingerprint
        sync_compact_review_to_retrieval(study, scene_id, current_review)
        if not persist_progress("page_1_review"):
            return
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
        if not persist_progress("page_3_space"):
            return False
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
    st.markdown(
        '<p style="color:#6b7280;font-size:.85rem;font-weight:700">'
        'You can drag to rotate the view and scroll to zoom. '
        'Use the view to check people’s positions and the space shown by your ratings.</p>',
        unsafe_allow_html=True,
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
    scene_markup, _ = proxemic_scene_html(
        person_ids, displayed_scores, tuple(person_color(pid) for pid in person_ids), raw_image_path,
        reference_image=numbered_people_image(str(marked_image_path), tuple(person_ids)),
    )
    st.iframe(scene_markup, height="content")
    return render_proxemic_score_controls(
        scene_id, person_ids, reasoning_fingerprint
    )


def render_user_answer(study: dict[str, Any], scene_id: str) -> None:
    """Collect linked independent reasoning before system suggestions appear."""
    scene = study["scenes"][scene_id]
    person_ids = reviewed_person_ids(scene)
    marked_image_path = ASSET_ROOT / scene["image"]
    raw_image_path = ASSET_ROOT / scene["raw_image"]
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
    marked_image_path = ASSET_ROOT / scene["image"]
    raw_image_path = ASSET_ROOT / scene["raw_image"]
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

    ratings_saved = render_proxemic_annotation(
        scene_id, person_ids, reasoning_fingerprint,
        marked_image_path, raw_image_path,
    )
    if not ratings_saved and not DESIGNER_MODE:
        return
    st.markdown("### What should the robot do next?")
    combination_options = [link["idea_id"] for link in reasoning_links]
    combination_labels = {
        link["idea_id"]: f"Answer {number}"
        for number, link in enumerate(reasoning_links, 1)
    }
    with st.container(border=True):
        st.markdown("**Your previous answer:**")
        st.caption("These are the details you reviewed and the social information you wrote. Select the answers that support each action below.")
        if not reasoning_links:
            st.caption("No social norms were saved on the previous page. You can still give your own answer below.")
        for link in reasoning_links:
            st.markdown(f"**{combination_labels[link['idea_id']]}: {link['social_norm']}**")
            for detail in link["selected_details"]:
                sentence = detail["text"].strip()
                if sentence:
                    st.markdown(f"- {sentence}")
    st.markdown(f"**Current robot task:** {robot_task}")
    saved_instruction = st.session_state.answers.get(
        "independent_instruction", {}
    )
    if not isinstance(saved_instruction, dict):
        saved_instruction = {"motion": str(saved_instruction)}

    no_support_option = "__none_of_them_above__"

    def supporting_combinations(answer_key: str) -> tuple[list[str], bool]:
        widget_key = f"instruction_{scene_id}_{answer_key}"
        default = [
            group_id for group_id in saved_instruction.get(answer_key, [])
            if group_id in combination_labels
        ]
        if saved_instruction.get(f"{answer_key}_none_of_them_above"):
            default = [no_support_option]
        selected = checkbox_selection(
            "Which of your saved answers support this action?",
            options=[*combination_options, no_support_option],
            default=default,
            format_func=lambda group_id: (
                "None of them above" if group_id == no_support_option
                else combination_labels[group_id]
            ),
            key=widget_key,
            exclusive=no_support_option,
        )
        return (
            [group_id for group_id in selected if group_id != no_support_option],
            no_support_option in selected,
        )

    motion_question = "Considering its next movement, what should the robot do to complete its task?"
    st.markdown(f"**{motion_question}**")
    motion = limited_text_area(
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
    communication = ""
    communication_supporting_combinations: list[str] = []
    communication_no_support = False
    if communication_needed == "Yes":
        saved_communication_people = saved_instruction.get("communication_people")
        if not isinstance(saved_communication_people, list):
            saved_communication_people = [
                item.strip()
                for item in str(saved_instruction.get("communication_recipient", "")).split(",")
            ]
        communication_people = checkbox_selection(
            "Who should the robot address?",
            options=person_ids,
            default=[
                person_id for person_id in saved_communication_people
                if person_id in person_ids
            ],
            key=f"instruction_{scene_id}_communication_people",
        )
        communication = limited_text_area(
            "What should the robot say or signal?",
            value=str(saved_instruction.get("communication", "")),
            height=75,
            key=f"instruction_{scene_id}_communication",
        )
        communication_supporting_combinations, communication_no_support = supporting_combinations(
            "communication_supporting_combinations"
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
    coordination = ""
    coordination_supporting_combinations: list[str] = []
    coordination_no_support = False
    if coordination_needed == "Yes":
        coordination_people = checkbox_selection(
            "Who should the robot coordinate with?",
            options=person_ids,
            default=[
                person_id for person_id in saved_coordination_people
                if person_id in person_ids
            ],
            key=f"instruction_{scene_id}_coordination_people",
        )
        coordination = limited_text_area(
            "What should the robot do to coordinate with them?",
            value=str(saved_instruction.get("coordination", "")),
            height=75,
            key=f"instruction_{scene_id}_coordination",
        )
        coordination_supporting_combinations, coordination_no_support = supporting_combinations(
            "coordination_supporting_combinations"
        )

    if st.button("Save your instruction", type="primary"):
        if any(word_count(text) > TEXT_WORD_LIMIT for text in (motion, communication, coordination)):
            st.warning("Shorten every written answer to 25 words before saving.")
            return
        if not DESIGNER_MODE and not motion.strip():
            st.warning("Write the robot's next move before continuing.")
            return
        if not DESIGNER_MODE and not (motion_supporting_combinations or motion_no_support):
            st.warning("Select a saved answer or None of them above for the next move.")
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
                or not (communication_supporting_combinations or communication_no_support)
            )
        ):
            st.warning("Select who the robot should address, write what it should say or signal, and select supporting answers.")
            return
        if (
            not DESIGNER_MODE
            and coordination_needed == "Yes"
            and (not coordination_people or not coordination.strip()
                 or not (coordination_supporting_combinations or coordination_no_support))
        ):
            st.warning("Select who the robot should coordinate with, write how, and select supporting answers.")
            return
        instruction_answer = {
            "motion": motion.strip(),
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
            "coordination_supporting_combinations": (
                coordination_supporting_combinations
                if coordination_needed == "Yes" else []
            ),
            "coordination_supporting_combinations_none_of_them_above": (
                coordination_no_support if coordination_needed == "Yes" else False
            ),
            "answer_format": "user_answer_instruction_v6_support_without_explanations",
            "separate_explanation_questions_shown": False,
        }
        st.session_state.answers["independent_instruction"] = instruction_answer
        if not persist_progress("page_3_action"):
            return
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


def format_group_members(groups: list[dict[str, Any]]) -> str:
    """Format group membership as short editable text."""
    formatted: list[str] = []
    for group in groups:
        members = [str(value) for value in group.get("member_ids", [])]
        if len(members) >= 2:
            formatted.append("(" + ", ".join(members) + ")")
    return ", ".join(formatted)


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


def render_prepared_claim_review(
    study: dict[str, Any], scene_id: str,
) -> None:
    try:
        knowledge, instruction_result, source = load_offline_reviews(
            st.session_state.get("active_group", ""),
            scene_id,
            str(study["scenes"][scene_id].get("image_sha256", "")),
            str(study["scenes"][scene_id].get("offline_review_path", "")),
        )
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Offline claims are unavailable: {exc}")
        return
    scene = study["scenes"][scene_id]
    cards = knowledge["answer"]["knowledge_items"]
    st.subheader("4. Claims and instructions")
    study_image(numbered_people_image(str(ASSET_ROOT / scene["image"]), tuple(reviewed_person_ids(scene))))
    st.markdown("### Review the claims")
    reviews: list[dict[str, Any]] = []
    with st.container():
        for index, card in enumerate(cards, 1):
            with st.container(border=True):
                st.markdown(f"**Claim {index}: {card['text']}**")
                left, right = st.columns(2)
                with left:
                    reasonable = st.segmented_control(
                        "How reasonable is this claim?",
                        options=[1, 2, 3, 4, 5], default=None,
                        key=f"prepared_knowledge_{index}_reasonable",
                        width="stretch",
                    )
                with right:
                    relevant = st.segmented_control(
                        "How relevant is it to this image?",
                        options=[1, 2, 3, 4, 5], default=None,
                        key=f"prepared_knowledge_{index}_relevant",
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
        attention_answer = st.radio(
            "Attention check: Please select Yes.",
            options=("Yes", "No", "Not sure"), index=None, horizontal=True,
            key=f"claims_{scene_id}_attention",
        )
    st.markdown("### Review the possible robot actions")
    _, _, robot_task = build_retrieval_context(study, scene_id)
    st.markdown(f"**Current robot task:** {robot_task}")
    st.caption("Use Claim 1 to Claim 6 above when selecting support for each action.")
    action_reviews = render_prepared_action_fields(cards, instruction_result["answer"]["instructions"])
    submitted = st.button("Save and continue", type="primary", key="save_claims_and_instructions")
    if not submitted:
        return
    if not accept_attention_check("page_4", attention_answer, "Yes"):
        return
    if not DESIGNER_MODE and any(
        row["reasonableness"] is None or row["relevance"] is None
        for row in reviews
    ):
        st.warning("Give both scores for every claim.")
        return
    if not valid_prepared_action_reviews(action_reviews):
        return
    st.session_state.answers["claim_review"] = {
        "knowledge_items": reviews,
        "knowledge_coverage_percent": coverage,
        "missing_knowledge_question_shown": False,
        "offline_source": source,
        "model_profile": knowledge.get("model", ""),
    }
    st.session_state.answers.setdefault("first_thought", {
        "scene_review": copy.deepcopy(st.session_state.answers.get("compact_scene_review", {})),
        "reasoning": copy.deepcopy(st.session_state.answers.get("independent_reasoning", {})),
        "instruction": copy.deepcopy(st.session_state.answers.get("independent_instruction", {})),
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    st.session_state.answers["candidate_instruction_reviews"] = action_reviews
    st.session_state.answers["instruction_review_source"] = {
        "offline_source": source, "model": instruction_result.get("model", ""),
    }
    if not persist_progress("page_4_claims_and_instructions"):
        return
    st.session_state.questionnaire_stage = 8
    st.session_state.sync_preview_stage = True
    st.rerun()


def render_new_knowledge_review(study: dict[str, Any], scene_id: str) -> None:
    render_prepared_claim_review(study, scene_id)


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


def normalize_claim_support_selection(key: str) -> None:
    selected = st.session_state.get(key, [])
    if "None of the above" in selected and len(selected) > 1:
        st.session_state[key] = ["None of the above"] if selected[-1] == "None of the above" else [value for value in selected if value != "None of the above"]


def render_prepared_action_fields(
    cards: list[dict[str, Any]], actions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    labels = {
        f"K{index}": f"Claim {index}"
        for index, card in enumerate(cards, 1)
    }
    reviews: list[dict[str, Any]] = []
    for index, action in enumerate(actions, 1):
        with st.container(border=True):
            st.markdown(f"**{action['type'].capitalize()}: {action['instruction']}**")
            claimed_cards = list(action.get("supporting_claim_ids", []))
            left, right = st.columns(2)
            with left:
                score = st.segmented_control(
                    "How reasonable is this action?",
                    options=[1, 2, 3, 4, 5], default=None,
                    key=f"prepared_action_{index}_reasonable", width="stretch",
                )
            with right:
                selected_labels = st.multiselect(
                    "Which claims support this action?",
                    options=[*labels.values(), "None of the above"],
                    key=f"prepared_action_{index}_support",
                    on_change=normalize_claim_support_selection,
                    args=(f"prepared_action_{index}_support",),
                )
            selected_card_ids = [
                card_id for card_id, label in labels.items()
                if label in selected_labels
            ]
            no_support = "None of the above" in selected_labels
            reason = ""
            if score in (1, 2) or no_support:
                reason = limited_text_area(
                    "Briefly explain your rating or why no claim supports it.",
                    key=f"prepared_action_{index}_reason", height=80,
                ).strip()
            reviews.append({
                "instruction_id": f"I{index}",
                "instruction_type": action["type"],
                "text": action["instruction"],
                "model_reason": action["why"],
                "model_knowledge_ids": action["knowledge_ids"],
                "model_field_ids": action["field_ids"],
                "model_cited_card_ids": claimed_cards,
                "model_supporting_claim_ids": list(action.get("supporting_claim_ids", [])),
                "model_conflicting_claim_ids": list(action.get("conflicting_claim_ids", [])),
                "participant_score": score,
                "participant_supporting_card_ids": selected_card_ids,
                "participant_supports_none": no_support,
                "participant_reason": reason,
            })
    return reviews


def valid_prepared_action_reviews(reviews: list[dict[str, Any]]) -> bool:
    if any(word_count(review["participant_reason"]) > TEXT_WORD_LIMIT for review in reviews):
        st.warning("Shorten each explanation to 25 words before continuing.")
        return False
    if not DESIGNER_MODE:
        for index, review in enumerate(reviews, 1):
            if review["participant_score"] is None:
                st.warning(f"Rate action {index} before continuing.")
                return False
            if not review["participant_supporting_card_ids"] and not review["participant_supports_none"]:
                st.warning(f"Select supporting claims for action {index}.")
                return False
            if review["participant_supporting_card_ids"] and review["participant_supports_none"]:
                st.warning(f"For action {index}, select claims or None of the above.")
                return False
            if (review["participant_score"] in (1, 2) or review["participant_supports_none"]) and not review["participant_reason"]:
                st.warning(f"Briefly explain your answer for action {index}.")
                return False
    return True


def render_instruction_review(study: dict[str, Any], scene_id: str) -> None:
    # Compatibility for a session opened before pages 4 and 5 were merged.
    render_prepared_claim_review(study, scene_id)


def progress_record(payload: dict[str, Any], status: str, checkpoint: str) -> dict[str, Any]:
    """Freeze a revision so a lost reply can retry exactly the same write."""
    st.session_state.setdefault("pending_response_id", uuid4().hex)
    payload = copy.deepcopy(payload)
    bundle_id = st.session_state.get("active_bundle", "")
    if bundle_id:
        payload.update(bundle_metadata(bundle_id, st.session_state.get("bundle_round", 0),
                                       copy.deepcopy(st.session_state.get("bundle_completed", []))))
    payload.update({
        "response_id": st.session_state.pending_response_id,
        "started_at_utc": st.session_state.consent_record["recorded_at_utc"],
        "status": status, "checkpoint": checkpoint,
    })
    if st.session_state.get("prolific_pid"):
        payload["prolific_pid"] = st.session_state.prolific_pid
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if st.session_state.get("progress_fingerprint") != fingerprint:
        st.session_state.progress_revision = int(st.session_state.get("progress_revision", 0)) + 1
        payload.update({"revision": st.session_state.progress_revision,
                        "updated_at_utc": datetime.now(timezone.utc).isoformat()})
        if status == "completed":
            payload["submitted_at_utc"] = payload["updated_at_utc"]
        st.session_state.progress_fingerprint = fingerprint
        st.session_state.pending_storage_record = payload
    return copy.deepcopy(st.session_state.pending_storage_record)


def persist_progress(checkpoint: str, status: str = "in_progress") -> bool:
    """Save an explicit submission in the consenting response's independent table."""
    if DESIGNER_MODE:
        return True
    if not st.session_state.get("consent_record", {}).get("agreed"):
        return True
    if storage_backend() != "supabase" or not storage_is_ready():
        st.error("The secure response store is not ready. Please try again later.")
        return False
    study = load_study()
    payload = {
        "schema_version": "release-218-v2",
        "group_id": study["group_id"],
        "release_manifest_sha256": study["manifest_sha256"],
        "dataset_revision": study.get("dataset_revision", ""),
        "release_entry": study["release_entry"], "image_id": st.session_state.scene_id,
        "image_group": st.session_state.get("active_group", ""),
        "consent": st.session_state.consent_record,
        "robot_attitude": st.session_state.get("robot_attitude", ""),
        "answers": st.session_state.answers,
        "field_group_review": st.session_state.get(f"retrieval_plan_{st.session_state.scene_id}", {}),
    }
    record = progress_record(payload, status, checkpoint)
    try:
        save_progress(record, response_id=record["response_id"], status=status)
    except ResponseStorageError:
        st.session_state.unsaved_progress = True
        st.error("Your answers are still here, but the database did not confirm this save. Please submit again.")
        return False
    st.session_state.unsaved_progress = False
    st.session_state.last_saved_status = status
    return True


def accept_attention_check(check_id: str, selected: str | None, expected: str) -> bool:
    """Judge a check only on Save. Designer previews never exclude the viewer."""
    if not DESIGNER_MODE:
        if selected is None:
            st.warning("Answer the attention check before continuing.")
            return False
        if selected != expected:
            st.session_state.answers.setdefault("attention_checks", {})[check_id] = {
                "instruction": f"Please select {expected}.", "selected": selected,
                "passed": False, "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            persist_progress(check_id, "attention_failed")
            st.session_state.attention_failed = True
            st.session_state.terminal_exit = "attention_failed"
            st.query_params["exit"] = "attention_failed"
            st.rerun(scope="app")
            return False
    st.session_state.answers.setdefault("attention_checks", {})[check_id] = {
        "instruction": f"Please select {expected}.",
        "selected": selected,
        "passed": selected == expected,
        "designer_preview": DESIGNER_MODE,
        "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return True


def finish_questionnaire(study: dict[str, Any], scene_id: str) -> None:
    """Save the complete response only after the image comparisons."""
    bundle_id = st.session_state.get("active_bundle", "")
    first_round = bool(bundle_id and st.session_state.get("bundle_round", 0) == 0)
    payload = {}
    if not DESIGNER_MODE and not st.session_state.get("preview_only", False):
        scene = study["scenes"][scene_id]
        claims, actions, _ = load_offline_reviews(
            st.session_state.active_group, scene_id, scene["image_sha256"], scene["offline_review_path"]
        )
        payload = {
            "schema_version": "release-218-v2",
            "group_id": study["group_id"],
            "release_manifest_sha256": study["manifest_sha256"],
            "dataset_revision": study.get("dataset_revision", ""),
            "release_entry": study["release_entry"],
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
            "prepared_materials": {
                "claims": claims["answer"], "instructions": actions["answer"],
                "knowledge_originals": claims["knowledge_sources"],
                "additional_knowledge_originals": actions.get("additional_knowledge_sources", []),
                "cited_scene_fields": claims["cited_scene_fields"],
                "claims_source": claims["source"], "instructions_source": actions["source"],
                "claims_sha256": hashlib.sha256(Path(scene["offline_review_path"]).with_name(f"{scene_id}.knowledge_claims.json").read_bytes()).hexdigest(),
                "instructions_sha256": hashlib.sha256(Path(scene["offline_review_path"]).with_name(f"{scene_id}.knowledge_instructions.json").read_bytes()).hexdigest(),
            },
        }
        payload = st.session_state.get("pending_final_record") or progress_record(
            payload, "in_progress" if first_round else "completed",
            "bundle_round_1_complete" if first_round else "page_6_finish")
        st.session_state.pending_final_record = payload
        try:
            stored = (save_progress(payload, response_id=st.session_state.pending_response_id, status="in_progress")
                      if first_round else save_response(payload, response_id=st.session_state.pending_response_id))
        except ResponseStorageError:
            st.rerun()
        st.session_state.pending_response_id = stored.response_id
        st.session_state.saved_response_id = stored.response_id
        st.session_state.saved_response_backend = stored.backend
        st.session_state.saved_response_json = stored.json_text
    if first_round:
        archived = {"round_number": 1, "group_id": study["group_id"], "image_id": scene_id,
                    "answers": copy.deepcopy(st.session_state.answers)} if DESIGNER_MODE else {
                        k: copy.deepcopy(v) for k, v in payload.items()
                        if k not in {"completed_rounds", "response_id", "prolific_pid"}}
        st.session_state.bundle_completed = [archived]
        st.session_state.bundle_round = 1
        st.session_state.pop("pending_final_record", None)
        st.session_state.pending_bundle_page = 100
        st.rerun()
    st.session_state.questionnaire_stage = len(STAGES) + 1
    # A terminal route must bypass the designer page selector and all question widgets.
    outcome = "preview_complete" if DESIGNER_MODE or st.session_state.get("preview_only", False) else "completed"
    st.session_state.terminal_exit = outcome
    st.query_params["exit"] = outcome
    st.rerun()


def render_counterfactual_scene_review(
    study: dict[str, Any], scene_id: str,
) -> None:
    """Compare the selected image with every available image in its group."""
    st.subheader("5. Compare related images")
    finish_label = "Save and continue to image 2" if st.session_state.get("active_bundle") and st.session_state.get("bundle_round", 0)==0 else "Save and finish"
    if not DESIGNER_MODE and st.session_state.get("pending_final_record"):
        st.error("The database did not confirm your final submission. Your submitted answers are locked. Click Save and finish to retry the same submission.")
        if st.button(finish_label, type="primary"):
            finish_questionnaire(study, scene_id)
        return
    main_scene = study["scenes"][scene_id]
    comparison_scenes = study["scenes"]
    def robot_task(scene: dict[str, Any]) -> str:
        return str(scene.get("robot_task", "")).strip()

    other_ids = list(study["comparison_ids"])
    # Author-selected manifest order is final. Never consult allocation history.
    assignment = {
        "group_id": study["group_id"], "main_id": scene_id,
        "selected_ids": other_ids, "method": "release_manifest_fixed_order",
        "manifest_sha256": study["manifest_sha256"],
    }
    st.session_state.answers["comparison_assignment"] = copy.deepcopy(assignment)
    if not other_ids:
        st.info("There are no other images in this group to compare.")
        if st.button("Finish questionnaire", type="primary"):
            finish_questionnaire(study, scene_id)
        return

    reviewed_main_text = str(
        st.session_state.answers.get("compact_scene_review", {})
        .get("scene", {}).get("reviewed_condition", "")
    ).strip() or str(main_scene.get("whole_scene_description", "")).strip()
    saved_reviews = st.session_state.answers.setdefault("counterfactual_scene_reviews", {})
    st.write(f"All {len(other_ids)} reviews are on this page. You can edit each description. Keep each of the three short answers to 25 words or fewer. You may answer No change.")
    study_image(numbered_people_image(str(ASSET_ROOT / main_scene["raw_image"]), tuple(reviewed_person_ids(main_scene))))
    st.markdown(f"**Original robot task:** {robot_task(main_scene)}")
    st.caption("Use the original image above as your reference for every card.")
    pending_reviews: dict[str, dict[str, Any]] = {}
    attention_answer = None
    for index, other_id in enumerate(other_ids):
        other_scene = comparison_scenes[other_id]
        saved = saved_reviews.get(other_id, {})
        task_only = other_scene.get("condition_type") == "robot_task"
        description = description_from_scene(other_scene)
        proposed_text = description["text"]
        prefix = f"comparison_{study['group_id']}_{scene_id}_{other_id}"
        with st.container(border=True, key=f"{prefix}_card"):
            st.markdown(f"### Review {index + 1} of {len(other_ids)}")
            if task_only:
                st.write("Same image, different robot task.")
                st.markdown(f"**Original robot task:** {robot_task(main_scene)}")
                st.markdown(f"**New robot task:** {robot_task(other_scene)}")
            else:
                study_image(numbered_people_image(str(ASSET_ROOT / other_scene["raw_image"]), tuple(reviewed_person_ids(other_scene))))
            revised_text = st.text_area(
                "Review the description and edit it if needed.",
                value=str((saved.get("description") or {}).get("edited", proposed_text)),
                key=f"{prefix}_description", height=180,
            )
            difference_column, social_column, action_column = st.columns(3, gap="medium")
            with difference_column:
                difference = limited_text_area(
                    "What changed most?",
                    value=str(saved.get("most_obvious_difference", "")),
                    key=f"{prefix}_difference", height=68,
                )
            with social_column:
                social_change = limited_text_area(
                    "What social norm or information changes?",
                    value=str(saved.get("social_change", "")),
                    key=f"{prefix}_social_change", height=68,
                )
            previous_action = saved.get("robot_action") or " ".join(
                str(saved.get(name, "")).strip()
                for name in ("movement", "communication", "coordination")
                if str(saved.get(name, "")).strip()
            )
            with action_column:
                action = limited_text_area(
                    "What should the robot do, say, or coordinate?",
                    value=str(previous_action), key=f"{prefix}_robot_action",
                    height=68,
                )
            pending_reviews[other_id] = {
                "answer_format": "manifest_pp_comparison_v3",
                "description": edited_description(description, revised_text),
                "comparison_type": "robot_task" if task_only else "image",
                "main_image_id": scene_id, "other_image_id": other_id,
                "main_image_sha256": main_scene.get("image_sha256", ""),
                "other_image_sha256": other_scene.get("image_sha256", ""),
                "reviewed_main_description": reviewed_main_text,
                "main_robot_task": robot_task(main_scene),
                "other_robot_task": robot_task(other_scene),
                "proposed_other_description": proposed_text,
                "description_reviewed": True,
                "most_obvious_difference": difference.strip(),
                "social_change": social_change.strip(),
                "robot_action": action.strip(),
            }
            if index == 1:
                attention_answer = st.radio(
                    "Attention check: Please select Not sure.",
                    options=("Yes", "No", "Not sure"), index=None, horizontal=True,
                    key=f"{prefix}_attention",
                )
    if not st.button(finish_label, type="primary", key=f"comparison_finish_{study['group_id']}_{scene_id}"):
        return
    if len(other_ids) >= 2 and not accept_attention_check(
        "page_5_comparison_2", attention_answer, "Not sure"
    ):
        return
    for number, record in enumerate(pending_reviews.values(), 1):
        texts = [record[name] for name in ("most_obvious_difference", "social_change", "robot_action")]
        if any(word_count(text) > TEXT_WORD_LIMIT for text in texts):
            st.warning(f"Review {number}: shorten each answer to 25 words before submitting.")
            return
        if not DESIGNER_MODE and not all(texts):
            st.warning(f"Review {number}: answer all three questions. Write No change if appropriate.")
            return
    # Only the assigned, currently available targets form this submission.
    st.session_state.answers["counterfactual_scene_reviews"] = pending_reviews
    finish_questionnaire(study, scene_id)


def render_prolific_exit(url: str, message: str, *, auto_redirect: bool) -> None:
    """Send a Prolific participant to one fixed completion path."""
    st.info(message)
    render_prolific_return(url)
    if auto_redirect:
        st.html(
            f"<script>window.location.replace({json.dumps(url)});</script>",
            unsafe_allow_javascript=True,
        )


def render_prolific_return(url: str) -> None:
    """Show both Prolific return methods on every terminal page."""
    code = parse_qs(urlparse(url).query)["cc"][0]
    st.write("Click Return to Prolific to leave this questionnaire. If the button does not work, copy and paste this code into Prolific:")
    st.code(code, language=None)
    st.link_button("Return to Prolific", url, type="primary")
    st.caption(f"Return URL: {url}")


def render_complete() -> None:
    if DESIGNER_MODE or st.session_state.get("preview_only", False):
        st.title("Preview complete")
        st.success("Designer preview complete. No response was saved.")
        render_prolific_return(PROLIFIC_COMPLETION_URL)
        return
    st.title("Thank you for taking part")
    if not st.session_state.get("saved_response_id"):
        st.info(
            "This questionnaire session has ended. "
            "The submission receipt is not available in this browser session. "
            "If you already submitted, do not submit again."
        )
        render_prolific_return(PROLIFIC_COMPLETION_URL)
        return
    st.success("Your response was saved. Thank you.")
    st.caption(f"Submission receipt: {st.session_state.saved_response_id}")
    st.download_button(
        "Download a copy of your response (optional)",
        data=st.session_state.saved_response_json,
        file_name=f"{st.session_state.saved_response_id}.json",
        mime="application/json",
    )
    st.write("You can now close this page or return to Prolific.")
    render_prolific_return(PROLIFIC_COMPLETION_URL)
    if st.session_state.get("prolific_entry", False):
        st.caption("Use the button above to complete your submission on Prolific.")


def render_page_zero(formal_mode: bool, designer_preview: bool = False) -> None:
    """Introduce shared-space navigation, then show key facts and an optional full-text view."""
    st.title("Start here")
    for paragraph in INTRO_PARAGRAPHS:
        st.write(paragraph)
    st.video(INTRO_VIDEO_URL, width=880)
    materials = json.loads((HERE / "participant_materials.json").read_text(encoding="utf-8"))
    information_text = full_information_text()
    st.markdown(INFORMATION_SUMMARY)
    with st.expander("Read the full information sheet", expanded=False):
        full_display = re.sub(r"^## ", "#### ", information_text, flags=re.MULTILINE)
        st.markdown(full_display)
    for block in materials["consent_blocks"]:
        if block["type"] == "paragraph":
            text = participant_text(block["text"])
            st.markdown(("## " if text.startswith("CONSENT FORM FOR PARTICIPANTS") else "") + text)
        else:
            for cells in block["rows"]:
                if cells[0].startswith("I "):
                    text = participant_text(cells[0]).replace("information sheet dated 2026/12/05", "information sheet above")
                    st.markdown(f"- {text}")
                else:
                    for text in dict.fromkeys(cell for cell in cells if cell.strip()):
                        st.write(participant_text(text))
    st.write("Select Yes only if you understand the information above and choose to take part.")
    locked = bool(st.session_state.get("consent_locked"))
    if locked:
        st.session_state.consent_choice = "Yes"
    consent = st.radio(
        "Do you agree to take part in this study?", ("Yes", "No"), index=None,
        key="consent_choice", horizontal=True, disabled=locked,
    )
    if st.button("Submit", type="primary", key="confirm_consent"):
        if consent is None:
            st.warning("Choose Yes or No before continuing.")
        elif consent == "No":
            st.session_state.terminal_exit = "no_consent"
            st.query_params["exit"] = "no_consent"
            st.rerun()
        else:
            st.session_state.consent_locked = True
            st.session_state.setdefault("consent_record", {
                "agreed": True, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "information_source_sha256": materials["source_sha256"],
                "information_display_sha256": hashlib.sha256(INFORMATION_SUMMARY.encode()).hexdigest(),
                "information_full_sha256": hashlib.sha256(information_text.encode()).hexdigest(),
                "information_summary_version": SUMMARY_VERSION,
                "privacy_notice_version": NOTICE_VERSION,
                "prolific_id_recording_disclosed": True,
                "statements": [participant_text(text) for text in materials["consent_statements"]],
            })
            if "prolific_pid" not in st.session_state:
                st.session_state.prolific_pid = validated_prolific_pid(st.query_params.get("PROLIFIC_PID"))
            if not persist_progress("consent"):
                return
            st.session_state.page_zero_complete = True
            st.session_state.preview_only = False
            st.session_state.questionnaire_stage = 0
            st.session_state.sync_preview_stage = True
            st.rerun()


def render_robot_attitude_gate() -> bool:
    """Ask on page one, and change eligibility only after Submit."""
    if st.session_state.get("attitude_submitted"):
        return True
    attitude = st.radio(
        "How do you feel about robots operating in spaces shared with people?",
        ATTITUDE_OPTIONS, index=None, key="attitude_choice",
    )
    if not st.button("Submit", type="primary", key="submit_robot_attitude"):
        return False
    if attitude is None and not DESIGNER_MODE:
        st.warning("Choose an answer before continuing.")
        return False
    st.session_state.robot_attitude = attitude or ""
    if attitude == ATTITUDE_OPTIONS[-1]:
        if not DESIGNER_MODE:
            persist_progress("robot_attitude", "screened_out")
        st.session_state.terminal_exit = "screened_out"
        st.query_params["exit"] = "screened_out"
        st.rerun()
    if not persist_progress("robot_attitude"):
        return False
    st.session_state.attitude_submitted = True
    st.session_state.prolific_entry = bool(re.fullmatch(
        r"[A-Za-z0-9]{24}", str(st.query_params.get("PROLIFIC_PID", "")).strip()))
    st.session_state.preview_only = False
    st.rerun()
    return True


def _dataset_setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, "")).strip()
    except (FileNotFoundError, KeyError, AttributeError):
        return ""


@st.cache_data(ttl=300, max_entries=16, show_spinner=False)
def load_dataset_group(group: str, entry_json: str, manifest_sha256: str, token: str, repo: str, revision: str) -> dict[str, Any]:
    entry = json.loads(entry_json)
    dataset = PrivateImageDataset(token, repo, revision) if token else None
    def file_for(image_id: str, suffix: str) -> Path:
        return (dataset.file(group, image_id, suffix) if dataset else
                MAINTAINED_DATA_ROOT / group / f"{image_id}{suffix}")
    image_ids = [entry["baseline_source_id"], *[c["id"] for c in entry["counterfactuals"] if c["type"] == "image"]]
    study = build_dataset_study(group, image_ids, file_for, entry, manifest_sha256)
    study["dataset_revision"] = revision if dataset else f"local:{manifest_sha256}"
    return study


def browser_terminal_guard(reason: str) -> None:
    """Keep the exit result when this tab is refreshed or taken back."""
    st.html(
        "<script>(()=>{const key='know2socnav-terminal';const reason=" + json.dumps(reason) + ";"
        "if(reason)sessionStorage.setItem(key,reason);"
        "const saved=sessionStorage.getItem(key);const u=new URL(window.location.href);"
        "if(saved&&u.searchParams.get('exit')!==saved){u.searchParams.set('exit',saved);"
        "window.location.replace(u.toString());}})();</script>",
        unsafe_allow_javascript=True,
    )


def prepare_designer_context(study: dict[str, Any], scene_id: str) -> None:
    """Supply proposal context for opening any page without entering answers."""
    initialise_compact_review_fields(study, scene_id)
    st.session_state.answers["retrieval_plan_attention_check"] = {"passed": True, "designer_preview": True}
    if st.session_state.answers.get("compact_scene_review_confirmed"):
        return
    scene = study["scenes"][scene_id]
    proposals = study.get("vlm_proposals", {}).get(scene_id, {})
    groups = compact_group_proposals(study, scene_id)
    people = {}
    for person_id in reviewed_person_ids(scene):
        context = compact_person_group_context(scene_id, person_id, groups)
        people[person_id] = {
            "current_state": compact_person_fields(proposals.get(person_id, {}), "current", context["current_text"]),
            "possible_next_state": compact_person_fields(proposals.get(person_id, {}), "next", context["next_text"]),
            "changed_fields": {"current": [], "possible_next": []},
        }
    review = compact_review_record(
        study=study, scene_id=scene_id, scene_description=scene["spatial_setting"],
        scene_condition=scene["whole_scene_description"], person_answers=people,
        group_answers=groups, quality_rating=None, weak_fields=[],
    )
    st.session_state.answers["compact_scene_review"] = review
    st.session_state.answers["compact_scene_review_confirmed"] = True
    sync_compact_review_to_retrieval(study, scene_id, review)
    st.session_state.answers["retrieval_plan_attention_check"] = {"passed": True, "designer_preview": True}


def render_dataset_image_entry() -> None:
    """Use one image menu and one questionnaire body for all prepared images."""
    token = _dataset_setting("HF_TOKEN")
    repo = _dataset_setting("HF_DATASET_REPO") or DEFAULT_HF_DATASET_REPO
    revision = _dataset_setting("HF_DATASET_REVISION") or DEFAULT_REVISION
    use_local = not token and MAINTAINED_DATA_ROOT.is_dir()
    try:
        catalog = (read_catalog(MAINTAINED_DATA_ROOT / "manifest.json") if use_local else
                   PrivateImageDataset(token, repo, revision).catalog())
        keys = tuple((g["group_id"], g["baseline_source_id"]) for g in catalog["groups"])
    except Exception:
        logging.exception("Could not read the private image menu")
        st.error("The image materials are not available. Please try again later.")
        return
    if not keys:
        st.error("No questionnaire images are available yet.")
        return
    bundle_id = str(st.query_params.get("bundle", ""))
    if DESIGNER_MODE and bundle_id:
        ids = [b["bundle_id"] for b in bundle_catalog()["bundles"]]
        selected_bundle = st.sidebar.selectbox("Participant ID", ids,
            index=ids.index(bundle_id) if bundle_id in ids else 0, key=f"bundle_menu_{bundle_id}")
        if selected_bundle != bundle_id:
            st.query_params["bundle"] = selected_bundle
            st.query_params.pop("scene", None); st.query_params.pop("image", None)
            st.rerun()
    if bundle_id:
        try:
            bundle = bundle_for(bundle_id)
        except ValueError:
            st.error("This participant link is not valid."); return
        active_bundle = st.session_state.get("active_bundle")
        if active_bundle and active_bundle != bundle_id and not DESIGNER_MODE:
            st.error("Please continue with your original study link in this tab."); return
        if active_bundle != bundle_id:
            if st.session_state.get("active_image") and not DESIGNER_MODE:
                st.error("Please continue with your original study link in this tab."); return
            st.session_state.bundle_round = 0
            st.session_state.bundle_completed = []
            st.session_state.pop("active_image", None)
            st.session_state.pop("bundle_page", None)
        st.session_state.active_bundle = bundle_id
        if DESIGNER_MODE:
            if "pending_bundle_page" in st.session_state:
                st.session_state.bundle_page = st.session_state.pop("pending_bundle_page")
            elif st.session_state.pop("sync_preview_stage", False) and "questionnaire_stage" in st.session_state:
                st.session_state.bundle_page = st.session_state.get("bundle_round", 0)*100 + st.session_state.questionnaire_stage
            options = [-1, 0, 1, 2, 4, 8, 100, 101, 102, 104, 108]
            names = {0:"1. Review",1:"2. User Answer",2:"3. Space and robot action",4:"4. Claims and instructions",8:"5. Compare related images"}
            page = st.sidebar.selectbox("Page", options, key="bundle_page", format_func=lambda x:
                "Information sheet and consent" if x == -1 else f"Image {x//100+1} · {names[x%100]}")
            st.session_state.bundle_round = 0 if page == -1 else page // 100
        current = bundle["rounds"][st.session_state.get("bundle_round", 0)]
        requested_scene, requested_image = current["group_id"].split("/")[1], current["image_id"]
    else:
        if st.session_state.get("active_bundle") and not DESIGNER_MODE:
            st.error("Please continue with your original study link in this tab."); return
        st.session_state.pop("active_bundle", None)
        requested_scene = str(st.query_params.get("scene", ""))
        requested_image = str(st.query_params.get("image", ""))
    requested_group = f"{requested_scene.split('_', 1)[0]}/{requested_scene}" if requested_scene else ""
    requested_key = (requested_group, requested_image)
    if requested_key not in keys:
        if requested_scene or requested_image or not DESIGNER_MODE:
            st.error("This image link is not valid. Please use the link supplied for the study.")
            return
        first_group, first_image = keys[0]
        st.query_params["scene"] = first_group.split("/", 1)[1]
        st.query_params["image"] = first_image
        st.rerun()
    if DESIGNER_MODE and not bundle_id:
        options = [f"{g}/{i}" for g, i in keys]
        selected_option = st.sidebar.selectbox(
            "Image", options, index=keys.index(requested_key),
            key=f"dataset_image_menu_{requested_scene}_{requested_image}",
        )
        selected = tuple(selected_option.rsplit("/", 1))
        if selected != requested_key:
            st.query_params["scene"] = selected[0].split("/", 1)[1]
            st.query_params["image"] = selected[1]
            st.rerun()
    group, image_id = requested_key
    identity = f"{group}/{image_id}"
    if (not DESIGNER_MODE and st.session_state.get("active_image")
            and st.session_state.active_image != identity and not bundle_id):
        st.error("Please continue with your original study link in this tab.")
        return
    if st.session_state.get("active_image") != identity:
        preserved = {key: st.session_state[key] for key in (
            "page_zero_complete", "consent_record", "consent_locked", "consent_choice",
            "attitude_choice", "attitude_submitted", "robot_attitude", "prolific_entry", "preview_only", "terminal_exit",
            "pending_response_id", "progress_revision", "progress_fingerprint", "pending_storage_record",
            "prolific_pid", "active_bundle", "bundle_round", "bundle_completed",
        ) if key in st.session_state}
        changing_group = bool(st.session_state.get("active_image"))
        for key in list(st.session_state):
            if not key.startswith(("dataset_image_menu_", "bundle_menu_")) and key not in {"manual_entry_mode", "bundle_page"}:
                del st.session_state[key]
        if changing_group and not bundle_id:
            for key in ("pending_response_id", "progress_revision", "progress_fingerprint", "pending_storage_record"):
                preserved.pop(key, None)
        st.session_state.update(preserved)
        st.session_state.active_image = identity
        st.session_state.active_group = group
    try:
        entry = group_entry(catalog, group)
        study = load_dataset_group(group, json.dumps(entry, sort_keys=True), catalog["manifest_sha256"],
                                   "" if use_local else token, repo, revision)
    except Exception:
        logging.exception("Could not load questionnaire image group %s", group)
        st.error("This image group could not be loaded. Please try again later.")
        return
    st.session_state.dataset_study = study
    initialise_state(study)
    if st.session_state.scene_id != image_id:
        reset_for_scene(image_id, study)
    if DESIGNER_MODE:
        st.sidebar.caption(f"Dataset revision · {study['dataset_revision'][:12]}")
        if st.session_state.questionnaire_stage == 7:
            st.session_state.questionnaire_stage = 4
        if st.session_state.get("preview_stage") == 7:
            st.session_state.preview_stage = 4
        if st.session_state.pop("sync_preview_stage", False):
            st.session_state.preview_stage = st.session_state.questionnaire_stage
        if bundle_id:
            bundle_page = st.session_state.bundle_page
            stage = -1 if bundle_page == -1 else bundle_page % 100
        else:
            stage = st.sidebar.selectbox(
                "Page", options=[-1, *VISIBLE_DESIGN_STAGES],
                format_func=lambda stage: {
                    -1: "Information sheet and consent", 0: "1. Review", 1: "2. User Answer",
                    2: "3. Space and robot action", 4: "4. Claims and instructions",
                    8: "5. Compare related images",
                }[stage], key="preview_stage", on_change=select_preview_stage,
            )
        st.session_state.questionnaire_stage = stage
        manual = st.sidebar.selectbox("Manual", ("Image", "Participant ID"),
            index=1 if bundle_id else 0, key=f"manual_mode_{bool(bundle_id)}")
        if manual == "Participant ID" and not bundle_id:
            st.query_params["bundle"] = "P001"
            st.query_params.pop("scene", None); st.query_params.pop("image", None)
            st.rerun()
        if manual == "Image" and bundle_id:
            st.query_params.pop("bundle", None)
            st.query_params["scene"], st.query_params["image"] = keys[0][0].split("/")[1], keys[0][1]
            st.rerun()
        if stage == -1:
            render_page_zero(False, designer_preview=True)
            return
        prepare_designer_context(study, image_id)
    elif not st.session_state.page_zero_complete:
        render_page_zero(True)
        return
    if not DESIGNER_MODE and (storage_backend() != "supabase" or not storage_is_ready()):
        st.error("The secure response store is not ready. Please try again later.")
        return
    scene = study["scenes"][image_id]
    if scene["review_availability"] != "ready":
        study_image(scene["raw_image"])
        st.error("The reviewed people or pre-generated material does not match this image.")
        return
    if bundle_id:
        st.caption(f"Image {st.session_state.get('bundle_round', 0)+1} of 2")
    render_questionnaire_body(study, image_id)


def render_questionnaire_body(study: dict[str, Any], scene_id: str) -> None:
    """Render the shared five-page body, with claims and actions on one page."""
    if st.session_state.questionnaire_stage == 7:
        st.session_state.questionnaire_stage = 4
    first_stage = first_stage_for_scene(study, scene_id)
    visible_stages = [
        stage for stage in VISIBLE_DESIGN_STAGES if stage >= first_stage
    ]
    if (not DESIGNER_MODE and st.session_state.questionnaire_stage in visible_stages[1:]
            and not st.session_state.get("pending_final_record")
            and (st.session_state.questionnaire_stage != 4)):
        if st.button("← Back one step"):
            current_index = visible_stages.index(
                st.session_state.questionnaire_stage
            )
            st.session_state.questionnaire_stage = visible_stages[
                current_index - 1
            ]
            st.rerun()
    stage = st.session_state.questionnaire_stage
    visible_page = (scene_id, stage)
    page_scroll_slot = st.empty()
    if st.session_state.get("visible_questionnaire_page") != visible_page:
        st.session_state.visible_questionnaire_page = visible_page
        with page_scroll_slot:
            st.html(
                "<script>/* page " + json.dumps(visible_page).replace("<", "\\u003c")
                + " */requestAnimationFrame(()=>{document.querySelector('[data-testid=stMain]')?.scrollTo({top:0,behavior:'instant'});window.scrollTo(0,0);});</script>",
                unsafe_allow_javascript=True,
            )
    if DESIGNER_MODE:
        render_preview_navigation(first_stage)
    if stage in visible_stages:
        st.progress(((st.session_state.get("bundle_round", 0)*len(visible_stages) if st.session_state.get("active_bundle") else 0) + visible_stages.index(stage) + 1) / (len(visible_stages)*(2 if st.session_state.get("active_bundle") else 1)))
    if stage == 0:
        render_compact_scene_review(study, scene_id)
    elif stage == 1:
        render_user_answer(study, scene_id)
    elif stage == 2:
        render_space_and_action(study, scene_id)
    elif stage == 4:
        render_new_knowledge_review(study, scene_id)
    elif stage == 7:
        render_instruction_review(study, scene_id)
    elif stage == 8:
        render_counterfactual_scene_review(study, scene_id)
    else:
        render_complete()


def main() -> None:
    global DESIGNER_MODE
    DESIGNER_MODE = str(st.query_params.get("designer", "")).strip() == "1"
    st.set_page_config(
        page_title="Know2SocNav questionnaire", layout="wide",
        initial_sidebar_state="expanded" if DESIGNER_MODE else "collapsed",
    )
    exit_paths = {
        "no_consent": (PROLIFIC_NO_CONSENT_URL, "You chose not to take part", "You did not consent. No answers were saved."),
        "screened_out": (PROLIFIC_SCREENOUT_URL, "Your participation has ended", "This study is not a match for you. Your submitted answers are saved separately and marked as screened out."),
        "attention_failed": (PROLIFIC_ATTENTION_URL, "Attention check not passed", "Your participation has ended because an attention check was not passed. Your submitted answers are saved separately and marked as attention failed."),
    }
    reason = str(st.session_state.get("terminal_exit") or st.query_params.get("exit", "")).strip()
    if not DESIGNER_MODE:
        st.html("<style>[data-testid='stSidebar'], [data-testid='collapsedControl'] {display:none!important}</style>")
        browser_terminal_guard(reason if reason in {*exit_paths, "completed"} else "")
    if reason == "completed" or (reason == "preview_complete" and DESIGNER_MODE):
        st.session_state.terminal_exit = reason
        render_complete()
        return
    if reason in exit_paths:
        st.session_state.terminal_exit = reason
        url, title, message = exit_paths[reason]
        if reason != "no_consent" and st.session_state.get("last_saved_status") != reason:
            message = "Your participation has ended. Please return to Prolific."
        st.title(title)
        st.write("Thank you for your time.")
        if reason != "no_consent" and st.session_state.get("unsaved_progress"):
            message = "Your participation has ended. The database has not confirmed the last save."
            if st.button("Retry saving", type="primary"):
                record = st.session_state.pending_storage_record
                try:
                    save_progress(record, response_id=record["response_id"], status=record["status"])
                except ResponseStorageError:
                    st.error("The database did not confirm the save. Please try again.")
                else:
                    st.session_state.unsaved_progress = False
                    st.session_state.last_saved_status = record["status"]
                    st.rerun()
        render_prolific_exit(url, message, auto_redirect=False)
        st.caption("This questionnaire is closed. You cannot change answers or restart from this page.")
        return
    if not st.query_params.get("bundle") and ("scene" not in st.query_params or "image" not in st.query_params):
        if not DESIGNER_MODE:
            st.info("Open the image-specific questionnaire link supplied for this study.")
            return
    render_dataset_image_entry()


if __name__ == "__main__":
    main()

