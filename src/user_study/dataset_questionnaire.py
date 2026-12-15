"""Image-specific questionnaire template for the maintained private Dataset.

The template never borrows text from the bundled B0 sample. Missing proposal
sections remain empty until that image's own proposal is uploaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw
import streamlit as st


STAGES = (
    "1. Review",
    "2. User Answer",
    "3. Space and robot action",
    "4. Review claims",
    "5. Instruction review",
    "6. Compare related images",
)
NOW_FIELDS = (
    ("contextual_role", "Role"),
    ("social_cues", "Social cues"),
    ("activity", "Current activity"),
    ("people_interaction", "Interaction with people"),
    ("object_interaction", "Interaction with objects"),
    ("salient_objects", "Nearby objects"),
    ("robot_interaction", "Interaction with the robot"),
    ("movement", "Movement"),
    ("spatial_relationship", "Position relative to the robot"),
)
NEXT_FIELDS = (
    ("activity", "Possible next activity"),
    ("people_interaction", "Possible interaction with people"),
    ("object_interaction", "Possible interaction with objects"),
    ("robot_interaction", "Possible interaction with the robot"),
    ("movement", "Possible next movement"),
    ("spatial_relationship", "Possible next position"),
)


def reviewed_people(review: dict[str, Any], boxes: dict[str, Any]) -> list[tuple[str, str]]:
    """Return reviewed ID and original YOLOe ID in the reviewed order."""
    mapping = review.get("reviewed_id_to_source_id") or {}
    if isinstance(mapping, dict) and mapping:
        return [(str(reviewed), str(original)) for reviewed, original in mapping.items()]
    detections = boxes.get("detections") or []
    return [
        (f"P#{index}", str(item["id"]))
        for index, item in enumerate(detections, 1)
        if isinstance(item, dict) and item.get("id")
    ]


def marked_people_image(
    image_path: Path, people: list[tuple[str, str]], boxes: dict[str, Any],
) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    detections = {
        str(item.get("id")): item
        for item in boxes.get("detections", [])
        if isinstance(item, dict)
    }
    for reviewed_id, source_id in people:
        item = detections.get(source_id)
        if not item:
            continue
        box = item.get("box_xyxy")
        if not isinstance(box, list) or len(box) != 4:
            continue
        color = tuple(item.get("display_color_rgb") or (220, 45, 65))
        draw.rectangle(tuple(box), outline=color, width=4)
        left, top = int(box[0]), max(0, int(box[1]) - 25)
        draw.rectangle((left, top, left + 56, top + 23), fill=color)
        draw.text((left + 4, top + 4), reviewed_id, fill="white")
    return image


def proposal_records(payload: Any, *names: str) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for name in names:
            value = payload.get(name)
            if isinstance(value, list):
                return value
    return []


def proposal_text(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        for key in ("social_norm", "text", "statement", "instruction", "content"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _advance(key: str, stage: int, answer: dict[str, Any], missing: list[str], designer: bool) -> None:
    if missing and not designer:
        st.warning("Please complete: " + ", ".join(missing) + ".")
        return
    st.session_state.setdefault("dataset_answers_by_image", {}).setdefault(key, {})[
        STAGES[stage]
    ] = answer
    st.session_state.dataset_stage = stage + 1
    st.rerun()


def render_dataset_questionnaire(
    *,
    group: str,
    image_id: str,
    image_path: Path,
    boxes: dict[str, Any],
    review: dict[str, Any],
    proposal: dict[str, Any],
    image_keys: tuple[tuple[str, str], ...],
    load_image: Callable[[str, str], Path],
    designer: bool,
) -> None:
    key = f"{group}/{image_id}"
    widget_prefix = f"dataset_{group.replace('/', '_')}_{image_id}"
    if st.session_state.get("dataset_active_image") != key:
        st.session_state.dataset_active_image = key
        st.session_state.dataset_stage = 0
        st.session_state.dataset_comparison_index = 0
    stage = min(int(st.session_state.get("dataset_stage", 0)), len(STAGES))
    answers = st.session_state.setdefault("dataset_answers_by_image", {}).setdefault(key, {})
    people = reviewed_people(review, boxes)
    scene_proposal = proposal.get("scene_proposal") or {}
    scene_fields = scene_proposal.get("fields") or {}
    person_proposals = proposal.get("person_proposals") or {}
    retrieval = proposal.get("retrieval_proposal") or {}
    task = str(scene_proposal.get("robot_task") or "").strip()

    if stage == len(STAGES):
        st.success("Questionnaire preview complete. No response was submitted.")
        if st.button("Review this image again"):
            st.session_state.dataset_stage = 0
            st.rerun()
        return
    st.progress((stage + 1) / len(STAGES))
    if stage:
        if st.button("← Previous", key=f"{widget_prefix}_previous"):
            st.session_state.dataset_stage = stage - 1
            st.rerun()

    if stage == 0:
        st.subheader(STAGES[stage])
        st.markdown("### Scene review")
        st.write("Read the suggestions. Edit information that is wrong or missing.")
        st.image(str(image_path), width=900)
        st.markdown(
            "Current robot task: <strong style='color:#c62828'>"
            + _escape(task) + "</strong>", unsafe_allow_html=True,
        )
        with st.form(f"{widget_prefix}_scene_review"):
            place = st.text_area(
                "What kind of place is this?", value=str(scene_fields.get("place") or ""),
                height=68,
            )
            whole_scene = st.text_area(
                "What is happening in the whole scene?",
                value=str(scene_fields.get("whole_scene") or ""), height=140,
            )
            st.markdown("### People review")
            if people:
                st.image(marked_people_image(image_path, people, boxes), width=900)
            person_answers: dict[str, Any] = {}
            for reviewed_id, _ in people:
                fields = (person_proposals.get(reviewed_id) or {}).get("fields") or {}
                st.markdown(f"**{reviewed_id}**")
                current_column, next_column = st.columns(2)
                person_answer = {"now": {}, "next": {}}
                for column, block, label, field_specs in (
                    (current_column, "now", "Current state", NOW_FIELDS),
                    (next_column, "next", "Possible next state", NEXT_FIELDS),
                ):
                    with column:
                        st.markdown(f"*{label}*")
                        source = fields.get(block) or {}
                        for field_id, title in field_specs:
                            person_answer[block][field_id] = st.text_area(
                                f"{reviewed_id} · {title}",
                                value=str(source.get(field_id) or ""), height=68,
                            ).strip()
                person_answers[reviewed_id] = person_answer
            st.markdown("### Group review")
            group_answers = []
            for index, group_item in enumerate(scene_proposal.get("social_groups") or [], 1):
                group_answers.append(st.text_area(
                    f"Group {index}: shared activity or relationship",
                    value=str(group_item.get("shared_activity_or_relation") or ""),
                ).strip())
            rating = st.radio(
                "How accurate are the suggestions overall?",
                (1, 2, 3, 4, 5), index=None, horizontal=True,
                disabled=not bool(proposal),
            )
            st.multiselect(
                "Which parts need the most improvement?",
                (
                    "Whole scene", "Roles", "Social cues", "Current activities",
                    "Interactions with people", "Interactions with objects",
                    "Nearby objects", "Interactions with the robot", "Movement",
                    "Position relative to the robot", "Possible next activities",
                    "Possible next movement", "Groups",
                ), disabled=not bool(proposal),
            )
            submitted = st.form_submit_button("Confirm scene and people", type="primary")
        if submitted:
            missing = []
            if not place.strip() or not whole_scene.strip():
                missing.append("both scene questions")
            for person_id, response in person_answers.items():
                for block in ("now", "next"):
                    if any(not value for field, value in response[block].items()
                           if field != "salient_objects"):
                        missing.append(f"{person_id} {block} fields")
            if proposal and rating is None:
                missing.append("suggestion rating")
            if any(not value for value in group_answers):
                missing.append("group descriptions")
            _advance(key, stage, {
                "scene": {"place": place.strip(), "whole_scene": whole_scene.strip()},
                "people": person_answers, "groups": group_answers,
                "suggestion_rating": rating,
            }, list(dict.fromkeys(missing)), designer)

    elif stage == 1:
        st.subheader(STAGES[stage])
        st.markdown("### Validate field combinations and keywords")
        groups = retrieval.get("groups") or []
        with st.form(f"{widget_prefix}_user_answer"):
            group_answers = []
            for index, item in enumerate(groups, 1):
                st.markdown(f"**Combination {index}**")
                st.caption(", ".join(str(value) for value in item.get("field_ids") or []))
                decision = st.radio(
                    f"Is combination {index} useful here?", ("Yes", "Partly", "No"),
                    index=None, horizontal=True,
                )
                phrases = []
                for phrase in item.get("search_phrases") or []:
                    phrases.append(st.text_input(
                        f"Search keyword or phrase for combination {index}",
                        value=str(phrase.get("text") or ""),
                    ).strip())
                group_answers.append({"group_id": item.get("group_id"),
                                      "decision": decision, "search_phrases": phrases})
            added = st.text_area(
                "Do you want to add another field combination or keyword? (Optional)"
            )
            social_norms = st.text_area(
                "As the robot continues its task, what social norms should it follow? Why?",
                height=140,
            )
            submitted = st.form_submit_button("Save and continue", type="primary")
        if submitted:
            missing = []
            if not social_norms.strip():
                missing.append("your social-norm answer")
            if any(item["decision"] is None for item in group_answers):
                missing.append("a decision for each combination")
            _advance(key, stage, {
                "groups": group_answers, "added_combination_or_keyword": added.strip(),
                "social_norms": social_norms.strip(),
            }, missing, designer)

    elif stage == 2:
        st.subheader(STAGES[stage])
        st.markdown("### How much space should the robot leave around each person?")
        left, right = st.columns(2)
        with left:
            st.image(marked_people_image(image_path, people, boxes), width="stretch")
        with right:
            st.markdown("**Spatial view**")
            st.container(border=True).write("")
        with st.form(f"{widget_prefix}_space_action"):
            scores = {}
            columns = st.columns(min(4, max(1, len(people))))
            for index, (person_id, _) in enumerate(people):
                with columns[index % len(columns)]:
                    st.markdown(f"**{person_id}**")
                    scores[person_id] = {
                        direction: st.slider(f"{person_id} · {direction}", 0.0, 1.0, 0.0, 0.05)
                        for direction in ("Front", "Both sides", "Rear")
                    }
            reviewed_space = st.checkbox("I have reviewed the space ratings for each person.")
            st.markdown("### What should the robot do next?")
            st.markdown("**Considering its next movement, what should the robot do to complete its task?**")
            motion = st.text_area("Robot's next movement", height=75)
            reason = st.text_area("Briefly explain why the robot should move this way.", height=75)
            communication = st.radio(
                "Does the robot need to say or signal anything?", ("Yes", "No"),
                index=None, horizontal=True,
            )
            communication_text = st.text_area("What should it say or signal?") if communication == "Yes" else ""
            coordination = st.radio(
                "Does the robot need to coordinate its next move with anyone?",
                ("Yes", "No"), index=None, horizontal=True,
            )
            coordination_text = st.text_area("Who, and how?") if coordination == "Yes" else ""
            submitted = st.form_submit_button("Save and continue", type="primary")
        if submitted:
            missing = []
            if not reviewed_space:
                missing.append("space ratings confirmation")
            if not motion.strip() or not reason.strip():
                missing.append("next movement and reason")
            if communication is None or coordination is None:
                missing.append("communication and coordination choices")
            if communication == "Yes" and not communication_text.strip():
                missing.append("communication details")
            if coordination == "Yes" and not coordination_text.strip():
                missing.append("coordination details")
            _advance(key, stage, {
                "space_ratings": scores, "motion": motion.strip(), "motion_reason": reason.strip(),
                "communication_needed": communication, "communication": communication_text.strip(),
                "coordination_needed": coordination, "coordination": coordination_text.strip(),
            }, missing, designer)

    elif stage in (3, 4):
        st.subheader(STAGES[stage])
        source = proposal.get("knowledge_proposal" if stage == 3 else "instruction_proposal")
        records = proposal_records(source, "cards", "items", "knowledge_cards", "instructions", "actions")
        with st.form(f"{widget_prefix}_review_{stage}"):
            ratings = []
            for index in range(max(6, len(records))):
                item = records[index] if index < len(records) else None
                with st.container(border=True):
                    st.markdown(f"**{'Knowledge' if stage == 3 else 'Instruction'} {index + 1}**")
                    text = proposal_text(item)
                    st.write(text or "\u00a0")
                    if isinstance(item, dict):
                        source_ids = item.get("source_knowledge_ids") or item.get("knowledge_ids") or []
                        if source_ids:
                            st.caption("Sources: " + ", ".join(map(str, source_ids)))
                    if stage == 3:
                        reasonable = st.radio(
                            f"Reasonable · {index + 1}", (1, 2, 3, 4, 5),
                            index=None, horizontal=True, disabled=not text,
                        )
                        relevant = st.radio(
                            f"Relevant here · {index + 1}", (1, 2, 3, 4, 5),
                            index=None, horizontal=True, disabled=not text,
                        )
                        ratings.append({"reasonable": reasonable, "relevant_here": relevant})
                    else:
                        rating = st.radio(
                            f"How suitable is this instruction? · {index + 1}",
                            (1, 2, 3, 4, 5), index=None, horizontal=True,
                            disabled=not text,
                        )
                        ratings.append(rating)
            submitted = st.form_submit_button("Save and continue", type="primary")
        if submitted:
            missing = []
            for index, item in enumerate(records):
                if not proposal_text(item):
                    continue
                if stage == 3 and any(value is None for value in ratings[index].values()):
                    missing.append(f"knowledge {index + 1} ratings")
                if stage == 4 and ratings[index] is None:
                    missing.append(f"instruction {index + 1} rating")
            _advance(key, stage, {"ratings": ratings}, missing, designer)

    else:
        st.subheader(STAGES[stage])
        related = [item for item in image_keys if item[0] == group and item[1] != image_id]
        if not related:
            st.info("There are no other images in this group to compare.")
            if st.button("Finish preview", type="primary"):
                _advance(key, stage, {}, [], designer)
            return
        comparison_index = min(
            int(st.session_state.get("dataset_comparison_index", 0)), len(related) - 1
        )
        other_group, other_id = related[comparison_index]
        st.caption(f"Related image {comparison_index + 1} of {len(related)}")
        if comparison_index and st.button("← Previous related image"):
            st.session_state.dataset_comparison_index = comparison_index - 1
            st.rerun()
        try:
            other_path = load_image(other_group, other_id)
        except Exception:
            st.error("The related image could not be loaded.")
            return
        left, right = st.columns(2)
        with left:
            st.markdown("**Main image**")
            st.image(str(image_path), width="stretch")
        with right:
            st.markdown("**Related image**")
            st.image(str(other_path), width="stretch")
        saved_comparison = answers.get(STAGES[stage], {}).get(other_id, {})
        with st.form(f"{widget_prefix}_comparison_{other_id}"):
            difference = st.text_area(
                "What is the most obvious difference between the two images?",
                value=saved_comparison.get("difference", ""),
            )
            social_change = st.text_area(
                "What changes in the social norms or social information?",
                value=saved_comparison.get("social_change", ""),
            )
            movement = st.text_area(
                "What should the robot do next in the related image?",
                value=saved_comparison.get("movement", ""),
            )
            communication = st.text_area(
                "Does the robot need to say or signal anything? Write No if not.",
                value=saved_comparison.get("communication", ""),
            )
            coordination = st.text_area(
                "Does the robot need to coordinate with anyone? Write No if not.",
                value=saved_comparison.get("coordination", ""),
            )
            submitted = st.form_submit_button(
                "Save and next related image" if comparison_index < len(related) - 1
                else "Finish preview", type="primary"
            )
        if submitted:
            fields = (difference, social_change, movement, communication, coordination)
            missing = [] if all(value.strip() for value in fields) else ["comparison answers"]
            if missing and not designer:
                st.warning("Please complete the comparison answers.")
                return
            answers.setdefault(STAGES[stage], {})[other_id] = {
                "compared_image": other_id, "difference": difference.strip(),
                "social_change": social_change.strip(), "movement": movement.strip(),
                "communication": communication.strip(), "coordination": coordination.strip(),
            }
            if comparison_index < len(related) - 1:
                st.session_state.dataset_comparison_index = comparison_index + 1
                st.rerun()
            st.session_state.dataset_stage = stage + 1
            st.rerun()


def _escape(value: str) -> str:
    import html
    return html.escape(value)
