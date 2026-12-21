"""Offline P-P paragraphs and a reproducible, token-based edit measure."""
from __future__ import annotations
import re
from typing import Any

PARAGRAPH_VERSION = "pp-paragraph-concise-v2"
EDIT_ALGORITHM = "token-levenshtein/max-token-count-v1"


def _sentence(text: str) -> str:
    value = text.strip()
    return value if not value or value[-1] in ".!?" else value + "."


def _activity(pid: str, value: str) -> str:
    text = value.strip()
    if not text:
        return ""
    lower = text[0].lower() + text[1:]
    first = text.split()[0].strip(",.;:").lower()
    if text.startswith(pid):
        return _sentence(text)
    if first.endswith("ing") or first in {"seated", "bent", "engaged", "paused", "at", "in", "on"}:
        return _sentence(f"{pid} is {lower}")
    if first in {"appears", "seems", "is", "has", "sits", "stands", "walks", "looks", "may", "might", "could", "will"}:
        return _sentence(f"{pid} {lower}")
    if first == "likely":
        return _sentence(f"{pid} is {lower}")
    # Unusual fragments stay in the background fields; do not invent a subject.
    return ""


def description_from_scene(scene: dict[str, Any]) -> dict[str, Any]:
    pp = scene["pp_proposal"]
    whole = _sentence(str(pp["scene"].get("whole_scene", "")))
    parts = [whole] if whole else []
    fields = {f"scene.{k}": v for k, v in pp["scene"].items()}
    used = ["scene.whole_scene"] if whole else []
    candidates = []
    for person in pp["people"]:
        pid = person["person_id"]
        for time in ("now", "next"):
            fields.update({f"{pid}.{time}.{key}": value for key, value in person[time].items()})
        candidates.append((f"{pid}.now.activity", _activity(pid, str(person["now"].get("activity", "")))))
    # A concise view of visible activities, in the original person order. Keep
    # complete sentences, never truncate source text. Full fields remain below.
    for field_id, sentence in candidates:
        if sentence and len((" ".join(parts) + " " + sentence).split()) <= 110:
            parts.append(sentence)
            used.append(field_id)
    # Include at most one possible next activity when there is room. Do not turn
    # uncertain source predictions into facts or add generic no-interaction text.
    for person in pp["people"]:
        value = str(person["next"].get("activity", "")).strip()
        if not re.match(r"^(May|Might|Could|Likely|Appears|Seems)\b", value, re.I):
            continue
        sentence = _activity(person["person_id"], value)
        if len((" ".join(parts) + " " + sentence).split()) <= 125:
            parts.append(sentence)
            used.append(f"{person['person_id']}.next.activity")
            break
    return {
        "text": " ".join(p for p in parts if p), "version": PARAGRAPH_VERSION,
        "source_field_ids": used, "source_fields": fields,
        "source_image_sha256": scene["image_sha256"],
        "source_proposal_sha256": scene["proposal_sha256"],
        "visual_provenance": scene.get("visual_provenance", {}),
    }


def edited_description(original: dict[str, Any], edited: str) -> dict[str, Any]:
    """Case-sensitive words/punctuation; whitespace ignored in the edit ratio."""
    tokens = lambda s: re.findall(r"P#\d+|\w+(?:['’]\w+)*|[^\w\s]", s, re.UNICODE)
    a, b = tokens(original["text"]), tokens(edited)
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    distance = previous[-1]
    return {
        "original": original["text"], "edited": edited, "changed": original["text"] != edited,
        "modification_ratio": distance / max(len(a), len(b), 1), "edit_distance": distance,
        "original_token_count": len(a), "edited_token_count": len(b),
        "edit_algorithm": EDIT_ALGORITHM,
        "paragraph_version": original["version"],
        "source_field_ids": original["source_field_ids"], "source_fields": original["source_fields"],
        "source_image_sha256": original["source_image_sha256"],
        "source_proposal_sha256": original["source_proposal_sha256"],
        "visual_provenance": original["visual_provenance"],
    }
