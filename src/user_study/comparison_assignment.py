"""Assign up to three available conditions, without fixed image lists or quotas."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import os

from user_study.storage import ResponseStorageError, response_directory, storage_backend

MAX_COMPARISONS = 3


def condition_key(image_id: str) -> str:
    """Alternatives of one condition share counts; images also have their own counts."""
    match = re.fullmatch(r"(C\d+)_A\d+", image_id)
    if match:
        return match[1]
    match = re.fullmatch(r"task_(\d+)_\d+", image_id)
    return f"C{match[1]}" if match else image_id


def choose_comparisons(
    candidates: list[str], history: list[dict[str, Any]], response_id: str,
) -> list[str]:
    """Prefer under-assigned conditions, then under-assigned images; randomize ties."""
    condition_counts: Counter[str] = Counter()
    image_counts: Counter[str] = Counter()
    for record in history:
        for image_id in record["selected_ids"]:
            image_counts[image_id] += 1
            condition_counts[condition_key(image_id)] += 1
    remaining = list(dict.fromkeys(candidates))
    selected: list[str] = []
    for slot in range(min(MAX_COMPARISONS, len({condition_key(i) for i in remaining}))):
        image_id = min(remaining, key=lambda key: (
            condition_counts[condition_key(key)], image_counts[key],
            hashlib.sha256(f"{response_id}:{slot}:{key}".encode()).hexdigest(),
        ))
        selected.append(image_id)
        remaining = [i for i in remaining if condition_key(i) != condition_key(image_id)]
        condition_counts[condition_key(image_id)] += 1
        image_counts[image_id] += 1
    return selected


def assign_comparisons(
    response_id: str, group: str, main_id: str, candidates: list[str],
) -> dict[str, Any]:
    """Serialize assignments across servers; an identical request is safe to retry."""
    if not re.fullmatch(r"[a-f0-9]{32}", response_id):
        raise ResponseStorageError("The comparison assignment has no valid response ID.")
    available = sorted(i for i in set(candidates) if condition_key(i) != condition_key(main_id))
    request_record = {
        "response_id": response_id, "group_id": group, "main_id": main_id,
        "candidates": [{"id": key, "condition": condition_key(key)} for key in available],
    }
    if storage_backend() == "supabase":
        url = os.environ.get("KNOW2SOCNAV_SUPABASE_URL", "").strip().rstrip("/")
        secret = os.environ.get("KNOW2SOCNAV_SUPABASE_SECRET_KEY", "").strip()
        if not url.startswith("https://") or not secret:
            raise ResponseStorageError("The comparison assignment service is not configured.")
        request = Request(f"{url}/rest/v1/rpc/assign_questionnaire_comparisons",
                          data=json.dumps({"p_record": request_record}).encode(),
                          headers={"apikey": secret, "Content-Type": "application/json"}, method="POST")
        for attempt in range(2):
            try:
                with urlopen(request, timeout=20) as response:
                    result = json.load(response)
                if (not isinstance(result, dict) or result.get("response_id") != response_id
                        or result.get("group_id") != group or result.get("main_id") != main_id
                        or not isinstance(result.get("selected_ids"), list)
                        or not all(isinstance(i, str) for i in result["selected_ids"])
                        or len(result["selected_ids"]) != min(MAX_COMPARISONS, len({condition_key(i) for i in available}))
                        or len({condition_key(i) for i in result["selected_ids"]}) != len(result["selected_ids"])
                        or len(set(result["selected_ids"])) != len(result["selected_ids"])
                        or not set(result["selected_ids"]) <= set(available)):
                    raise ValueError("Invalid comparison assignment")
                return result
            except (HTTPError, URLError, TimeoutError, ValueError, TypeError) as exc:
                if attempt:
                    raise ResponseStorageError("The comparison assignment could not be confirmed. Please retry.") from exc
    # Local development only. A file lock also makes multiple local processes safe.
    import fcntl
    root: Path = response_directory() / "comparison_assignments"
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(group.encode()).hexdigest()
    with (root / f"{key}.json").open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        content = handle.read()
        history = json.loads(content) if content else []
        previous = next((r for r in history if r["response_id"] == response_id and r["main_id"] == main_id), None)
        if previous:
            # A deletion removes a retired target, but does not redraw the remaining targets.
            selected = [i for i in previous["selected_ids"] if i in available]
            if selected == previous["selected_ids"]:
                return previous
            selected_conditions = {condition_key(i) for i in selected}
            remaining = [i for i in available if condition_key(i) not in selected_conditions]
            selected += choose_comparisons(remaining, [r for r in history if r is not previous], response_id)[:MAX_COMPARISONS - len(selected)]
        else:
            selected = choose_comparisons(available, history, response_id)
        result = {**request_record, "selected_ids": selected, "method": "least_assigned_available_v1"}
        if previous:
            history.remove(previous)
        history.append(result)
        handle.seek(0)
        handle.truncate()
        json.dump(history, handle)
        return result
