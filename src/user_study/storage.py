"""Persist one questionnaire response without treating an ephemeral disk as durable."""

from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import dataclass
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def validated_prolific_pid(value: Any) -> str | None:
    """Do not save URL placeholders, arbitrary strings, or other platform identifiers."""
    value = str(value or "").strip()
    return value if re.fullmatch(r"[A-Za-z0-9]{24}", value) else None


class ResponseStorageError(RuntimeError):
    """A response was not confirmed in the configured durable store."""


@dataclass(frozen=True)
class StoredResponse:
    response_id: str
    json_text: str
    backend: str
    local_path: Path | None = None


def response_directory() -> Path:
    configured = os.environ.get("KNOW2SOCNAV_RESPONSE_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return REPOSITORY_ROOT / "data" / "user_study" / "responses"


def storage_backend() -> str:
    backend = os.environ.get("KNOW2SOCNAV_STORAGE_BACKEND", "local").strip().lower()
    if backend not in {"local", "supabase"}:
        raise ResponseStorageError("The response storage backend is not configured correctly.")
    return backend


def storage_is_ready() -> bool:
    if storage_backend() == "local":
        return True
    return bool(
        os.environ.get("KNOW2SOCNAV_SUPABASE_URL", "").strip().startswith("https://")
        and os.environ.get("KNOW2SOCNAV_SUPABASE_SECRET_KEY", "").strip()
    )


def _write_to_supabase(saved: dict[str, Any]) -> dict[str, Any]:
    """Write only through the server-only, per-response table function."""
    project_url = os.environ.get("KNOW2SOCNAV_SUPABASE_URL", "").strip().rstrip("/")
    secret_key = os.environ.get("KNOW2SOCNAV_SUPABASE_SECRET_KEY", "").strip()
    if not project_url.startswith("https://") or not secret_key:
        raise ResponseStorageError("The secure response store is not configured.")

    request = Request(
        f"{project_url}/rest/v1/rpc/store_questionnaire_progress",
        data=json.dumps({"p_record": saved}, ensure_ascii=False).encode("utf-8"),
        headers={
            "apikey": secret_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    for attempt in range(2):
        try:
            with urlopen(request, timeout=20) as response:
                if response.status not in {200, 201}:
                    raise ResponseStorageError("The secure response store did not confirm the write.")
                result = json.load(response)
            if (not isinstance(result, dict)
                    or result.get("response_id") != saved["response_id"]
                    or result.get("status") != saved["status"]
                    or result.get("payload") != saved
                    or not str(result.get("table_name", "")).startswith("response_")):
                raise ResponseStorageError("The secure response store did not confirm the write.")
            return result["payload"]
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            # Retrying the identical revision is safe if the first reply was lost.
            if attempt:
                raise ResponseStorageError(
                    "The secure response store did not confirm the write. Please try again."
                ) from exc
    raise ResponseStorageError("The secure response store did not confirm the write.")


def save_response(
    payload: dict[str, Any], *, response_id: str | None = None
) -> StoredResponse:
    return save_progress(payload, response_id=response_id, status="completed")


def save_progress(
    payload: dict[str, Any], *, response_id: str | None = None,
    status: str = "in_progress",
) -> StoredResponse:
    """Keep one current snapshot in this response's own table, never a shared answer table."""
    now = datetime.now(timezone.utc)
    response_id = response_id or uuid4().hex
    # Retain only the explicitly disclosed PID, not study/session IDs or old hashes.
    excluded_keys = {"participant_id", "session_id"}
    saved = {
        key: value
        for key, value in payload.items()
        if key.lower() not in excluded_keys and key != "STUDY_ID"
        and not key.lower().startswith("prolific_")
    }
    pid = validated_prolific_pid(payload.get("prolific_pid"))
    consent = payload.get("consent") or {}
    if pid and consent.get("agreed") and consent.get("prolific_id_recording_disclosed"):
        saved["prolific_pid"] = pid
    saved["response_id"] = response_id
    saved["status"] = status
    saved.setdefault("started_at_utc", now.isoformat())
    saved.setdefault("updated_at_utc", now.isoformat())
    saved.setdefault("revision", 1)
    if status == "completed":
        saved.setdefault("submitted_at_utc", saved["updated_at_utc"])
    json_text = json.dumps(saved, indent=2, ensure_ascii=False) + "\n"
    backend = storage_backend()
    if backend == "supabase":
        _write_to_supabase(saved)
        return StoredResponse(response_id, json_text, backend)

    output_dir = response_directory()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{response_id}.json"
    path.write_text(json_text, encoding="utf-8")
    return StoredResponse(response_id, json_text, backend, path)

