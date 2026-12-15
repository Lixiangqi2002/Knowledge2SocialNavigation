"""Persist one questionnaire response without treating an ephemeral disk as durable."""

from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import uuid4


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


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


def _write_to_supabase(saved: dict[str, Any]) -> None:
    project_url = os.environ.get("KNOW2SOCNAV_SUPABASE_URL", "").strip().rstrip("/")
    secret_key = os.environ.get("KNOW2SOCNAV_SUPABASE_SECRET_KEY", "").strip()
    if not project_url.startswith("https://") or not secret_key:
        raise ResponseStorageError("The secure response store is not configured.")

    row = {
        "response_id": saved["response_id"],
        # The existing database column is required, but must not contain a Prolific ID.
        "participant_id": "anonymous",
        "image_id": saved["image_id"],
        "submitted_at_utc": saved["submitted_at_utc"],
        "payload": saved,
    }
    request = Request(
        f"{project_url}/rest/v1/questionnaire_responses",
        data=json.dumps(row, ensure_ascii=False).encode("utf-8"),
        headers={
            "apikey": secret_key,
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=20) as response:
            if response.status not in {200, 201}:
                raise ResponseStorageError("The secure response store did not confirm the submission.")
            result = json.load(response)
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        # A previous insert may have succeeded before a connection failed.
        # Confirm an identical row; never overwrite one submission with another.
        lookup = Request(
            f"{project_url}/rest/v1/questionnaire_responses"
            f"?response_id=eq.{quote(saved['response_id'], safe='')}"
            "&select=response_id,payload",
            headers={"apikey": secret_key, "Accept": "application/json"},
            method="GET",
        )
        try:
            with urlopen(lookup, timeout=20) as response:
                rows = json.load(response)
            if isinstance(rows, list) and len(rows) == 1:
                existing = rows[0].get("payload", {})
                incoming = dict(saved)
                if isinstance(existing, dict):
                    existing = dict(existing)
                    existing.pop("submitted_at_utc", None)
                    incoming.pop("submitted_at_utc", None)
                    if existing == incoming:
                        return
        except (HTTPError, URLError, TimeoutError, ValueError):
            pass
        # Do not include the response body: it can contain private data.
        raise ResponseStorageError(
            "The secure response store did not confirm the submission. Please try again."
        ) from exc
    if (
        not isinstance(result, list)
        or len(result) != 1
        or result[0].get("response_id") != saved["response_id"]
    ):
        raise ResponseStorageError("The secure response store did not confirm the submission.")


def save_response(
    payload: dict[str, Any], *, response_id: str | None = None
) -> StoredResponse:
    now = datetime.now(timezone.utc)
    response_id = response_id or uuid4().hex
    # Do not persist platform identifiers, even if an older caller supplies them.
    excluded_keys = {"participant_id", "session_id"}
    saved = {
        key: value
        for key, value in payload.items()
        if key.lower() not in excluded_keys and not key.lower().startswith("prolific_")
    }
    saved["response_id"] = response_id
    saved["submitted_at_utc"] = now.isoformat()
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

