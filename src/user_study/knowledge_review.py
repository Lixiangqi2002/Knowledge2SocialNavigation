"""Client for evidence-linked general and idea-specific knowledge review."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib import error, request


def generate_knowledge_review(payload: dict[str, Any]) -> dict[str, Any]:
    base = os.environ.get(
        "KNOW2SOCNAV_REASONING_URL",
        "http://127.0.0.1:18770/generate-reasoning-chain",
    )
    endpoint = base.rsplit("/", 1)[0] + "/generate-knowledge-review"
    call = request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(call, timeout=240) as response:
            result = json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Knowledge generation failed ({exc.code}): {detail}") from exc
    except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Knowledge generation failed: {exc}") from exc
    if not isinstance(result, dict) or not isinstance(result.get("ideas"), list):
        raise ValueError("The knowledge service returned an invalid response")
    return result
