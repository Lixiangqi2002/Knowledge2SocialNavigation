"""Replaceable retrieval backends for the questionnaire."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Protocol, Sequence
from urllib import error, request

from .models import KnowledgeCandidate


class KnowledgeRetriever(Protocol):
    def retrieve(
        self,
        *,
        image_id: str,
        scene_state: dict[str, Any],
        robot_task: str,
        top_k: int,
        scene_summary: str = "",
    ) -> list[KnowledgeCandidate]: ...


class DemoKnowledgeRetriever:
    """Read fixed candidates for interface development without a KG service."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def retrieve(
        self,
        *,
        image_id: str,
        scene_state: dict[str, Any],
        robot_task: str,
        top_k: int,
        scene_summary: str = "",
    ) -> list[KnowledgeCandidate]:
        del scene_state, robot_task, scene_summary
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        values = payload.get(image_id, payload.get("default", []))
        if not isinstance(values, list):
            raise ValueError(f"Invalid demo candidates for {image_id}")
        return [KnowledgeCandidate.from_dict(item) for item in values[:top_k]]


class HttpKnowledgeRetriever:
    """Call a remote adapter that returns candidates without generating an answer."""

    def __init__(self, endpoint: str, timeout_seconds: float = 30.0) -> None:
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.last_metadata: dict[str, Any] = {}

    def retrieve(
        self,
        *,
        image_id: str,
        scene_state: dict[str, Any],
        robot_task: str,
        top_k: int,
        scene_summary: str = "",
    ) -> list[KnowledgeCandidate]:
        body = json.dumps(
            {
                "image_id": image_id,
                "scene_state": scene_state,
                "scene_summary": scene_summary,
                "robot_task": robot_task,
                "top_k": top_k,
            }
        ).encode("utf-8")
        call = request.Request(
            self.endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(call, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Knowledge retrieval failed: {exc}") from exc
        values: Sequence[dict[str, Any]]
        if isinstance(payload, list):
            values = payload
        elif isinstance(payload, dict) and isinstance(payload.get("candidates"), list):
            values = payload["candidates"]
            metadata = payload.get("retrieval", {})
            self.last_metadata = metadata if isinstance(metadata, dict) else {}
        else:
            raise ValueError("The retrieval service must return a candidate list")
        return [KnowledgeCandidate.from_dict(item) for item in values[:top_k]]


def build_retriever(sample_data_dir: Path) -> KnowledgeRetriever:
    mode = os.environ.get("KNOW2SOCNAV_RETRIEVAL_MODE", "live").strip().lower()
    if mode == "demo":
        return DemoKnowledgeRetriever(sample_data_dir / "knowledge_candidates.json")
    if mode != "live":
        raise ValueError(
            "KNOW2SOCNAV_RETRIEVAL_MODE must be 'live' or 'demo'"
        )
    endpoint = os.environ.get(
        "KNOW2SOCNAV_RETRIEVAL_URL",
        "http://127.0.0.1:18770/retrieve",
    ).strip()
    if not endpoint:
        raise ValueError("KNOW2SOCNAV_RETRIEVAL_URL cannot be empty in live mode")
    timeout = float(os.environ.get("KNOW2SOCNAV_RETRIEVAL_TIMEOUT", "30"))
    return HttpKnowledgeRetriever(endpoint, timeout_seconds=timeout)

