"""Client for a live retrieval-grounded reasoning chain."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any
from urllib import error, request


class HttpReasoningChainGenerator:
    def __init__(self, endpoint: str, timeout_seconds: float = 180.0) -> None:
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        *,
        image_id: str,
        scene_state: dict[str, Any],
        scene_summary: str,
        robot_task: str,
        scopes: list[dict[str, Any]],
        generation_knowledge: list[dict[str, Any]] | None = None,
        evidence_count: int = 10,
        supplied_knowledge_only: bool = False,
    ) -> dict[str, Any]:
        body = json.dumps(
            {
                "image_id": image_id,
                "scene_state": scene_state,
                "scene_summary": scene_summary,
                "robot_task": robot_task,
                "scopes": scopes,
                "generation_knowledge": generation_knowledge or [],
                "evidence_count": evidence_count,
                "supplied_knowledge_only": supplied_knowledge_only,
            },
            ensure_ascii=False,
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
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Reasoning-chain generation failed ({exc.code}): {detail}"
            ) from exc
        except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Reasoning-chain generation failed: {exc}") from exc

        if not isinstance(payload, dict) or not isinstance(
            payload.get("reasoning_chain"), dict
        ):
            raise ValueError("The reasoning service must return a reasoning chain")
        return {
            "reasoning_chain": payload["reasoning_chain"],
            "evidence": payload.get("evidence", []),
            "retrieval": payload.get("retrieval", {}),
            "generation": payload.get("generation", {}),
        }

    def generate_scopes(
        self,
        *,
        image_id: str,
        scene_state: dict[str, Any],
        scene_summary: str,
        robot_task: str,
        scopes: list[dict[str, Any]],
        generation_knowledge: list[dict[str, Any]] | None = None,
        evidence_count: int = 10,
        supplied_knowledge_only: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Yield one complete scope whenever the remote service finishes it."""
        body = json.dumps(
            {
                "image_id": image_id,
                "scene_state": scene_state,
                "scene_summary": scene_summary,
                "robot_task": robot_task,
                "scopes": scopes,
                "generation_knowledge": generation_knowledge or [],
                "evidence_count": evidence_count,
                "supplied_knowledge_only": supplied_knowledge_only,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        endpoint = os.environ.get(
            "KNOW2SOCNAV_REASONING_STREAM_URL",
            self.endpoint.replace(
                "/generate-reasoning-chain", "/generate-reasoning-scopes"
            ),
        ).strip()
        call = request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(call, timeout=self.timeout_seconds) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise ValueError(
                            "The reasoning stream returned an invalid event"
                        )
                    yield event
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Reasoning-chain generation failed ({exc.code}): {detail}"
            ) from exc
        except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Reasoning-chain generation failed: {exc}") from exc


def build_reasoning_chain_generator() -> HttpReasoningChainGenerator:
    endpoint = os.environ.get(
        "KNOW2SOCNAV_REASONING_URL",
        "http://127.0.0.1:18770/generate-reasoning-chain",
    ).strip()
    if not endpoint:
        raise ValueError("KNOW2SOCNAV_REASONING_URL cannot be empty")
    timeout = float(os.environ.get("KNOW2SOCNAV_REASONING_TIMEOUT", "180"))
    return HttpReasoningChainGenerator(endpoint, timeout_seconds=timeout)
