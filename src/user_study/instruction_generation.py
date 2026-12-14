"""Client for live retrieval-grounded instruction generation."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib import error, request

from .models import InstructionCandidate


class HttpInstructionGenerator:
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
        knowledge: list[dict[str, str]],
        instruction_count: int = 6,
    ) -> dict[str, Any]:
        body = json.dumps(
            {
                "image_id": image_id,
                "scene_state": scene_state,
                "scene_summary": scene_summary,
                "robot_task": robot_task,
                "knowledge": knowledge,
                "instruction_count": instruction_count,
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
                f"Instruction generation failed ({exc.code}): {detail}"
            ) from exc
        except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Instruction generation failed: {exc}") from exc

        if not isinstance(payload, dict) or not isinstance(
            payload.get("instructions"), list
        ):
            raise ValueError(
                "The instruction service must return an instruction list"
            )
        instructions = [
            InstructionCandidate.from_dict(item).to_dict()
            for item in payload["instructions"]
        ]
        return {
            "instructions": instructions,
            "evidence": payload.get("evidence", []),
            "retrieval": payload.get("retrieval", {}),
            "generation": payload.get("generation", {}),
        }


def build_instruction_generator() -> HttpInstructionGenerator:
    endpoint = os.environ.get(
        "KNOW2SOCNAV_INSTRUCTION_URL",
        "http://127.0.0.1:18770/generate-instructions",
    ).strip()
    if not endpoint:
        raise ValueError("KNOW2SOCNAV_INSTRUCTION_URL cannot be empty")
    timeout = float(os.environ.get("KNOW2SOCNAV_INSTRUCTION_TIMEOUT", "180"))
    return HttpInstructionGenerator(endpoint, timeout_seconds=timeout)
