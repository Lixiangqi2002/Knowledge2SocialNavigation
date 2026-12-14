"""Small data models shared by the questionnaire and retrieval adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class KnowledgeCandidate:
    knowledge_id: str
    text: str
    proposed_condition: str
    provenance: str = ""
    retrieval_rank: int | None = None
    retrieval_distance: float | None = None
    source_text_unit_id: str = ""
    source_group_id: str = ""
    source_type: str = ""
    source_name: str = ""
    record_type: str = ""
    ontology_type: str = ""
    retrieval_path: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "KnowledgeCandidate":
        knowledge_id = str(value.get("knowledge_id", "")).strip()
        text = str(value.get("text", "")).strip()
        proposed_condition = str(value.get("proposed_condition", "")).strip()
        if not knowledge_id or not text:
            raise ValueError("A knowledge candidate needs knowledge_id and text")
        return cls(
            knowledge_id=knowledge_id,
            text=text,
            proposed_condition=proposed_condition,
            provenance=str(value.get("provenance", "")).strip(),
            retrieval_rank=(
                int(value["retrieval_rank"])
                if value.get("retrieval_rank") is not None
                else None
            ),
            retrieval_distance=(
                float(value["retrieval_distance"])
                if value.get("retrieval_distance") is not None
                else None
            ),
            source_text_unit_id=str(value.get("source_text_unit_id", "")).strip(),
            source_group_id=str(value.get("source_group_id", "")).strip(),
            source_type=str(value.get("source_type", "")).strip(),
            source_name=str(value.get("source_name", "")).strip(),
            record_type=str(value.get("record_type", "")).strip(),
            ontology_type=str(value.get("ontology_type", "")).strip(),
            retrieval_path=tuple(
                str(item) for item in value.get("retrieval_path", [])
            ),
        )

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class InstructionCandidate:
    instruction_id: str
    instruction_type: str
    text: str
    evidence_ids: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "InstructionCandidate":
        instruction_id = str(value.get("instruction_id", "")).strip()
        instruction_type = str(value.get("instruction_type", "")).strip()
        text = str(value.get("text", "")).strip()
        if not instruction_id or not instruction_type or not text:
            raise ValueError(
                "An instruction candidate needs an ID, type, and text"
            )
        return cls(
            instruction_id=instruction_id,
            instruction_type=instruction_type,
            text=text,
            evidence_ids=tuple(
                str(item).strip()
                for item in value.get("evidence_ids", [])
                if str(item).strip()
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

