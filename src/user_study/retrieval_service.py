"""Retrieve graph records and generate grounded high-level instructions.

The service reads the same processed GraphRAG index as the scene DRIFT
pipeline. Raw retrieval remains available at ``/retrieve``. The instruction
endpoint keeps the raw records as evidence and asks a text model to generate
short participant-facing action candidates.
"""

from __future__ import annotations

from collections import defaultdict
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib import error, request

import lancedb
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import OpenAIError
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX_DIR = ROOT / "src/kg_core/kg_raw/index"
GRAPH_SCOPE = "full_candidate_paper_episode"
RETRIEVAL_POLICY_VERSION = "combined-direct-first-v1"
EPISODE_RECORD = re.compile(
    r"^Episode candidate knowledge (?P<knowledge_id>[^:]+): "
    r"(?P<statement>.*?) Supporting episode IDs:",
    re.S,
)
ENTITY_LABEL = re.compile(r"(?:^|; )label: (.*?)(?:; description:|$)")
ENTITY_DESCRIPTION = re.compile(r"; description: (.*?); source:")
ENTITY_SOURCE = re.compile(r"; source: (.*?); source unit/knowledge:")
RELATION_KIND = re.compile(r"^\[([^;\]]+)")
RELATION_PENALTIES = {
    "source_relation": 0.02,
    "candidate_attachment_MERGE": 0.03,
    "paper_concept_member": 0.04,
    "candidate_attachment_LINK": 0.06,
    "candidate_hierarchy": 0.08,
}


class RetrievalRequest(BaseModel):
    image_id: str = ""
    scene_state: dict[str, Any] = Field(default_factory=dict)
    scene_summary: str = ""
    robot_task: str
    top_k: int = Field(default=5, ge=1, le=20)


class ReasoningChainGenerationRequest(BaseModel):
    image_id: str = ""
    scene_state: dict[str, Any] = Field(default_factory=dict)
    scene_summary: str = ""
    robot_task: str
    scopes: list[dict[str, Any]] = Field(default_factory=list)
    generation_knowledge: list[dict[str, Any]] = Field(default_factory=list)
    evidence_count: int = Field(default=10, ge=4, le=20)


class InstructionGenerationRequest(BaseModel):
    image_id: str = ""
    scene_state: dict[str, Any] = Field(default_factory=dict)
    scene_summary: str = ""
    robot_task: str
    independent_reasoning: dict[str, Any] = Field(default_factory=dict)
    reasoning_reviews: dict[str, Any] = Field(default_factory=dict)
    evidence_count: int = Field(default=10, ge=4, le=20)
    instruction_count: int = Field(default=6, ge=4, le=10)


def build_query_text(payload: RetrievalRequest) -> str:
    scene_text = payload.scene_summary.strip()
    if not scene_text and payload.scene_state:
        scene_text = json.dumps(payload.scene_state, ensure_ascii=False)
    if not scene_text:
        raise ValueError("The reviewed scene state is empty")
    task = payload.robot_task.strip()
    if not task:
        raise ValueError("The robot task is empty")
    return f"Reviewed scene state:\n{scene_text}\n\nRobot task:\n{task}"


def first_match(pattern: re.Pattern[str], text: str, default: str = "") -> str:
    match = pattern.search(text)
    return match.group(1).strip() if match else default


class CombinedGraphCandidateIndex:
    """Search graph records and expand through the combined graph edges."""

    def __init__(self) -> None:
        self.index_dir = Path(
            os.environ.get("KNOW2SOCNAV_GRAPHRAG_INDEX", DEFAULT_INDEX_DIR)
        ).resolve()
        self.embedding_url = os.environ.get(
            "KNOW2SOCNAV_EMBEDDING_URL",
            "http://127.0.0.1:8767/v1/embeddings",
        ).strip()
        self.embedding_model = os.environ.get(
            "KNOW2SOCNAV_EMBEDDING_MODEL",
            "local-minilm-l6-v2",
        )
        self.local_embedding_model_path = Path(
            os.environ.get(
                "KNOW2SOCNAV_LOCAL_EMBEDDING_MODEL",
                ROOT / "src/config/models/embeddings/weights/all-MiniLM-L6-v2",
            )
        )
        self._local_embedding_model: Any | None = None
        self.embedding_timeout = float(
            os.environ.get("KNOW2SOCNAV_EMBEDDING_TIMEOUT", "30")
        )
        self.search_limit = int(
            os.environ.get("KNOW2SOCNAV_RETRIEVAL_POOL", "300")
        )

        output = self.index_dir / "output"
        vector_path = output / "lancedb"
        required = (
            vector_path,
            output / "entities.parquet",
            output / "relationships.parquet",
            output / "text_units.parquet",
            output / "documents.parquet",
            output / "community_reports.parquet",
        )
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "The combined GraphRAG index is incomplete: " + ", ".join(missing)
            )

        database = lancedb.connect(vector_path)
        self.entity_table = database.open_table("entity_description")
        self.text_table = database.open_table("text_unit_text")
        self._load_graph(output)

    def _load_graph(self, output: Path) -> None:
        entities = pd.read_parquet(
            output / "entities.parquet",
            columns=["id", "human_readable_id", "title", "type", "description"],
        )
        text_units = pd.read_parquet(
            output / "text_units.parquet",
            columns=[
                "id",
                "human_readable_id",
                "text",
                "document_id",
                "entity_ids",
            ],
        )
        documents = pd.read_parquet(
            output / "documents.parquet", columns=["id", "title"]
        )
        relationships = pd.read_parquet(
            output / "relationships.parquet",
            columns=["human_readable_id", "source", "target", "description"],
        )

        self.entity_by_id: dict[str, dict[str, Any]] = {}
        self.entity_by_title: dict[str, dict[str, Any]] = {}
        for row in entities.itertuples(index=False):
            description = str(row.description)
            record = {
                "index_id": str(row.id),
                "human_readable_id": int(row.human_readable_id),
                "title": str(row.title),
                "type": str(row.type),
                "description": description,
                "label": first_match(ENTITY_LABEL, description, str(row.title)),
                "record_description": first_match(
                    ENTITY_DESCRIPTION, description, description
                ),
                "source_name": first_match(ENTITY_SOURCE, description),
            }
            self.entity_by_id[record["index_id"]] = record
            self.entity_by_title[record["title"]] = record

        document_titles = {
            str(row.id): str(row.title)
            for row in documents.itertuples(index=False)
        }
        self.episode_by_text_id: dict[str, dict[str, Any]] = {}
        self.text_entities: dict[str, list[str]] = {}
        for row in text_units.itertuples(index=False):
            text_id = str(row.id)
            self.text_entities[text_id] = [str(value) for value in row.entity_ids]
            match = EPISODE_RECORD.match(str(row.text))
            if not match:
                continue
            document_title = document_titles.get(str(row.document_id), "")
            self.episode_by_text_id[text_id] = {
                "index_id": text_id,
                "human_readable_id": int(row.human_readable_id),
                "knowledge_id": match.group("knowledge_id"),
                "statement": match.group("statement").strip(),
                "original_text": str(row.text),
                "source_group_id": document_title.removeprefix("episode_group:"),
                "entity_ids": self.text_entities[text_id],
            }

        self.adjacency: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.relationship_count = 0
        self.relation_counts: dict[str, int] = defaultdict(int)
        for row in relationships.itertuples(index=False):
            description = str(row.description)
            kind_match = RELATION_KIND.match(description)
            kind = kind_match.group(1) if kind_match else ""
            if kind not in RELATION_PENALTIES:
                continue
            relation = {
                "edge_id": int(row.human_readable_id),
                "source": str(row.source),
                "target": str(row.target),
                "kind": kind,
                "description": description,
            }
            self.relationship_count += 1
            self.relation_counts[kind] += 1
            self.adjacency[relation["source"]].append(relation)
            self.adjacency[relation["target"]].append(relation)

    def _embed(self, text: str) -> list[float]:
        if not self.embedding_url:
            if self._local_embedding_model is None:
                from sentence_transformers import SentenceTransformer

                self._local_embedding_model = SentenceTransformer(
                    str(self.local_embedding_model_path)
                )
            vector = self._local_embedding_model.encode(
                [text], normalize_embeddings=True
            )[0]
            return [float(value) for value in vector]

        body = json.dumps(
            {"model": self.embedding_model, "input": text}
        ).encode("utf-8")
        call = request.Request(
            self.embedding_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(call, timeout=self.embedding_timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Embedding request failed: {exc}") from exc
        try:
            return [float(value) for value in payload["data"][0]["embedding"]]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError("Embedding service returned an invalid response") from exc

    def _expand_entity_scores(
        self,
        seed_scores: dict[str, float],
        seed_paths: dict[str, list[str]],
    ) -> tuple[dict[str, float], dict[str, list[str]]]:
        scores = dict(seed_scores)
        paths = dict(seed_paths)
        frontier = sorted(scores.items(), key=lambda item: item[1])[:120]
        for _ in range(2):
            proposed: dict[str, tuple[float, list[str]]] = {}
            for title, score in frontier:
                for relation in self.adjacency.get(title, []):
                    other = (
                        relation["target"]
                        if relation["source"] == title
                        else relation["source"]
                    )
                    entity = self.entity_by_title.get(other)
                    if not entity or entity["type"] == "PaperEvidence":
                        continue
                    candidate_score = score + RELATION_PENALTIES[relation["kind"]]
                    if candidate_score >= scores.get(other, float("inf")):
                        continue
                    candidate_path = paths.get(title, []) + [relation["kind"]]
                    previous = proposed.get(other)
                    if previous is None or candidate_score < previous[0]:
                        proposed[other] = (candidate_score, candidate_path)
            if not proposed:
                break
            frontier = []
            for title, (score, path) in sorted(
                proposed.items(), key=lambda item: item[1][0]
            )[:1200]:
                if score < scores.get(title, float("inf")):
                    scores[title] = score
                    paths[title] = path
                    frontier.append((title, score))
            frontier = frontier[:350]
        return scores, paths

    def _paper_candidates(
        self, scores: dict[str, float], paths: dict[str, list[str]]
    ) -> list[dict[str, Any]]:
        candidates = []
        for title, score in scores.items():
            entity = self.entity_by_title[title]
            if entity["type"] == "PaperEvidence" or entity["source_name"] == "Episode":
                continue
            text = entity["record_description"]
            if entity["label"].casefold() not in text.casefold():
                text = f"{entity['label']}: {text}"
            candidates.append(
                {
                    "knowledge_id": title,
                    "text": text,
                    "proposed_condition": "",
                    "provenance": entity["description"],
                    "retrieval_distance": score,
                    "source_text_unit_id": "",
                    "source_group_id": "",
                    "source_type": "Paper",
                    "source_name": entity["source_name"],
                    "record_type": "entity",
                    "ontology_type": entity["type"],
                    "retrieval_path": paths.get(title, []),
                }
            )
        return sorted(candidates, key=lambda item: item["retrieval_distance"])

    def _episode_candidates(
        self,
        text_scores: dict[str, float],
        entity_scores: dict[str, float],
        entity_paths: dict[str, list[str]],
    ) -> list[dict[str, Any]]:
        candidates = []
        for text_id, record in self.episode_by_text_id.items():
            direct_score = text_scores.get(text_id, float("inf"))
            linked: list[tuple[float, str]] = []
            for entity_id in record["entity_ids"]:
                entity = self.entity_by_id.get(entity_id)
                if entity and entity["title"] in entity_scores:
                    linked.append((entity_scores[entity["title"]] + 0.01, entity["title"]))
            linked_score, linked_title = min(linked, default=(float("inf"), ""))
            score = min(direct_score, linked_score)
            if score == float("inf"):
                continue
            path = [] if direct_score <= linked_score else entity_paths.get(linked_title, [])
            candidates.append(
                {
                    "knowledge_id": record["knowledge_id"],
                    "text": record["statement"],
                    "proposed_condition": "",
                    "provenance": record["original_text"],
                    "retrieval_distance": score,
                    "source_text_unit_id": text_id,
                    "source_group_id": record["source_group_id"],
                    "source_type": "Episode",
                    "source_name": "Episode",
                    "record_type": "text_unit",
                    "ontology_type": "EpisodeKnowledge",
                    "retrieval_path": path,
                }
            )
        return sorted(candidates, key=lambda item: item["retrieval_distance"])

    @staticmethod
    def _select_source_mix(
        paper: list[dict[str, Any]],
        episode: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        # Paper entities and Episode text units have different record
        # granularity. Prefer records matched directly by the query. Graph
        # neighbours remain available as a fallback, but an auxiliary LINK or
        # MERGE edge must not outrank a direct semantic match by itself.
        direct = [
            item for item in paper + episode if not item["retrieval_path"]
        ]
        expanded = [
            item for item in paper + episode if item["retrieval_path"]
        ]
        combined = sorted(
            direct, key=lambda item: item["retrieval_distance"]
        ) + sorted(expanded, key=lambda item: item["retrieval_distance"])
        selected = combined[:top_k]
        if top_k >= 2:
            for source_type, source_candidates in (
                ("Paper", paper),
                ("Episode", episode),
            ):
                direct_source_candidates = [
                    item
                    for item in source_candidates
                    if not item["retrieval_path"]
                ]
                if source_candidates and not any(
                    item["source_type"] == source_type for item in selected
                ):
                    # Do not add a graph-neighbour record only to satisfy a
                    # source quota. This mirrors the Step 1 prompt rule that an
                    # unrelated Paper or Episode record must not be forced.
                    if not direct_source_candidates:
                        continue
                    selected[-1] = direct_source_candidates[0]
                    selected = sorted(
                        {item["knowledge_id"]: item for item in selected}.values(),
                        key=lambda item: item["retrieval_distance"],
                    )
        return selected[:top_k]

    def retrieve(self, payload: RetrievalRequest) -> dict[str, Any]:
        started = time.perf_counter()
        query_text = build_query_text(payload)
        vector = self._embed(query_text)
        pool_size = max(self.search_limit, payload.top_k * 40)
        entity_rows = self.entity_table.search(vector).limit(pool_size).to_pandas()
        text_rows = self.text_table.search(vector).limit(pool_size).to_pandas()

        entity_scores: dict[str, float] = {}
        entity_paths: dict[str, list[str]] = {}
        for row in entity_rows.to_dict("records"):
            entity = self.entity_by_id.get(str(row["id"]))
            if not entity or entity["type"] == "PaperEvidence":
                continue
            title = entity["title"]
            distance = float(row["_distance"])
            if distance < entity_scores.get(title, float("inf")):
                entity_scores[title] = distance
                entity_paths[title] = []

        text_scores = {
            str(row["id"]): float(row["_distance"])
            for row in text_rows.to_dict("records")
            if str(row["id"]) in self.episode_by_text_id
        }
        for text_id, distance in text_scores.items():
            for entity_id in self.episode_by_text_id[text_id]["entity_ids"]:
                entity = self.entity_by_id.get(entity_id)
                if not entity or entity["type"] == "PaperEvidence":
                    continue
                title = entity["title"]
                candidate_score = distance + 0.01
                if candidate_score < entity_scores.get(title, float("inf")):
                    entity_scores[title] = candidate_score
                    entity_paths[title] = []

        entity_scores, entity_paths = self._expand_entity_scores(
            entity_scores, entity_paths
        )
        paper = self._paper_candidates(entity_scores, entity_paths)
        episode = self._episode_candidates(
            text_scores, entity_scores, entity_paths
        )
        candidates = self._select_source_mix(paper, episode, payload.top_k)
        if len(candidates) < payload.top_k:
            raise RuntimeError(
                f"The combined graph returned only {len(candidates)} candidate records"
            )
        for rank, candidate in enumerate(candidates, start=1):
            candidate["retrieval_rank"] = rank
            candidate["retrieval_distance"] = round(
                float(candidate["retrieval_distance"]), 6
            )

        source_counts: dict[str, int] = defaultdict(int)
        for candidate in candidates:
            source_counts[candidate["source_type"]] += 1
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        return {
            "candidates": candidates,
            "retrieval": {
                "backend": "combined_graphrag_record_retrieval",
                "graph_scope": GRAPH_SCOPE,
                "index_root": str(self.index_dir),
                "embedding_model": self.embedding_model,
                "query_text": query_text,
                "requested_top_k": payload.top_k,
                "candidate_pool_size": len(paper) + len(episode),
                "seed_entity_count": len(entity_rows),
                "expanded_entity_count": len(entity_scores),
                "source_counts": dict(source_counts),
                "elapsed_ms": elapsed_ms,
                "generation_used": False,
                "retrieval_policy_version": RETRIEVAL_POLICY_VERSION,
            },
        }


app = FastAPI(title="Know2SocNav combined-graph retrieval", version="0.2.0")
candidate_index = CombinedGraphCandidateIndex()


REASONING_CHAIN_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning_chain": {
            "type": "object",
            "properties": {
                "chain_id": {"type": "string"},
                "scene_facts": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 16,
                    "items": {
                        "type": "object",
                        "properties": {
                            "fact_id": {"type": "string"},
                            "text": {"type": "string"},
                            "person_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "temporal_status": {
                                "type": "string",
                                "enum": [
                                    "current",
                                    "possible_next",
                                    "scene_context",
                                ],
                            },
                        },
                        "required": [
                            "fact_id",
                            "text",
                            "person_ids",
                            "temporal_status",
                        ],
                        "additionalProperties": False,
                    },
                },
                "reasoning_steps": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "step_id": {"type": "string"},
                            "scope_type": {
                                "type": "string",
                                "enum": ["scene", "person", "group"],
                            },
                            "scope_ids": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 1,
                                "items": {"type": "string"},
                            },
                            "scene_fact_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "condition": {"type": "string"},
                            "general_guidance": {
                                "type": "string",
                                "minLength": 20,
                                "description": (
                                    "One to three reusable social rules or "
                                    "navigation principles in everyday "
                                    "language. They must be supported by the "
                                    "retrieved graph evidence for this scope. "
                                    "Never put an evidence ID or citation here."
                                ),
                            },
                            "evidence_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "why_it_matters": {"type": "string"},
                            "social_expectation": {"type": "string"},
                            "navigation_principle": {"type": "string"},
                        },
                        "required": [
                            "step_id",
                            "scope_type",
                            "scope_ids",
                            "scene_fact_ids",
                            "condition",
                            "general_guidance",
                            "evidence_ids",
                            "why_it_matters",
                            "social_expectation",
                            "navigation_principle",
                        ],
                        "additionalProperties": False,
                    },
                },
                "overall_reasoning": {"type": "string"},
                "used_person_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": [
                "chain_id",
                "scene_facts",
                "reasoning_steps",
                "overall_reasoning",
                "used_person_ids",
            ],
            "additionalProperties": False,
        }
    },
    "required": ["reasoning_chain"],
    "additionalProperties": False,
}

INSTRUCTION_SCHEMA = {
    "type": "object",
    "properties": {
        "instructions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "instruction_id": {"type": "string"},
                    "instruction_type": {
                        "type": "string",
                        "enum": ["motion", "communication", "coordination"],
                    },
                    "text": {"type": "string"},
                    "system_category": {
                        "type": "string",
                        "enum": [
                            "preferred",
                            "acceptable",
                            "not_applicable",
                            "not_suitable",
                        ],
                    },
                    "system_reason": {"type": "string"},
                    "evidence_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "instruction_id",
                    "instruction_type",
                    "text",
                    "system_category",
                    "system_reason",
                    "evidence_ids",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["instructions"],
    "additionalProperties": False,
}


def generate_reasoning_chain(
    payload: ReasoningChainGenerationRequest,
) -> dict[str, Any]:
    """Retrieve by scene, person, and group, then build one reasoning chain."""
    started = time.perf_counter()
    scopes = payload.scopes or [
        {
            "scope_id": "scene",
            "scope_type": "scene",
            "member_ids": [],
            "text": payload.scene_summary,
        }
    ]
    per_scope_count = 3 if len(scopes) <= 10 else 2
    retrieval_pool_count = max(15, per_scope_count * 5)

    def guidance_rank(candidate: dict[str, Any]) -> tuple[float, float]:
        """Prefer reusable norms over records that only name a concept."""
        text = str(candidate.get("text", "")).casefold()
        positive_terms = (
            " should ",
            " must ",
            "avoid ",
            "respect ",
            "maintain ",
            "keep safe distance",
            "personal space",
            "social etiquette",
            "social norm",
            "right of way",
            "yield ",
            "comfort",
            "ongoing conversation",
            "intrud",
            "hinder",
            "interfer",
            "cut through",
            "passing distance",
        )
        weak_terms = (
            "unresolved consideration",
            "not a recommendation",
            "not as a general recommendation",
            "not a validated policy",
            "not a demonstrated",
            "describes an evaluation",
            "reported robot action",
        )
        positive_count = sum(
            term in f" {text}" for term in positive_terms
        )
        adjustment = -0.16 if positive_count else 0.0
        adjustment -= 0.025 * min(2, max(0, positive_count - 1))
        adjustment += 0.18 * sum(term in text for term in weak_terms)
        if any(
            phrase in text
            for phrase in (
                "a robot depicted",
                "a robot operating in a hospital",
                "the setting of the example",
                "is a robot task described",
            )
        ):
            adjustment += 0.12
        distance = float(candidate.get("retrieval_distance", 1.0))
        return (distance + adjustment, distance)

    scope_results: list[dict[str, Any]] = []
    for scope in scopes:
        scope_text = str(scope.get("text", "")).strip()
        if not scope_text:
            continue
        fact_result = candidate_index.retrieve(
            RetrievalRequest(
                image_id=payload.image_id,
                scene_state={},
                scene_summary=scope_text,
                robot_task=payload.robot_task,
                top_k=retrieval_pool_count,
            )
        )
        guidance_query = str(
            scope.get("retrieval_query", scope_text)
        ).strip()
        guidance_result = candidate_index.retrieve(
            RetrievalRequest(
                image_id=payload.image_id,
                scene_state={},
                scene_summary=guidance_query,
                robot_task=(
                    "Navigate through the shared space while respecting "
                    "nearby people."
                ),
                top_k=retrieval_pool_count,
            )
        )
        all_candidates_by_id = {
            str(candidate["knowledge_id"]): candidate
            for candidate in (
                *guidance_result["candidates"],
                *fact_result["candidates"],
            )
        }
        candidate_order = sorted(
            all_candidates_by_id.values(), key=guidance_rank
        )
        selected_candidates: list[dict[str, Any]] = []
        selected_ids: set[str] = set()
        for candidate in candidate_order:
            knowledge_id = str(candidate["knowledge_id"])
            if knowledge_id in selected_ids:
                continue
            selected_ids.add(knowledge_id)
            selected_candidates.append(candidate)
            if len(selected_candidates) >= per_scope_count:
                break
        for source_type in ("Paper", "Episode"):
            if any(
                item.get("source_type") == source_type
                for item in selected_candidates
            ):
                continue
            replacement = next(
                (
                    item
                    for item in candidate_order
                    if item.get("source_type") == source_type
                ),
                None,
            )
            if replacement is not None:
                selected_candidates[-1] = replacement
        scope_results.append(
            {
                "scope": scope,
                "candidates": selected_candidates,
                "fact_retrieval": fact_result["retrieval"],
                "guidance_retrieval": guidance_result["retrieval"],
            }
        )

    evidence_by_id: dict[str, dict[str, Any]] = {}
    evidence_order: list[str] = []
    for rank_index in range(per_scope_count):
        for scope_result in scope_results:
            scope = scope_result["scope"]
            candidates = scope_result["candidates"]
            if rank_index >= len(candidates):
                continue
            candidate = candidates[rank_index]
            knowledge_id = str(candidate["knowledge_id"])
            if knowledge_id not in evidence_by_id:
                evidence_by_id[knowledge_id] = {
                    **candidate,
                    "matched_scope_ids": [],
                    "matched_scope_types": [],
                }
                evidence_order.append(knowledge_id)
            selected = evidence_by_id.get(knowledge_id)
            if selected is None:
                continue
            scope_id = str(scope.get("scope_id", "scene"))
            scope_type = str(scope.get("scope_type", "scene"))
            if scope_id not in selected["matched_scope_ids"]:
                selected["matched_scope_ids"].append(scope_id)
            if scope_type not in selected["matched_scope_types"]:
                selected["matched_scope_types"].append(scope_type)

    live_evidence_ids = set(evidence_order)
    generation_knowledge_ids: list[str] = []
    for item in payload.generation_knowledge:
        knowledge_id = str(item.get("knowledge_id", "")).strip()
        knowledge_text = str(item.get("text", "")).strip()
        if not knowledge_id or not knowledge_text:
            continue
        generation_knowledge_ids.append(knowledge_id)
        if knowledge_id in evidence_by_id:
            evidence_by_id[knowledge_id]["also_used_for_stimulus_generation"] = True
            evidence_by_id[knowledge_id]["used_for_this_scene"] = bool(
                item.get("used_for_this_scene", False)
            )
            continue
        evidence_by_id[knowledge_id] = {
            "knowledge_id": knowledge_id,
            "text": knowledge_text,
            "proposed_condition": "",
            "provenance": "stimulus_generation",
            "source_type": "stimulus_generation",
            "source_name": str(item.get("source_name", "")),
            "record_type": str(item.get("record_type", "")),
            "ontology_type": str(item.get("ontology_type", "")),
            "retrieval_rank": None,
            "retrieval_distance": None,
            "retrieval_path": ["stimulus_generation"],
            "matched_scope_ids": [],
            "matched_scope_types": [],
            "also_used_for_stimulus_generation": True,
            "used_for_this_scene": bool(item.get("used_for_this_scene", False)),
        }
        evidence_order.append(knowledge_id)

    evidence = [evidence_by_id[knowledge_id] for knowledge_id in evidence_order]
    minimum_evidence = min(4, per_scope_count * len(scope_results))
    if len(evidence) < minimum_evidence:
        raise RuntimeError("Scoped retrieval returned too little graph evidence")
    retrieval_finished = time.perf_counter()
    scope_evidence_ids = {
        str(scope_result["scope"].get("scope_id", "scene")): [
            str(item["knowledge_id"])
            for item in scope_result["candidates"]
        ]
        for scope_result in scope_results
    }
    evidence_sections: list[str] = []
    for scope_result in scope_results:
        scope = scope_result["scope"]
        scope_id = str(scope.get("scope_id", "scene"))
        lines = [
            f"Guidance retrieved for scope {scope_id} "
            f"({scope.get('scope_type', 'scene')}):"
        ]
        lines.extend(
            f"[{item['knowledge_id']}] {item['text']}"
            for item in scope_result["candidates"]
        )
        evidence_sections.append("\n".join(lines))
    stimulus_only_evidence = [
        item
        for item in evidence
        if not item.get("matched_scope_ids")
    ]
    if stimulus_only_evidence:
        evidence_sections.append(
            "Additional knowledge recovered from stimulus generation:\n"
            + "\n".join(
                f"[{item['knowledge_id']}] {item['text']}"
                for item in stimulus_only_evidence
            )
        )
    evidence_text = "\n\n".join(evidence_sections)
    source_counts: dict[str, int] = defaultdict(int)
    for item in evidence:
        source_counts[str(item["source_type"])] += 1
    retrieval_metadata = {
        "backend": "combined_graphrag_scoped_record_retrieval",
        "graph_scope": GRAPH_SCOPE,
        "index_root": str(candidate_index.index_dir),
        "embedding_model": candidate_index.embedding_model,
        "requested_top_k": payload.evidence_count,
        "returned_evidence_count": len(evidence),
        "live_retrieved_evidence_count": len(live_evidence_ids),
        "stimulus_generation_knowledge_count": len(
            set(generation_knowledge_ids)
        ),
        "source_counts": dict(source_counts),
        "elapsed_ms": round((retrieval_finished - started) * 1000, 1),
        "generation_used": False,
        "retrieval_policy_version": RETRIEVAL_POLICY_VERSION,
        "scope_evidence_ids": scope_evidence_ids,
        "scope_queries": [
            {
                "scope_id": str(
                    result["scope"].get("scope_id", "scene")
                ),
                "scope_type": str(
                    result["scope"].get("scope_type", "scene")
                ),
                "member_ids": list(
                    result["scope"].get("member_ids", [])
                ),
                "retrieved_evidence_ids": [
                    item["knowledge_id"] for item in result["candidates"]
                ],
                "fact_query_elapsed_ms": result["fact_retrieval"].get(
                    "elapsed_ms"
                ),
                "guidance_query_elapsed_ms": result[
                    "guidance_retrieval"
                ].get("elapsed_ms"),
            }
            for result in scope_results
        ],
    }
    system = (
        "You construct one complete reasoning chain for a social-navigation user "
        "study. Read the complete reviewed scene state, the broad setting, the "
        "reviewed groups, any additional scene notes, and the robot task. Use as "
        "much decision-relevant information as possible without repeating the same "
        "point. Produce exactly one reasoning step for every supplied scope. This "
        "means one whole-scene step, one separate step for every reviewed Person ID, "
        "and one separate step for every confirmed group ID. A group step never "
        "replaces the separate steps for its members. Do not omit any supplied scope. "
        "A step can explain that a person has little effect on the current decision, "
        "but it must explain why. Group related details into complementary reasoning "
        "steps. The reasoning_steps object has one required property for every "
        "scope ID. Write each scope only in its matching property. "
        "A person step can discuss only its single Person ID. A multi-person point "
        "belongs to the whole-scene scope unless the participant confirmed a Group "
        "ID for those people. Every step must cite at least one evidence ID retrieved "
        "for that same scope. It can cite other evidence only as additional support. "
        "Use only scope IDs supplied in the request. Each step "
        "must connect reviewed scene facts, the key scene-grounded conditions, retrieved "
        "general guidance, an explanation, a social expectation, and a navigation "
        "principle. Keep these roles separate. For each step, the condition field "
        "must summarize only the smallest set of current and relevant possible-next "
        "facts that affects the decision for that scope. Do not copy every reviewed "
        "fact into the condition. The condition must not contain general guidance, "
        "a human expectation, or a robot response. The social_expectation field must "
        "state only what people may expect the robot to do or avoid. The "
        "navigation_principle field must state the robot's high-level response to the "
        "condition. It must not specify a geometric path or low-level control command. "
        "The condition is a current or possible-next situation, not a robot action. "
        "Conditions must use only facts stated in "
        "the reviewed scene input. Never invent a "
        "person, activity, group, position, movement, awareness state, object, or "
        "future event. Keep current facts and possible-next facts distinct. The "
        "chain must use a concrete possible-next fact when it can change clearance, "
        "interaction, awareness, or another part of the robot's judgement. The "
        "general guidance must state one to three reusable social rules or navigation "
        "principles. It must be supported directly by retrieved graph evidence assigned "
        "to that scope. Do not turn a scene fact into guidance. Do not write guidance "
        "from general language-model knowledge. Knowledge "
        "recovered from stimulus generation is additional graph evidence. It is "
        "not automatically correct for the reviewed scene. Use it only when the "
        "reviewed facts support the connection. Write the actual guidance in the "
        "general_guidance field. Never put a knowledge ID, evidence ID, citation, "
        "code, or short label in that field. When people are present in a scope, the "
        "guidance must address how the robot shares space with those people. A static "
        "object can affect clearance or access, but it must not replace the human and "
        "social part of the guidance. The whole-scene guidance must consider the "
        "reviewed people and groups. A person guidance must consider that person's "
        "reviewed role, activity, movement, attention, or interaction. A group guidance "
        "must consider the members' shared activity or movement. The evidence_ids field is the only "
        "place for IDs. Every "
        "evidence ID must exactly match a retrieved ID. Output social expectations and navigation "
        "principles, but do not output a concrete robot action or instruction. Write "
        "every participant-facing field for adults with no "
        "background in robotics, knowledge graphs, or formal reasoning. Use "
        "short sentences, everyday words, and direct descriptions. Do not mention "
        "retrieval, graphs, nodes, evidence IDs, formal conditions, or internal "
        "reasoning structure in participant-facing text. Preserve the meaning of "
        "the cited guidance. Make the steps complementary. Do not restate an open "
        "route, a person's position, or the same safety principle in several steps. "
        "Prefer specific movement, interaction, awareness, grouping, object, and "
        "spatial facts over repeated broad setting descriptions. Do not exceed sixteen "
        "steps. Keep each scene fact "
        "under 25 words, each condition under 30 words, and each explanation under 45 "
        "words. Keep each general guidance field under 75 words. Keep the overall reasoning under "
        "120 words."
    )
    reasoning_schema = json.loads(json.dumps(REASONING_CHAIN_SCHEMA))
    chain_schema = reasoning_schema["properties"]["reasoning_chain"]
    base_step_schema = json.loads(
        json.dumps(chain_schema["properties"]["reasoning_steps"]["items"])
    )
    for generated_field in ("step_id", "scope_type", "scope_ids"):
        base_step_schema["properties"].pop(generated_field, None)
        if generated_field in base_step_schema["required"]:
            base_step_schema["required"].remove(generated_field)
    step_properties: dict[str, Any] = {}
    required_step_properties: list[str] = []
    for scope in scopes:
        scope_id = str(scope.get("scope_id", "scene"))
        scope_step_schema = json.loads(json.dumps(base_step_schema))
        scope_step_schema["properties"]["evidence_ids"]["minItems"] = 1
        scope_step_schema["properties"]["evidence_ids"]["items"][
            "enum"
        ] = list(scope_evidence_ids[scope_id])
        step_properties[scope_id] = scope_step_schema
        required_step_properties.append(scope_id)
    chain_schema["properties"]["reasoning_steps"] = {
        "type": "object",
        "properties": step_properties,
        "required": required_step_properties,
        "additionalProperties": False,
    }

    from kg_core.llm import structured

    profile_name = os.environ.get(
        "KNOW2SOCNAV_REASONING_LLM_PROFILE", "gpt_oss_20b"
    )
    timeout = int(os.environ.get("KNOW2SOCNAV_REASONING_LLM_TIMEOUT", "180"))
    user = (
        "Return one complete reasoning chain.\n\n"
        "Available reasoning scopes:\n"
        f"{json.dumps(scopes, ensure_ascii=False)}\n\n"
        "Structured reviewed scene state:\n"
        f"{json.dumps(payload.scene_state, ensure_ascii=False)}\n\n"
        f"Readable reviewed scene summary:\n{payload.scene_summary}\n\n"
        f"Robot task:\n{payload.robot_task}\n\n"
        "The guidance list is grouped by the scope that retrieved it. The output "
        "schema gives every scope its own required reasoning_steps property and "
        "limits its evidence_ids to that scope. The list also "
        "includes knowledge recovered from the original stimulus generation.\n\n"
        f"Retrieved graph guidance:\n{evidence_text}"
    )
    response = structured(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        reasoning_schema,
        "questionnaire_reasoning_chain",
        max_output_tokens=6000,
        timeout=timeout,
        name=profile_name,
    )
    result: dict[str, Any] = json.loads(response.output_text)
    chain = result.get("reasoning_chain")
    if not isinstance(chain, dict):
        raise RuntimeError("The reasoning model did not return a reasoning chain")
    chain["chain_id"] = "RCHAIN1"
    facts = chain.get("scene_facts", [])
    raw_steps = chain.get("reasoning_steps", {})
    if not facts or not isinstance(raw_steps, dict) or not raw_steps:
        raise RuntimeError("The reasoning chain is incomplete")
    steps: list[dict[str, Any]] = []
    for step_index, scope in enumerate(scopes, 1):
        scope_id = str(scope.get("scope_id", "scene"))
        step = raw_steps.get(scope_id)
        if not isinstance(step, dict):
            raise RuntimeError(
                f"The reasoning chain is missing scope {scope_id}"
            )
        step["step_id"] = f"RS{step_index}"
        step["scope_type"] = str(scope.get("scope_type", "scene"))
        step["scope_ids"] = [scope_id]
        steps.append(step)
    chain["reasoning_steps"] = steps

    fact_ids = {str(item.get("fact_id", "")) for item in facts}
    scope_types = {
        str(scope.get("scope_id", "scene")): str(
            scope.get("scope_type", "scene")
        )
        for scope in scopes
    }
    required_scope_ids = {
        str(scope.get("scope_id", "")) for scope in scopes
    }
    required_person_ids = {
        str(scope.get("scope_id", ""))
        for scope in scopes
        if str(scope.get("scope_type", "scene")) == "person"
    }
    allowed_evidence_ids = {str(item["knowledge_id"]) for item in evidence}
    evidence_scopes = {
        str(item["knowledge_id"]): set(map(str, item["matched_scope_ids"]))
        for item in evidence
    }
    generated_scope_ids: list[str] = []
    for step in steps:
        step["scene_fact_ids"] = [
            value
            for value in map(str, step.get("scene_fact_ids", []))
            if value in fact_ids
        ]
        step["evidence_ids"] = [
            value
            for value in map(str, step.get("evidence_ids", []))
            if value in allowed_evidence_ids
        ]
        if not step["evidence_ids"]:
            raise RuntimeError("Every reasoning step needs graph evidence")
        step_scope_ids = list(map(str, step.get("scope_ids", [])))
        if not step_scope_ids or not set(step_scope_ids).issubset(scope_types):
            raise RuntimeError("A reasoning step refers to an unknown scope")
        if any(
            scope_types[scope_id] != str(step.get("scope_type", ""))
            for scope_id in step_scope_ids
        ):
            raise RuntimeError("A reasoning step mixes incompatible scope types")
        if len(step_scope_ids) != 1:
            raise RuntimeError("Every reasoning step must use exactly one scope")
        step_scope_id = step_scope_ids[0]
        scope_grounded_evidence_ids = [
            evidence_id
            for evidence_id in step["evidence_ids"]
            if step_scope_id in evidence_scopes.get(evidence_id, set())
        ]
        step["retrieved_evidence_ids"] = list(
            scope_evidence_ids.get(step_scope_id, [])
        )
        step["scope_grounded_evidence_ids"] = scope_grounded_evidence_ids
        step["scope_grounding_complete"] = bool(
            scope_grounded_evidence_ids
        )
        generated_scope_ids.append(step_scope_id)
    duplicate_scope_ids = sorted(
        {
            scope_id
            for scope_id in generated_scope_ids
            if generated_scope_ids.count(scope_id) > 1
        }
    )
    if duplicate_scope_ids:
        raise RuntimeError(
            "The reasoning chain contains repeated scopes: "
            + ", ".join(duplicate_scope_ids)
        )
    missing_scope_ids = sorted(required_scope_ids - set(generated_scope_ids))
    if missing_scope_ids:
        raise RuntimeError(
            "The reasoning chain does not include every supplied scope: "
            + ", ".join(missing_scope_ids)
        )
    chain["used_person_ids"] = sorted(required_person_ids)
    cross_scope_evidence_links = [
        {
            "step_id": str(step.get("step_id", "")),
            "scope_id": str(step.get("scope_ids", [""])[0]),
            "evidence_id": evidence_id,
        }
        for step in steps
        for evidence_id in step.get("evidence_ids", [])
        if str(step.get("scope_ids", [""])[0])
        not in evidence_scopes.get(str(evidence_id), set())
    ]
    finished = time.perf_counter()

    generation = {
        "backend": "combined_graph_rag_reasoning_chain_generation",
        "prompt_version": "reasoning-chain-v11-scope-grounded-guidance",
        "model_profile": profile_name,
        "model": getattr(response, "model", ""),
        "generation_used": True,
        "generation_strategy": "scoped_retrieval_then_one_complete_reasoning_chain",
        "scope_count": len(scopes),
        "scope_types": dict(scope_types),
        "reasoning_step_count": len(steps),
        "used_evidence_ids": sorted(
            {
                value
                for step in steps
                for value in step.get("evidence_ids", [])
            }
        ),
        "cross_scope_evidence_links": cross_scope_evidence_links,
        "retrieval_elapsed_ms": round(
            (retrieval_finished - started) * 1000, 1
        ),
        "total_elapsed_ms": round((finished - started) * 1000, 1),
        "input_sections": [
            "reviewed_scene_facts",
            "reviewed_scene_setting",
            "reviewed_social_groups",
            "robot_task",
            "retrieved_graph_evidence",
            "stimulus_generation_knowledge",
        ],
        "condition_source_policy": "reviewed_scene_facts_only",
    }
    return {
        "reasoning_chain": chain,
        "evidence": evidence,
        "retrieval": retrieval_metadata,
        "generation": generation,
    }


def generate_instructions(payload: InstructionGenerationRequest) -> dict[str, Any]:
    """Retrieve raw evidence, then generate diverse high-level actions."""
    retrieval_request = RetrievalRequest(
        image_id=payload.image_id,
        scene_state=payload.scene_state,
        scene_summary=payload.scene_summary,
        robot_task=payload.robot_task,
        top_k=payload.evidence_count,
    )
    retrieved = candidate_index.retrieve(retrieval_request)
    evidence = retrieved["candidates"]

    reasoning = json.dumps(
        payload.independent_reasoning, ensure_ascii=False, indent=2
    )
    reviews = json.dumps(payload.reasoning_reviews, ensure_ascii=False, indent=2)
    evidence_text = "\n\n".join(
        f"[{item['knowledge_id']}] {item['text']}" for item in evidence
    )
    category_plan = [
        "preferred",
        "acceptable",
        "not_applicable",
        "not_suitable",
    ]
    type_plan = ["motion", "communication", "coordination"]
    candidate_plan = [
        {
            "candidate_number": index + 1,
            "system_category": (
                category_plan[index]
                if index < len(category_plan)
                else "acceptable"
            ),
            "instruction_type": type_plan[index % len(type_plan)],
        }
        for index in range(payload.instruction_count)
    ]
    system = (
        "You generate high-level social-navigation instructions for a human "
        "questionnaire. Use the reviewed scene facts, the robot task, the "
        "participant's earlier reasoning, the reasoning review, and the "
        "retrieved graph evidence. Do not copy the participant's independent "
        "instruction because it is not provided. Keep every instruction short, "
        "plain, and understandable to a person without robotics training. Do "
        "not give metric paths, coordinates, angles, speeds, or academic terms. "
        "Classify each candidate as motion, communication, or coordination. "
        "Motion covers moving, slowing, stopping, waiting, spacing, and route "
        "choice. Communication covers making intent or information clear to "
        "people. Coordination covers right-of-way, timing, ordering, roles, or "
        "joint movement with people. Include every instruction type. Generate "
        "distinct options that cover all four decision categories. Preferred "
        "means the best action now. Acceptable means safe and reasonable but "
        "not the first choice. Not applicable means the action depends on a "
        "situation that is not present. Not suitable means the robot should not "
        "do it here. Every evidence_ids value must exactly match an ID in the "
        "retrieved evidence. The system category and reason are hidden from the "
        "participant. Follow the supplied candidate plan exactly. Do not change "
        "a planned category or instruction type. Every text field must contain "
        "one concrete action. Never write None, no action, or not applicable as "
        "the instruction text."
    )
    user = (
        f"Return exactly {payload.instruction_count} instruction candidates.\n\n"
        f"Reviewed scene facts:\n{payload.scene_summary}\n\n"
        f"Robot task:\n{payload.robot_task}\n\n"
        f"Earlier participant reasoning:\n{reasoning}\n\n"
        f"Reasoning review:\n{reviews}\n\n"
        "Required candidate plan:\n"
        f"{json.dumps(candidate_plan, ensure_ascii=False)}\n\n"
        f"Retrieved graph evidence:\n{evidence_text}"
    )

    from kg_core.llm import structured

    profile_name = os.environ.get(
        "KNOW2SOCNAV_INSTRUCTION_LLM_PROFILE", "gpt_oss_20b"
    )
    response = structured(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        INSTRUCTION_SCHEMA,
        "questionnaire_instruction_candidates",
        max_output_tokens=4000,
        timeout=int(os.environ.get("KNOW2SOCNAV_INSTRUCTION_LLM_TIMEOUT", "180")),
        name=profile_name,
    )
    result = json.loads(response.output_text)
    instructions = result.get("instructions", [])
    if len(instructions) != payload.instruction_count:
        raise RuntimeError(
            "The instruction model returned an unexpected number of candidates"
        )
    allowed_ids = {item["knowledge_id"] for item in evidence}
    categories = set()
    instruction_types = set()
    for index, item in enumerate(instructions, start=1):
        item["instruction_id"] = f"I{index}"
        categories.add(item.get("system_category"))
        instruction_types.add(item.get("instruction_type"))
        item["evidence_ids"] = [
            value for value in item.get("evidence_ids", []) if value in allowed_ids
        ]
    required_categories = {
        "preferred",
        "acceptable",
        "not_applicable",
        "not_suitable",
    }
    if categories != required_categories:
        raise RuntimeError(
            "The instruction model did not cover all four decision categories"
        )
    required_types = {"motion", "communication", "coordination"}
    if instruction_types != required_types:
        raise RuntimeError(
            "The instruction model did not cover all three instruction types"
        )

    generation = {
        "backend": "combined_graph_rag_instruction_generation",
        "model_profile": profile_name,
        "model": getattr(response, "model", ""),
        "generation_used": True,
        "instruction_count": len(instructions),
        "input_sections": [
            "reviewed_scene_facts",
            "robot_task",
            "independent_reasoning",
            "reasoning_review",
            "retrieved_graph_evidence",
        ],
        "independent_instruction_used": False,
    }
    return {
        "instructions": instructions,
        "evidence": evidence,
        "retrieval": retrieved["retrieval"],
        "generation": generation,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "backend": "combined_graphrag_record_retrieval",
        "graph_scope": GRAPH_SCOPE,
        "index_root": str(candidate_index.index_dir),
        "entity_count": len(candidate_index.entity_by_id),
        "relationship_count": candidate_index.relationship_count,
        "relation_counts": dict(candidate_index.relation_counts),
        "paper_entity_count": sum(
            entity["source_name"] != "Episode"
            and entity["type"] != "PaperEvidence"
            for entity in candidate_index.entity_by_id.values()
        ),
        "episode_record_count": len(candidate_index.episode_by_text_id),
        "generation_used": False,
        "retrieval_policy_version": RETRIEVAL_POLICY_VERSION,
    }


@app.post("/retrieve")
def retrieve(payload: RetrievalRequest) -> dict[str, Any]:
    try:
        return candidate_index.retrieve(payload)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/generate-instructions")
def instruction_generation(
    payload: InstructionGenerationRequest,
) -> dict[str, Any]:
    try:
        return generate_instructions(payload)
    except (ValueError, RuntimeError, json.JSONDecodeError, OpenAIError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/generate-reasoning-chain")
def reasoning_chain_generation(
    payload: ReasoningChainGenerationRequest,
) -> dict[str, Any]:
    try:
        return generate_reasoning_chain(payload)
    except (ValueError, RuntimeError, json.JSONDecodeError, OpenAIError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _scope_stream(payload: ReasoningChainGenerationRequest):
    """Return finished scopes as newline-delimited JSON events."""
    scope_results: list[dict[str, Any]] = []
    evidence_by_id: dict[str, dict[str, Any]] = {}
    started = time.perf_counter()
    yield json.dumps(
        {"event": "started", "scope_count": len(payload.scopes)},
        ensure_ascii=False,
    ) + "\n"

    for scope_index, scope in enumerate(payload.scopes, 1):
        scope_id = str(scope.get("scope_id", f"scope-{scope_index}"))
        try:
            result = generate_reasoning_chain(
                payload.model_copy(update={"scopes": [scope]})
            )
        except (ValueError, RuntimeError, json.JSONDecodeError, OpenAIError) as exc:
            yield json.dumps(
                {
                    "event": "error",
                    "scope_id": scope_id,
                    "message": str(exc),
                },
                ensure_ascii=False,
            ) + "\n"
            return

        chain = result["reasoning_chain"]
        step = dict(chain["reasoning_steps"][0])
        step["step_id"] = f"RS{scope_index}"
        scope_result = {
            "scope": scope,
            "step": step,
            "scene_facts": chain.get("scene_facts", []),
            "overall_reasoning": chain.get("overall_reasoning", ""),
            "retrieval": result.get("retrieval", {}),
            "generation": result.get("generation", {}),
        }
        scope_results.append(scope_result)
        for item in result.get("evidence", []):
            evidence_by_id[str(item.get("knowledge_id", ""))] = item
        yield json.dumps(
            {
                "event": "scope",
                "scope_id": scope_id,
                "scope_index": scope_index,
                "scope_count": len(payload.scopes),
                "reasoning_step": step,
                "evidence": result.get("evidence", []),
                "retrieval": result.get("retrieval", {}),
                "generation": result.get("generation", {}),
            },
            ensure_ascii=False,
        ) + "\n"

    merged_facts: list[dict[str, Any]] = []
    merged_steps: list[dict[str, Any]] = []
    used_person_ids: set[str] = set()
    for scope_index, item in enumerate(scope_results, 1):
        fact_id_map: dict[str, str] = {}
        for fact_index, fact in enumerate(item["scene_facts"], 1):
            old_fact_id = str(fact.get("fact_id", f"SF{fact_index}"))
            new_fact_id = f"S{scope_index}F{fact_index}"
            fact_id_map[old_fact_id] = new_fact_id
            merged_facts.append({**fact, "fact_id": new_fact_id})
        step = dict(item["step"])
        step["scene_fact_ids"] = [
            fact_id_map[value]
            for value in map(str, step.get("scene_fact_ids", []))
            if value in fact_id_map
        ]
        merged_steps.append(step)
        used_person_ids.update(map(str, step.get("used_person_ids", [])))

    complete_result = {
        "reasoning_chain": {
            "chain_id": "RCHAIN1",
            "scene_facts": merged_facts,
            "reasoning_steps": merged_steps,
            "overall_reasoning": " ".join(
                str(item["overall_reasoning"]).strip()
                for item in scope_results
                if str(item["overall_reasoning"]).strip()
            ),
            "used_person_ids": sorted(used_person_ids),
        },
        "evidence": list(evidence_by_id.values()),
        "retrieval": {
            "backend": "combined_graphrag_scope_stream",
            "scope_results": [item["retrieval"] for item in scope_results],
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        },
        "generation": {
            "mode": "one_scope_at_a_time",
            "scope_results": [item["generation"] for item in scope_results],
        },
    }
    yield json.dumps(
        {"event": "complete", "result": complete_result},
        ensure_ascii=False,
    ) + "\n"


@app.post("/generate-reasoning-scopes")
def reasoning_scope_generation(
    payload: ReasoningChainGenerationRequest,
) -> StreamingResponse:
    return StreamingResponse(
        _scope_stream(payload), media_type="application/x-ndjson"
    )


def main() -> None:
    import uvicorn

    host = os.environ.get("KNOW2SOCNAV_RETRIEVAL_HOST", "127.0.0.1")
    port = int(os.environ.get("KNOW2SOCNAV_RETRIEVAL_PORT", "8770"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
