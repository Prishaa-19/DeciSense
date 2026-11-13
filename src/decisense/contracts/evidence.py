"""Evidence contracts: the provenance chain behind every statement.

    Dataset -> ToolCall -> Evidence -> Finding -> Recommendation

`Evidence.values` is the set of named numbers a claim is allowed to cite. Text
shown to the user may only contain numbers that appear there; that rule is
enforced by code (see decisense.evidence.grounding), not by a prompt.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from decisense.contracts.tools import Provenance


class EvidenceType(StrEnum):
    METRIC = "metric"
    TABLE = "table"
    CHART = "chart"
    STATISTICAL_RESULT = "statistical_result"
    FORECAST = "forecast"
    MODEL_RESULT = "model_result"
    DATASET_PROFILE = "dataset_profile"
    EXTERNAL_SOURCE = "external_source"
    ASSUMPTION = "assumption"


class Evidence(BaseModel):
    id: str
    analysis_id: str
    type: EvidenceType
    title: str
    summary: str = Field(description="One-line description rendered by code from the tool output")
    values: dict[str, float] = Field(
        default_factory=dict,
        description="Named numeric facts from this evidence that claims may cite",
    )
    data: dict[str, Any] = Field(default_factory=dict, description="Full tool output")
    task_id: str | None = None
    provenance: Provenance | None = None
    created_at: datetime


class ClaimType(StrEnum):
    FACT = "fact"  # observed or deterministically calculated
    INFERENCE = "inference"  # derived by combining several facts
    FORECAST = "forecast"  # model-generated prediction
    ASSUMPTION = "assumption"  # needed because the data is incomplete
    RECOMMENDATION = "recommendation"  # proposed decision


class Finding(BaseModel):
    """A claim about the data. Always points at the evidence that supports it."""

    id: str
    type: ClaimType
    statement: str
    evidence_ids: list[str]
    derived_from: list[str] = Field(
        default_factory=list, description="Finding ids this inference combines"
    )
    importance: float = Field(default=0.5, ge=0, le=1)
    topic: str = Field(
        default="general", description="Stable tag used by the decision rules, e.g. 'period_change'"
    )
    facts: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured values behind the statement, used by the decision engine instead of parsing text",
    )
    caveats: list[str] = Field(default_factory=list)


GraphNodeKind = Literal["dataset", "tool_call", "evidence", "finding", "recommendation"]


class GraphNode(BaseModel):
    id: str
    kind: GraphNodeKind
    label: str
    detail: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: Literal["analyzed_by", "produced", "supports", "combined_into", "justifies"]


class EvidenceGraph(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class ExplanationStep(BaseModel):
    kind: GraphNodeKind
    id: str
    label: str
    detail: dict[str, Any] = Field(default_factory=dict)


class Explanation(BaseModel):
    """Answer to 'Why?': recommendation -> findings -> evidence -> calculation -> dataset."""

    recommendation_id: str
    action: str
    chains: list[list[ExplanationStep]]
