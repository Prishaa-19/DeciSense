"""HTTP API contracts (request and response bodies for /api/v1)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from decisense.contracts.analysis import AnalysisRecord, AnalysisStatus, TraceEvent
from decisense.contracts.dataset import DatasetMeta
from decisense.contracts.evidence import Evidence, EvidenceGraph, Finding


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    database: str
    llm_provider: str
    tool_transport: str
    tools: int


class DatasetSummary(BaseModel):
    id: str
    name: str
    filename: str
    file_type: str
    size_bytes: int
    row_count: int
    column_count: int
    is_synthetic: bool
    created_at: datetime


class DatasetListResponse(BaseModel):
    datasets: list[DatasetSummary]


class DatasetResponse(BaseModel):
    dataset: DatasetMeta


class SampleDatasetRequest(BaseModel):
    name: str = Field(default="retail", description="Key of a bundled synthetic dataset")


class SessionCreate(BaseModel):
    dataset_id: str
    title: str | None = Field(default=None, max_length=200)


class SessionResponse(BaseModel):
    id: str
    title: str
    dataset_id: str
    dataset_name: str
    created_at: datetime
    analysis_count: int = 0
    last_question: str | None = None


class SessionListResponse(BaseModel):
    sessions: list[SessionResponse]


class QuestionCreate(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class AnalysisAccepted(BaseModel):
    analysis_id: str
    session_id: str
    status: AnalysisStatus


class AnalysisSummary(BaseModel):
    id: str
    session_id: str
    question: str
    status: AnalysisStatus
    outcome: str | None = None
    confidence: float | None = None
    created_at: datetime
    duration_ms: float | None = None


class AnalysisListResponse(BaseModel):
    analyses: list[AnalysisSummary]


class AnalysisResponse(BaseModel):
    analysis: AnalysisRecord


class EvidenceResponse(BaseModel):
    analysis_id: str
    evidence: list[Evidence]
    findings: list[Finding]
    graph: EvidenceGraph


class TraceResponse(BaseModel):
    analysis_id: str
    status: AnalysisStatus
    trace: list[TraceEvent]


class ToolInfo(BaseModel):
    name: str
    version: str
    description: str
    agents: list[str]
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


class ToolListResponse(BaseModel):
    tools: list[ToolInfo]
