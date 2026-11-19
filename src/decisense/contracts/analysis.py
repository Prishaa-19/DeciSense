"""Analysis contracts: plan, critique, decision, trace and the persisted record."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from decisense.contracts.evidence import Finding

# --------------------------------------------------------------------------- #
# Intent and plan
# --------------------------------------------------------------------------- #


class IntentCategory(StrEnum):
    KPI = "kpi"
    COMPARISON = "comparison"
    TREND = "trend"
    ANOMALY = "anomaly"
    SEGMENTATION = "segmentation"
    FORECAST = "forecast"
    ELASTICITY = "elasticity"
    RANKING = "ranking"
    ROOT_CAUSE = "root_cause"
    RECOMMENDATION = "recommendation"
    PROFILE = "profile"
    UNSUPPORTED = "unsupported"


class Intent(BaseModel):
    category: IntentCategory
    metrics: list[str] = Field(
        default_factory=list, description="Metric names resolved against the catalog"
    )
    dimensions: list[str] = Field(default_factory=list)
    current_period: str | None = None
    comparison_period: str | None = None
    horizon: int | None = None
    is_causal_question: bool = False
    wants_recommendation: bool = False
    missing_concepts: list[str] = Field(
        default_factory=list,
        description="Things the question asks about that the dataset has no data for",
    )
    unsupported_reason: str | None = None


class AgentName(StrEnum):
    PLANNER = "planner"
    DATA_ANALYST = "data_analyst"
    ML_ANALYST = "ml_analyst"
    CRITIC = "critic"
    DECISION = "decision"
    SYSTEM = "system"


class PlanTask(BaseModel):
    id: str
    title: str
    agent: Literal[AgentName.DATA_ANALYST, AgentName.ML_ANALYST]
    tool: str
    arguments: dict[str, Any]
    rationale: str
    purpose: str = Field(
        default="",
        description="Stable tag for the role this task plays, e.g. 'primary_comparison', 'yoy_check'",
    )
    required: bool = Field(
        default=True, description="If a required task fails, the answer must be qualified"
    )
    origin: Literal["plan", "critic_followup"] = "plan"


class AnalysisPlan(BaseModel):
    question: str
    intent: Intent
    tasks: list[PlanTask]
    planner: Literal["llm", "rules"]
    notes: list[str] = Field(default_factory=list)


class TaskStatus(StrEnum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class TaskOutcome(BaseModel):
    task_id: str
    tool: str
    agent: AgentName
    status: TaskStatus
    evidence_id: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    attempts: int = 1
    duration_ms: float = 0.0


# --------------------------------------------------------------------------- #
# Critique
# --------------------------------------------------------------------------- #


class IssueSeverity(StrEnum):
    BLOCKER = "blocker"  # must be fixed or the affected claim is removed
    WARNING = "warning"  # lowers confidence, surfaced as a limitation
    INFO = "info"


class CritiqueIssue(BaseModel):
    code: str
    severity: IssueSeverity
    message: str
    target_id: str | None = Field(
        default=None, description="Finding / recommendation / task the issue refers to"
    )
    source: Literal["deterministic", "llm"] = "deterministic"


class Critique(BaseModel):
    iteration: int
    passed: bool
    score: float = Field(ge=0, le=1)
    issues: list[CritiqueIssue] = Field(default_factory=list)
    follow_up_tasks: list[PlanTask] = Field(default_factory=list)
    checks_run: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Decision
# --------------------------------------------------------------------------- #


class ImpactEstimate(BaseModel):
    """Scenario arithmetic behind an expected-impact figure.

    It is not a prediction. It states what a named scenario would be worth, computed by
    code from evidence values, with the formula and inputs shown.
    """

    scenario: str
    value: float
    unit: str
    formula: str
    inputs: dict[str, float]
    evidence_ids: list[str]


class Recommendation(BaseModel):
    id: str
    priority: int = Field(ge=1)
    action: str
    reason: str
    finding_ids: list[str] = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    expected_impact: str
    impact: ImpactEstimate | None = None
    assumptions: list[str] = Field(default_factory=list)
    risk: str
    monitor: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    rule: str = Field(description="Decision rule that generated the candidate (for traceability)")
    authored_by: Literal["rules", "llm"] = "rules"


class ConfidenceFactor(BaseModel):
    name: str
    score: float = Field(ge=0, le=1)
    weight: float = Field(ge=0, le=1)
    explanation: str


class ConfidenceAssessment(BaseModel):
    score: float = Field(ge=0, le=1)
    level: Literal["low", "moderate", "high"]
    factors: list[ConfidenceFactor]
    summary: str


# --------------------------------------------------------------------------- #
# Charts (always derived from evidence by code)
# --------------------------------------------------------------------------- #

ChartType = Literal[
    "line", "bar", "stacked_bar", "waterfall", "scatter", "forecast", "contribution"
]


class ChartSeries(BaseModel):
    key: str
    label: str
    role: Literal["value", "lower", "upper", "forecast", "comparison", "highlight"] = "value"


class ChartSpec(BaseModel):
    id: str
    type: ChartType
    title: str
    subtitle: str | None = None
    x_key: str
    series: list[ChartSeries]
    data: list[dict[str, Any]]
    unit: str = "number"
    evidence_id: str


# --------------------------------------------------------------------------- #
# Trace, result, record
# --------------------------------------------------------------------------- #

TraceKind = Literal[
    "plan",
    "tool_call",
    "finding",
    "critique",
    "decision",
    "llm_call",
    "fallback",
    "retry",
    "error",
    "status",
]


class TraceEvent(BaseModel):
    """One structured step of execution. Never contains model chain-of-thought."""

    seq: int
    timestamp: datetime
    agent: AgentName
    kind: TraceKind
    title: str
    status: Literal["ok", "error", "info"] = "ok"
    duration_ms: float | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class ProgressStep(BaseModel):
    key: str
    label: str
    status: Literal["pending", "running", "done", "failed", "skipped"] = "pending"


class AnalysisStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AnswerOutcome(StrEnum):
    ANSWERED = "answered"
    PARTIAL = "partial"  # answered with material limitations
    INSUFFICIENT_DATA = "insufficient_data"
    UNSUPPORTED = "unsupported"


class AnalysisResult(BaseModel):
    outcome: AnswerOutcome
    executive_answer: str
    answer_authored_by: Literal["rules", "llm"] = "rules"
    findings: list[Finding] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    charts: list[ChartSpec] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    confidence: ConfidenceAssessment | None = None


class RunMetadata(BaseModel):
    """Versions of everything that influenced a result (reproducibility)."""

    app_version: str
    llm_provider: str
    llm_model: str | None
    llm_models_used: list[str] = Field(default_factory=list)
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    tool_versions: dict[str, str] = Field(default_factory=dict)
    dataset_versions: dict[str, str] = Field(default_factory=dict)
    tool_transport: str
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0


class AnalysisRecord(BaseModel):
    id: str
    session_id: str
    dataset_id: str
    question: str
    status: AnalysisStatus
    progress: list[ProgressStep] = Field(default_factory=list)
    plan: AnalysisPlan | None = None
    task_outcomes: list[TaskOutcome] = Field(default_factory=list)
    critiques: list[Critique] = Field(default_factory=list)
    result: AnalysisResult | None = None
    trace: list[TraceEvent] = Field(default_factory=list)
    metadata: RunMetadata | None = None
    error: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_ms: float | None = None
