"""Strongly typed LangGraph state for one analysis run.

The spec sketches separate `observations / metrics / anomalies / forecasts /
model_results` lists. Here they are one list of typed `Evidence` (the `type`
field distinguishes them) because every one of them needs the same provenance
and the same grounding checks. `findings` are the observations drawn from them.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from decisense.contracts.analysis import (
    AnalysisPlan,
    AnalysisResult,
    ConfidenceAssessment,
    Critique,
    Intent,
    PlanTask,
    Recommendation,
    TaskOutcome,
    TraceEvent,
)
from decisense.contracts.evidence import Evidence, Finding


class AnalysisState(BaseModel):
    # --- identity -----------------------------------------------------------
    analysis_id: str
    session_id: str
    dataset_ids: list[str]
    user_question: str

    # --- planning -----------------------------------------------------------
    intent: Intent | None = None
    analysis_plan: AnalysisPlan | None = None
    pending_tasks: list[PlanTask] = Field(default_factory=list)

    # --- execution ----------------------------------------------------------
    task_outcomes: list[TaskOutcome] = Field(default_factory=list)
    tool_calls_used: int = 0
    evidence: list[Evidence] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    external_research: list[Evidence] = Field(
        default_factory=list, description="Phase 2. Kept separate from dataset evidence by design."
    )

    # --- validation ---------------------------------------------------------
    critiques: list[Critique] = Field(default_factory=list)
    critic_iterations: int = 0

    # --- decision -----------------------------------------------------------
    recommendations: list[Recommendation] = Field(default_factory=list)
    confidence: ConfidenceAssessment | None = None
    result: AnalysisResult | None = None

    # --- bookkeeping --------------------------------------------------------
    errors: list[str] = Field(default_factory=list)
    execution_trace: list[TraceEvent] = Field(default_factory=list)
    llm_models_used: list[str] = Field(default_factory=list)
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0

    @property
    def dataset_id(self) -> str:
        return self.dataset_ids[0]

    @property
    def latest_critique(self) -> Critique | None:
        return self.critiques[-1] if self.critiques else None
