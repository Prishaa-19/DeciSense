"""Small pieces shared by the agents: trace events and what an LLM is told about a dataset."""

from __future__ import annotations

from typing import Any, Literal

from decisense.common.clock import utcnow
from decisense.contracts.analysis import AgentName, TraceEvent, TraceKind
from decisense.contracts.dataset import ColumnRole, DatasetMeta
from decisense.llm.base import LLMError, LLMRequest, LLMResponse, StructuredResponse

MAX_EXAMPLES = 8


def trace(
    agent: AgentName,
    kind: TraceKind,
    title: str,
    *,
    status: Literal["ok", "error", "info"] = "ok",
    duration_ms: float | None = None,
    **detail: Any,
) -> TraceEvent:
    """A structured execution step. `seq` is assigned when it is appended to the state."""
    return TraceEvent(
        seq=0,
        timestamp=utcnow(),
        agent=agent,
        kind=kind,
        title=title,
        status=status,
        duration_ms=duration_ms,
        detail=detail,
    )


def llm_trace(
    agent: AgentName,
    request: LLMRequest,
    response: LLMResponse | StructuredResponse[Any],
) -> list[TraceEvent]:
    """Record an LLM call: which prompt, which model answered, how many tokens. Never the text."""
    events = [
        trace(
            agent,
            "llm_call",
            f"LLM call: {request.prompt_name}",
            duration_ms=response.duration_ms,
            prompt=request.prompt_name,
            prompt_version=request.prompt_version,
            provider=response.provider,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
    ]
    events += [
        trace(agent, "fallback", "Model fallback", status="info", reason=note)
        for note in response.fallbacks
    ]
    return events


def llm_failure_trace(
    agent: AgentName, request: LLMRequest, error: LLMError, used: str
) -> TraceEvent:
    return trace(
        agent,
        "fallback",
        f"LLM unavailable for {request.prompt_name}; {used}",
        status="info",
        prompt=request.prompt_name,
        prompt_version=request.prompt_version,
        reason=error.kind,
        message=error.message,
    )


def dataset_brief(meta: DatasetMeta) -> dict[str, Any]:
    """What a model is told about a dataset: structure and category labels, never rows.

    Identifier and free-text columns are listed by name and type only.
    """
    profile = meta.profile
    coverage = profile.date_coverage()
    return {
        "name": meta.name,
        "rows": profile.row_count,
        "date_column": profile.primary_date_column,
        "data_covers": (
            {"from": coverage[0].isoformat(), "to": coverage[1].isoformat()} if coverage else None
        ),
        "columns": [
            {
                "name": c.name,
                "type": c.kind.value,
                "role": c.role.value,
                **(
                    {"values": [v.value for v in c.top_values[:MAX_EXAMPLES]]}
                    if c.role is ColumnRole.DIMENSION
                    else {}
                ),
            }
            for c in profile.columns
        ],
        "metrics": [
            {"name": m.name, "label": m.label, "additive": m.additive, "description": m.description}
            for m in profile.metrics
        ],
        "data_quality_warnings": profile.warnings[:6],
    }
