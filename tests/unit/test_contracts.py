"""Contract-level guarantees that the rest of the system relies on."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from decisense.contracts import tools as t
from decisense.contracts.analysis import Recommendation
from decisense.contracts.evidence import ClaimType, EvidenceType, Finding
from decisense.orchestration.state import AnalysisState


def test_tool_inputs_reject_unknown_arguments() -> None:
    with pytest.raises(ValidationError):
        t.ComparePeriodsInput(
            dataset_id="ds_1",
            metric="revenue",
            current_period="2026-Q3",
            comparison_period="2026-Q2",
            made_up_argument=True,  # type: ignore[call-arg]
        )


def test_every_tool_input_requires_a_dataset_id() -> None:
    input_models = [
        obj
        for name, obj in vars(t).items()
        if isinstance(obj, type) and issubclass(obj, t.ToolInput) and obj is not t.ToolInput
    ]
    assert len(input_models) == 13
    for model in input_models:
        assert "dataset_id" in model.model_json_schema()["required"], model.__name__
        assert model.model_config.get("extra") == "forbid", model.__name__


def test_recommendation_must_cite_findings_and_evidence() -> None:
    base = {
        "id": "rec_1",
        "priority": 1,
        "action": "Do the thing",
        "reason": "Because of the finding",
        "expected_impact": "Some",
        "risk": "Some",
        "confidence": 0.5,
        "rule": "test",
    }
    with pytest.raises(ValidationError):
        Recommendation(**base, finding_ids=[], evidence_ids=["ev_1"])
    with pytest.raises(ValidationError):
        Recommendation(**base, finding_ids=["f_1"], evidence_ids=[])
    assert Recommendation(**base, finding_ids=["f_1"], evidence_ids=["ev_1"]).priority == 1


def test_claim_and_evidence_types_match_the_spec() -> None:
    assert {c.value for c in ClaimType} == {
        "fact",
        "inference",
        "forecast",
        "assumption",
        "recommendation",
    }
    assert {e.value for e in EvidenceType} == {
        "metric",
        "table",
        "chart",
        "statistical_result",
        "forecast",
        "model_result",
        "dataset_profile",
        "external_source",
        "assumption",
    }


def test_state_round_trips_through_json() -> None:
    state = AnalysisState(
        analysis_id="an_1",
        session_id="se_1",
        dataset_ids=["ds_1"],
        user_question="Why did revenue decline in Q3?",
        findings=[Finding(id="f_1", type=ClaimType.FACT, statement="x", evidence_ids=["ev_1"])],
    )
    restored = AnalysisState.model_validate_json(state.model_dump_json())
    assert restored == state
    assert restored.dataset_id == "ds_1"
    assert restored.latest_critique is None


def test_provenance_carries_what_reproduction_needs() -> None:
    prov = t.Provenance(
        tool="compare_periods",
        tool_version="1.0.0",
        dataset_id="ds_1",
        dataset_version="abc",
        input={"metric": "revenue"},
        queries=["SELECT 1"],
        executed_at=datetime.now(UTC),
        duration_ms=1.0,
    )
    assert {"tool", "tool_version", "dataset_id", "dataset_version", "input", "queries"} <= set(
        prov.model_dump()
    )
