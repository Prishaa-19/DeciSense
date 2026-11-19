"""The golden-question benchmark as a test: a regression in any metric fails the suite."""

from __future__ import annotations

import json

import pytest

from decisense.evaluation.harness import DEFAULT_QUESTIONS, EvaluationReport, run_evaluation

THRESHOLDS = {
    "numerical_accuracy": 1.0,
    "tool_selection_accuracy": 1.0,
    "intent_accuracy": 0.95,
    "evidence_coverage": 1.0,
    "recommendation_grounding": 1.0,
    "refusal_accuracy": 1.0,
    "end_to_end_success_rate": 0.95,
}


@pytest.fixture(scope="module")
def report() -> EvaluationReport:
    return run_evaluation()


def test_golden_set_has_the_planned_coverage() -> None:
    entries = json.loads(DEFAULT_QUESTIONS.read_text(encoding="utf-8"))
    assert len(entries) >= 22
    assert len({e["id"] for e in entries}) == len(entries)
    categories = {e["category"] for e in entries}
    assert categories >= {
        "kpi", "comparison", "trend", "anomaly", "segmentation", "forecasting", "elasticity",
        "ranking", "root_cause", "recommendation", "unsupported",
    }  # fmt: skip
    assert sum(e["category"] == "unsupported" for e in entries) >= 4
    assert sum(len(e.get("numeric_checks", [])) for e in entries) >= 10


@pytest.mark.parametrize(("metric", "minimum"), sorted(THRESHOLDS.items()))
def test_metric_meets_its_threshold(report: EvaluationReport, metric: str, minimum: float) -> None:
    failures = {r.id: r.failures for r in report.results if not r.passed}
    assert report.metrics[metric] >= minimum, (
        f"{metric} = {report.metrics[metric]}; failures: {failures}"
    )


def test_no_number_shown_to_the_user_is_ungrounded(report: EvaluationReport) -> None:
    assert report.metrics["numbers_checked"] > 500
    assert report.metrics["unsupported_claim_rate"] == 0.0


def test_forecast_beats_the_naive_baseline_on_unseen_months(report: EvaluationReport) -> None:
    assert report.forecast is not None
    assert report.forecast.horizon == 3
    assert report.forecast.mae < report.forecast.naive_mae
    assert report.forecast.actuals_inside_95_interval >= 2


def test_refusals_never_produce_numbers_or_advice(report: EvaluationReport) -> None:
    refused = [r for r in report.results if r.outcome in ("insufficient_data", "unsupported")]
    assert len(refused) >= 6
    for result in refused:
        assert result.recommendations == 0, result.id
        assert result.numbers_ungrounded == 0, result.id
