"""Evidence, findings, inferences, charts and the evidence graph.

The central test here is grounding by construction: every statement the templates
produce, for every tool, must pass the same checks that LLM-written text is held to.
"""

from __future__ import annotations

from typing import Any

import pytest

from decisense.api.context import AppContext
from decisense.contracts.analysis import Recommendation
from decisense.contracts.evidence import ClaimType, Evidence, EvidenceType, Finding
from decisense.evidence.builders import build_evidence
from decisense.evidence.charts import charts_from_evidence
from decisense.evidence.findings import FindingIds, findings_from_evidence
from decisense.evidence.graph import build_graph, explain
from decisense.evidence.grounding import check_text, evidence_names, evidence_values, numeric_leaves
from decisense.evidence.synthesis import synthesize
from decisense.tools.executor import ToolExecutor
from tests.helpers import small_retail
from tests.integration.test_tool_executor import EXAMPLE_CALLS

EXTRA_CALLS: dict[str, list[dict[str, Any]]] = {
    "compare_periods": [
        {"metric": "gross_margin", "current_period": "2025-Q3", "comparison_period": "2025-Q2"},
        {"metric": "customer_count", "current_period": "2025", "comparison_period": "2024"},
        {"metric": "revenue", "current_period": "2025-06", "comparison_period": "2025-05",
         "filters": [{"column": "region", "value": "North"}]},
    ],
    "calculate_kpi": [{"metric": "gross_margin"}, {"metric": "units", "period": "2025-03"}],
    "analyze_trend": [{"metric": "units", "grain": "week"}, {"metric": "revenue", "grain": "quarter"}],
    "analyze_revenue_decomposition": [
        {"metric": "units", "current_period": "2025", "comparison_period": "2024"},
        {"current_period": "2025-Q4", "comparison_period": "2025-Q3",
         "filters": [{"column": "category", "value": "Hardware"}], "dimensions": ["region", "product"]},
    ],
    "detect_anomalies": [{"metric": "revenue", "grain": "month", "method": "zscore"}],
    "forecast": [{"metric": "gross_margin", "horizon": 2}, {"metric": "units", "horizon": 8, "grain": "week"}],
    "analyze_dimension_performance": [{"dimension": "region", "metric": "units"}],
}  # fmt: skip


@pytest.fixture
def dataset_id(ctx: AppContext) -> str:
    csv = small_retail().to_csv(index=False).encode()
    return ctx.ingestion.ingest(filename="retail.csv", data=csv, owner="anonymous").id


def evidence_for(
    executor: ToolExecutor, dataset_id: str, tool: str, arguments: dict[str, Any]
) -> Evidence:
    result = executor.execute(tool, {"dataset_id": dataset_id, **arguments})
    assert result.ok, result.error
    spec = executor.registry.get(tool)
    assert spec is not None
    return build_evidence(
        result, analysis_id="an_test", task_id="t1", evidence_type=spec.evidence_type
    )


ALL_CALLS = [(tool, args) for tool, args in sorted(EXAMPLE_CALLS.items())] + [
    (tool, args) for tool, calls in sorted(EXTRA_CALLS.items()) for args in calls
]


@pytest.mark.parametrize(
    ("tool", "arguments"), ALL_CALLS, ids=[f"{t}-{i}" for i, (t, _) in enumerate(ALL_CALLS)]
)
def test_every_rule_generated_statement_is_grounded(
    tool: str, arguments: dict[str, Any], ctx: AppContext, dataset_id: str
) -> None:
    ev = evidence_for(ctx.executor, dataset_id, tool, arguments)
    assert ev.id.startswith("ev_")
    assert ev.title
    assert ev.provenance is not None
    assert ev.values, "evidence must expose the numbers it established"

    findings = findings_from_evidence(ev, "", FindingIds())
    assert findings, f"{tool} produced no findings"
    values, names = evidence_values([ev]), evidence_names([ev])
    for finding in findings:
        assert finding.evidence_ids == [ev.id]
        assert finding.statement.endswith(".")
        issues = check_text(finding.statement, values, names)
        assert not issues, f"{finding.statement!r} -> {[i.message for i in issues]}"


def test_claim_types_follow_the_kind_of_evidence(ctx: AppContext, dataset_id: str) -> None:
    def kinds(tool: str) -> dict[str, ClaimType]:
        ev = evidence_for(ctx.executor, dataset_id, tool, EXAMPLE_CALLS[tool])
        return {f.topic: f.type for f in findings_from_evidence(ev, "", FindingIds())}

    assert set(kinds("compare_periods").values()) == {ClaimType.FACT}
    assert set(kinds("calculate_kpi").values()) == {ClaimType.FACT}
    forecast = kinds("forecast")
    assert forecast["forecast"] is ClaimType.FORECAST
    assert forecast["forecast_comparison"] is ClaimType.FORECAST
    assert forecast["model_selection"] is ClaimType.FACT  # backtest results are observed
    assert set(kinds("calculate_elasticity").values()) == {ClaimType.INFERENCE}
    assert set(kinds("run_regression").values()) == {ClaimType.INFERENCE}
    decomposition = kinds("analyze_revenue_decomposition")
    assert decomposition["price_volume_mix"] is ClaimType.FACT
    assert decomposition["price_volume_driver"] is ClaimType.INFERENCE


def test_model_findings_always_carry_their_caveats(ctx: AppContext, dataset_id: str) -> None:
    elasticity = evidence_for(ctx.executor, dataset_id, "calculate_elasticity", {})
    for finding in findings_from_evidence(elasticity, "", FindingIds())[:2]:
        assert any("not a proven causal effect" in c for c in finding.caveats)
    forecast = evidence_for(ctx.executor, dataset_id, "forecast", {"metric": "revenue"})
    main = findings_from_evidence(forecast, "", FindingIds())[0]
    assert any("not a fact" in c for c in main.caveats)
    assert "prediction interval" in main.statement


def test_evidence_values_include_method_constants_and_are_the_tool_output(
    ctx: AppContext, dataset_id: str
) -> None:
    ev = evidence_for(ctx.executor, dataset_id, "forecast", {"metric": "revenue"})
    assert ev.type is EvidenceType.FORECAST
    assert ev.values["constant.interval_level_80"] == 80
    assert ev.values["forecast_total"] == ev.data["forecast_total"]
    # Nothing in `values` that is not a number in the tool output or a declared constant.
    from_output = numeric_leaves(ev.data)
    extras = {k for k in ev.values if k not in from_output}
    assert all(k.startswith("constant.") for k in extras)


def test_finding_ids_are_sequential_within_an_analysis(ctx: AppContext, dataset_id: str) -> None:
    ids = FindingIds()
    first = findings_from_evidence(
        evidence_for(ctx.executor, dataset_id, "calculate_kpi", EXAMPLE_CALLS["calculate_kpi"]),
        "",
        ids,
    )
    second = findings_from_evidence(
        evidence_for(ctx.executor, dataset_id, "analyze_trend", EXAMPLE_CALLS["analyze_trend"]),
        "",
        ids,
    )
    assert [f.id for f in first + second] == [f"f_{i}" for i in range(1, len(first + second) + 1)]


# --------------------------------------------------------------------------- inferences


def _root_cause(
    ctx: AppContext, dataset_id: str
) -> tuple[list[Evidence], list[Finding], FindingIds]:
    ids = FindingIds()
    calls = [
        ("compare_periods", {"metric": "revenue", "current_period": "2025-Q3", "comparison_period": "2025-Q2"}, "primary_comparison"),
        ("compare_periods", {"metric": "revenue", "current_period": "2025-Q3", "comparison_period": "2024-Q3"}, "yoy_check"),
        ("analyze_revenue_decomposition", {"current_period": "2025-Q3", "comparison_period": "2025-Q2"}, "contribution"),
        ("detect_anomalies", {"metric": "revenue", "grain": "week"}, "anomaly_scan"),
    ]  # fmt: skip
    evidence, findings = [], []
    for tool, arguments, purpose in calls:
        ev = evidence_for(ctx.executor, dataset_id, tool, arguments)
        evidence.append(ev)
        findings += findings_from_evidence(ev, purpose, ids)
    return evidence, findings, ids


def test_inferences_cite_their_parents_and_are_grounded(ctx: AppContext, dataset_id: str) -> None:
    evidence, findings, ids = _root_cause(ctx, dataset_id)
    inferred = synthesize(findings, ids)
    topics = {f.topic for f in inferred}
    assert topics == {"seasonality_check", "concentration", "anomaly_overlap"}
    by_id = {f.id: f for f in findings}
    for finding in inferred:
        assert finding.type is ClaimType.INFERENCE
        assert finding.derived_from
        assert set(finding.derived_from) <= set(by_id)
        parent_evidence = {e for p in finding.derived_from for e in by_id[p].evidence_ids}
        assert set(finding.evidence_ids) == parent_evidence
        cited = [e for e in evidence if e.id in finding.evidence_ids]
        assert not check_text(finding.statement, evidence_values(cited), evidence_names(cited))
    # Running it again adds nothing.
    assert synthesize(findings + inferred, ids) == []


def test_seasonality_inference_says_when_the_two_views_disagree() -> None:
    def change(purpose: str, pct_change: float, comparison: str, fid: str) -> Finding:
        return Finding(
            id=fid, type=ClaimType.FACT, statement="x.", evidence_ids=[f"ev_{fid}"], topic="period_change",
            facts={"purpose": purpose, "label": "Revenue", "percentage_change": pct_change,
                   "current_period": "2026-Q3", "comparison_period": comparison},
        )  # fmt: skip

    agree = synthesize(
        [
            change("primary_comparison", -10.0, "2026-Q2", "f_1"),
            change("yoy_check", -4.0, "2025-Q3", "f_2"),
        ],
        FindingIds(2),
    )
    assert agree[0].facts == {"consistent": True}
    assert "also down (4.0%)" in agree[0].statement
    assert "Q3 2025" in agree[0].statement

    disagree = synthesize(
        [
            change("primary_comparison", -10.0, "2026-Q2", "f_1"),
            change("yoy_check", 6.0, "2025-Q3", "f_2"),
        ],
        FindingIds(2),
    )
    assert disagree[0].facts == {"consistent": False}
    assert "may be seasonal" in disagree[0].statement
    assert disagree[0].evidence_ids == ["ev_f_1", "ev_f_2"]


# --------------------------------------------------------------------------- charts


@pytest.mark.parametrize("tool", sorted(EXAMPLE_CALLS))
def test_chart_data_contains_only_numbers_from_the_evidence(
    tool: str, ctx: AppContext, dataset_id: str
) -> None:
    ev = evidence_for(ctx.executor, dataset_id, tool, EXAMPLE_CALLS[tool])
    charts = charts_from_evidence(ev)
    expects_chart = tool not in {"inspect_dataset", "profile_data", "run_sql", "run_regression"}
    assert bool(charts) is expects_chart, tool
    known = set(ev.values.values())
    for chart in charts:
        assert chart.evidence_id == ev.id
        assert chart.data
        keys = {s.key for s in chart.series}
        assert keys <= set().union(*(row.keys() for row in chart.data))
        for row in chart.data:
            assert chart.x_key in row
            for value in row.values():
                if isinstance(value, int | float) and not isinstance(value, bool):
                    assert float(value) in known, f"{chart.title}: {value} is not an evidence value"


def test_forecast_chart_separates_history_from_prediction(ctx: AppContext, dataset_id: str) -> None:
    ev = evidence_for(ctx.executor, dataset_id, "forecast", {"metric": "revenue", "horizon": 3})
    (chart,) = charts_from_evidence(ev)
    assert chart.type == "forecast"
    history = [r for r in chart.data if "actual" in r]
    future = [r for r in chart.data if "forecast" in r]
    assert len(history) == ev.data["n_history"]
    assert len(future) == 3
    assert all("actual" not in r for r in future)  # a prediction is never drawn as an actual


# --------------------------------------------------------------------------- graph


def test_graph_and_explanation_trace_a_recommendation_to_the_dataset(
    ctx: AppContext, dataset_id: str
) -> None:
    evidence, findings, ids = _root_cause(ctx, dataset_id)
    findings += synthesize(findings, ids)
    concentration = next(f for f in findings if f.topic == "concentration")
    primary = next(f for f in findings if f.topic == "period_change")
    recommendation = Recommendation(
        id="rec_1", priority=1, action="Look into it", reason="Because of the findings",
        finding_ids=[primary.id, concentration.id],
        evidence_ids=sorted({e for f in (primary, concentration) for e in f.evidence_ids}),
        expected_impact="n/a", risk="n/a", confidence=0.6, rule="test",
    )  # fmt: skip
    graph = build_graph(
        dataset_id=dataset_id, dataset_name="retail", evidence=evidence, findings=findings,
        recommendations=[recommendation],
    )  # fmt: skip
    kinds = [n.kind for n in graph.nodes]
    assert kinds.count("dataset") == 1
    assert kinds.count("tool_call") == kinds.count("evidence") == len(evidence)
    assert kinds.count("finding") == len(findings)
    assert kinds.count("recommendation") == 1
    node_ids = {n.id for n in graph.nodes}
    assert all(e.source in node_ids and e.target in node_ids for e in graph.edges)
    # Every finding is reachable from evidence, directly or through the findings it combines.
    targets = {e.target for e in graph.edges if e.relation in ("supports", "combined_into")}
    assert {f.id for f in findings} <= targets
    assert {e.relation for e in graph.edges} == {
        "analyzed_by", "produced", "supports", "combined_into", "justifies",
    }  # fmt: skip

    explanation = explain(
        recommendation, findings=findings, evidence=evidence, dataset_name="retail"
    )
    assert explanation.recommendation_id == "rec_1"
    assert len(explanation.chains) == len(primary.evidence_ids) + len(concentration.evidence_ids)
    for chain in explanation.chains:
        assert [step.kind for step in chain] == [
            "recommendation", "finding", "evidence", "tool_call", "dataset",
        ]  # fmt: skip
        call, dataset = chain[3], chain[4]
        assert call.detail["queries"], "the chain must reach the SQL that was run"
        assert call.detail["tool_version"] == "1.0.0"
        assert dataset.id == dataset_id
        assert len(dataset.detail["content_hash"]) == 64
