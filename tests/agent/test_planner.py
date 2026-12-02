"""The planner: reading a question, choosing tools, and surviving a bad LLM."""

from __future__ import annotations

import asyncio
import json
from datetime import date
from typing import Any

import pytest

from decisense.agents.plan_validation import RawTask, validate_tasks
from decisense.agents.planner import LLMPlan, LLMTask, Planner
from decisense.agents.question import parse_question, resolve_horizon, resolve_periods
from decisense.contracts.analysis import AgentName, AnalysisPlan, IntentCategory
from decisense.llm.base import LLMError
from tests.fakes import ScriptedLLM
from tests.helpers import PipelineEnv

START, END = date(2024, 1, 1), date(2026, 9, 30)


def plan(env: PipelineEnv, question: str, llm: Any = None) -> tuple[AnalysisPlan, list[Any]]:
    result = asyncio.run(Planner(env.ctx.registry, llm).plan(question, env.dataset))
    return result.plan, result.events


# --------------------------------------------------------------------------- periods


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Why did revenue decline in Q3?", ["2026-Q3"]),
        ("what happened in q4", ["2025-Q4"]),  # Q4 2026 has not started in the data
        ("Compare Q3 2026 with Q2 2026", ["2026-Q3", "2026-Q2"]),
        ("revenue in 2025 vs 2024", ["2025", "2024"]),
        ("the third quarter of 2025", ["2025-Q3"]),
        ("How many units did we sell in March 2026?", ["2026-03"]),
        ("sales in December", ["2025-12"]),  # December 2026 is not in the data
        ("sales in August", ["2026-08"]),
        ("revenue last quarter", ["2026-Q3"]),
        ("revenue last month", ["2026-09"]),
        ("revenue last year", ["2025"]),  # 2026 is incomplete
        ("revenue this year", ["2026-01-01..2026-09-30"]),
        ("revenue in the last 6 months", ["2026-04-01..2026-09-30"]),
        ("revenue over the past 2 weeks", ["2026-09-17..2026-09-30"]),
        ("between 2026-01-15 and 2026-02-10", ["2026-01-15..2026-02-10"]),
        ("revenue for 2026-07", ["2026-07"]),
        ("What will revenue be next quarter?", []),  # the future is a horizon, not a period
        ("forecast the next 3 months", []),
        ("How are we doing?", []),
    ],
)
def test_periods_are_resolved_against_the_data(text: str, expected: list[str]) -> None:
    assert resolve_periods(text, START, END)[0] == expected


def test_relative_periods_follow_the_end_of_the_data_not_the_calendar() -> None:
    assert resolve_periods("last quarter", START, date(2026, 8, 15))[0] == ["2026-Q2"]
    assert resolve_periods("this quarter", START, date(2026, 8, 15))[0] == ["2026-Q3"]
    assert resolve_periods("last year", START, date(2025, 12, 31))[0] == ["2025"]
    assert resolve_periods("revenue growth year over year", START, END) == ([], "year_over_year")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("over the next three months", (3, "month")),
        ("next quarter", (3, "month")),
        ("next month", (1, "month")),
        ("the coming 6 weeks", (6, "week")),
        ("next year", (12, "month")),
        ("next 5 years", (24, "month")),  # capped
        ("last quarter", None),
    ],
)
def test_forecast_horizon(text: str, expected: tuple[int, str] | None) -> None:
    assert resolve_horizon(text) == expected


# --------------------------------------------------------------------------- reading the question


def test_metrics_dimensions_and_filters_are_read_from_the_question(retail_env: PipelineEnv) -> None:
    profile = retail_env.dataset.profile
    parsed = parse_question(
        "Revenue and gross margin by region for Electronics in July 2026", profile
    )
    assert parsed.metrics == ["revenue", "gross_margin"]
    assert parsed.dimensions == ["region"]
    assert [(f.column, f.value) for f in parsed.filters] == [("category", "Electronics")]
    assert parsed.periods == ["2026-07"]

    assert parse_question("total sales", profile).metrics == ["revenue"]
    assert parse_question("how many customers bought", profile).metrics == ["customer_count"]
    assert parse_question("Any anomalies in online sales?", profile).filters[0].value == "Online"
    # A product called "Rain Jacket" is not a question about the weather.
    assert parse_question("How is Rain Jacket selling?", profile).missing_concepts == []
    assert parse_question("Did advertising cause the drop?", profile).missing_concepts == [
        "advertising or marketing spend"
    ]


# --------------------------------------------------------------------------- rule-based plans

RULE_PLANS = [
    ("Why did revenue decline in Q3?", "root_cause", ["compare_periods", "compare_periods", "analyze_revenue_decomposition", "detect_anomalies"]),
    ("Which products are responsible for the decline?", "root_cause", ["compare_periods", "compare_periods", "analyze_revenue_decomposition", "detect_anomalies"]),
    ("What is likely to happen to revenue over the next three months?", "forecast", ["forecast", "analyze_trend"]),
    ("Did price changes appear to affect demand?", "elasticity", ["calculate_elasticity", "analyze_trend"]),
    ("Which products should we prioritize next quarter?", "ranking", ["analyze_dimension_performance", "forecast"]),
    ("Which customer segments are becoming less valuable?", "segmentation", ["segment_customers"]),
    ("What was total revenue in 2025?", "kpi", ["calculate_kpi"]),
    ("How did Q3 compare with Q2?", "comparison", ["compare_periods"]),
    ("How has revenue trended over time?", "trend", ["analyze_trend"]),
    ("Were there any unusual weeks in revenue?", "anomaly", ["detect_anomalies"]),
    ("Describe the dataset", "profile", ["inspect_dataset", "profile_data"]),
    ("What should we do to improve revenue?", "recommendation",
     ["compare_periods", "compare_periods", "analyze_revenue_decomposition", "detect_anomalies",
      "analyze_dimension_performance", "forecast", "calculate_elasticity", "segment_customers"]),
]  # fmt: skip


@pytest.mark.parametrize(
    ("question", "category", "tools"), RULE_PLANS, ids=[q[0][:40] for q in RULE_PLANS]
)
def test_rule_planner_chooses_the_expected_investigation(
    retail_env: PipelineEnv, question: str, category: str, tools: list[str]
) -> None:
    result, events = plan(retail_env, question)
    assert result.planner == "rules"
    assert result.intent.category.value == category
    assert [t.tool for t in result.tasks] == tools
    assert [t.id for t in result.tasks] == [f"t{i}" for i in range(1, len(tools) + 1)]
    for task in result.tasks:
        spec = retail_env.ctx.registry.get(task.tool)
        assert spec is not None
        assert task.agent in spec.agents  # each step goes to the agent that owns the tool
        assert task.arguments["dataset_id"] == retail_env.dataset_id
        spec.input_model.model_validate(task.arguments)  # executable as written
        assert task.title
        assert task.rationale
    assert events[-1].kind == "plan"
    assert events[-1].agent is AgentName.PLANNER


def test_root_cause_plan_details(retail_env: PipelineEnv) -> None:
    result, _ = plan(retail_env, "Why did revenue decline in Q3?")
    primary, yoy, decomposition, anomalies = result.tasks
    assert primary.purpose == "primary_comparison"
    assert (primary.arguments["current_period"], primary.arguments["comparison_period"]) == (
        "2026-Q3",
        "2026-Q2",
    )
    assert yoy.purpose == "yoy_check"
    assert yoy.arguments["comparison_period"] == "2025-Q3"
    assert yoy.required is False
    # Arguments equal to a tool's default are omitted from the plan; revenue is the default metric.
    assert decomposition.tool == "analyze_revenue_decomposition"
    assert decomposition.arguments.get("metric", "revenue") == "revenue"
    assert anomalies.required is False
    assert (result.intent.current_period, result.intent.comparison_period) == ("2026-Q3", "2026-Q2")
    assert result.intent.wants_recommendation is True


def test_filters_named_in_the_question_reach_every_step(retail_env: PipelineEnv) -> None:
    result, _ = plan(retail_env, "Why did revenue fall in the West region last quarter?")
    assert result.tasks
    for task in result.tasks:
        assert task.arguments["filters"] == [{"column": "region", "value": "West"}]


# --------------------------------------------------------------------------- refusing honestly


def test_metric_the_dataset_cannot_support_is_refused_with_the_reason(
    minimal_env: PipelineEnv,
) -> None:
    result, _ = plan(minimal_env, "What was our profit in 2025?")
    assert result.intent.category is IntentCategory.UNSUPPORTED
    assert result.tasks == []
    assert result.intent.unsupported_reason is not None
    assert result.intent.unsupported_reason.startswith(
        "The dataset does not contain sufficient information to calculate profit."
    )
    assert result.intent.missing_concepts == ["profit"]


@pytest.mark.parametrize(
    ("question", "fragment"),
    [
        ("Did price changes affect demand?", "needs a units column"),
        ("Which customer segments are most valuable?", "no customer identifier"),
        ("What is our employee headcount?", "sufficient information to calculate employees"),
        ("What's the weather like tomorrow?", "no information about weather"),
        ("Write me a poem", "does not appear to be about the uploaded dataset"),
    ],
)
def test_unsupported_questions_get_no_tasks(
    minimal_env: PipelineEnv, question: str, fragment: str
) -> None:
    result, _ = plan(minimal_env, question)
    assert result.intent.category is IntentCategory.UNSUPPORTED
    assert result.tasks == []
    assert fragment in (result.intent.unsupported_reason or "")


def test_causal_question_about_a_missing_factor_still_analyses_what_exists(
    retail_env: PipelineEnv,
) -> None:
    result, _ = plan(retail_env, "Did advertising cause the revenue decline?")
    assert result.intent.category is IntentCategory.ROOT_CAUSE
    assert result.intent.is_causal_question is True
    assert result.intent.missing_concepts == ["advertising or marketing spend"]
    assert "compare_periods" in [t.tool for t in result.tasks]


# --------------------------------------------------------------------------- validation


def test_validation_drops_what_does_not_exist_and_deduplicates(retail_env: PipelineEnv) -> None:
    profile = retail_env.dataset.profile
    proposed = [
        RawTask("calculate_kpi", {"metric": "revenue"}, "ok", "r"),
        RawTask("calculate_kpi", {"metric": "revenue"}, "duplicate", "r"),
        RawTask("calculate_kpi", {"metric": "ad_spend"}, "unknown metric", "r"),
        RawTask("calculate_kpi", {"metric": "revenue", "group_by": "planet"}, "unknown column", "r"),
        RawTask("calculate_kpi", {"metric": "revenue", "period": "last tuesday"}, "bad period", "r"),
        RawTask("calculate_kpi", {"metric": "revenue", "bogus": 1}, "bad argument", "r"),
        RawTask("summon_oracle", {}, "unknown tool", "r"),
        RawTask("calculate_kpi", {"metric": "units", "filters": [{"column": "moon", "value": "x"}]}, "bad filter", "r"),
        RawTask("forecast", {"metric": "units"}, "also ok", "r"),
    ]  # fmt: skip
    validated = validate_tasks(
        proposed, registry=retail_env.ctx.registry, profile=profile,
        dataset_id=retail_env.dataset_id, max_tasks=10,
    )  # fmt: skip
    assert [(t.id, t.tool, t.agent.value) for t in validated.tasks] == [
        ("t1", "calculate_kpi", "data_analyst"),
        ("t2", "forecast", "ml_analyst"),
    ]
    assert validated.unavailable_metrics == ["ad_spend"]
    assert len(validated.notes) == 6
    assert any("unknown tool 'summon_oracle'" in n for n in validated.notes)

    capped = validate_tasks(
        [RawTask("calculate_kpi", {"metric": m}, m, "r") for m in ("revenue", "units", "cost")],
        registry=retail_env.ctx.registry, profile=profile, dataset_id=retail_env.dataset_id, max_tasks=2,
    )  # fmt: skip
    assert len(capped.tasks) == 2
    assert any("limited to 2" in n for n in capped.notes)


# --------------------------------------------------------------------------- LLM planner


def llm_plan(tasks: list[tuple[str, dict[str, Any]]], **overrides: Any) -> LLMPlan:
    fields: dict[str, Any] = {
        "category": "comparison", "metrics": ["revenue"], "dimensions": [], "current_period": "2026-Q3",
        "comparison_period": "2026-Q2", "is_causal_question": False, "wants_recommendation": False,
        "missing_concepts": [], "unsupported_reason": None,
        "tasks": [
            LLMTask(tool=tool, arguments_json=json.dumps(args), rationale="Needed to answer.")
            for tool, args in tasks
        ],
    }  # fmt: skip
    return LLMPlan(**{**fields, **overrides})


COMPARE = (
    "compare_periods",
    {"metric": "revenue", "current_period": "2026-Q3", "comparison_period": "2026-Q2"},
)


def test_llm_plan_is_used_after_validation_with_titles_written_by_code(
    retail_env: PipelineEnv,
) -> None:
    answer = llm_plan([COMPARE, ("analyze_trend", {"metric": "revenue", "grain": "month"})])
    answer.tasks[0].rationale = "Revenue dropped 40% because of pricing."  # an invented claim
    llm = ScriptedLLM({"planner": [answer]})
    result, events = plan(retail_env, "How did the latest quarter go?", llm)

    assert result.planner == "llm"
    assert [t.tool for t in result.tasks] == ["compare_periods", "analyze_trend"]
    assert result.tasks[0].title == "Compare revenue: Q3 2026 vs Q2 2026"  # not the model's wording
    assert result.tasks[0].rationale == "Selected by the planner."  # the invented claim is gone
    assert result.tasks[1].rationale == "Needed to answer."
    assert result.tasks[0].purpose == "primary_comparison"
    kinds = [e.kind for e in events]
    assert kinds == ["llm_call", "plan"]
    call = events[0].detail
    assert (call["prompt"], call["prompt_version"], call["model"]) == (
        "planner",
        "planner-1",
        "scripted-1",
    )
    assert call["input_tokens"] == 100


def test_planner_prompt_contains_structure_and_resolved_periods_but_no_rows(
    retail_env: PipelineEnv,
) -> None:
    llm = ScriptedLLM({"planner": [llm_plan([COMPARE])]})
    plan(retail_env, "Why did revenue decline in Q3?", llm)
    prompt = llm.calls("planner")[0].prompt
    context = json.loads(prompt)
    assert context["resolved_by_code"]["periods_mentioned_in_question"] == ["2026-Q3"]
    assert context["resolved_by_code"]["suggested_comparison_period"] == "2026-Q2"
    assert context["resolved_by_code"]["same_period_a_year_earlier"] == "2025-Q3"
    assert {t["name"] for t in context["tools"]} == set(retail_env.ctx.registry.names())
    assert "revenue" in [m["name"] for m in context["dataset"]["metrics"]]
    by_name = {c["name"]: c for c in context["dataset"]["columns"]}
    assert by_name["region"]["values"] == ["North", "East", "South", "West"]
    assert "values" not in by_name["customer_id"]  # identifiers are never listed
    assert "C-0" not in prompt
    assert "ORD-" not in prompt


@pytest.mark.parametrize(
    "bad_tasks",
    [
        [("consult_crystal_ball", {"metric": "revenue"})],
        [("calculate_kpi", {"metric": "net_promoter_score"})],
        [("calculate_kpi", {"metric": "revenue", "group_by": "galaxy"})],
        [
            (
                "compare_periods",
                {"metric": "revenue", "current_period": "soon", "comparison_period": "2026-Q2"},
            )
        ],
        [],
    ],
)
def test_unusable_llm_plan_falls_back_to_rules_and_says_so(
    retail_env: PipelineEnv, bad_tasks: list[tuple[str, dict[str, Any]]]
) -> None:
    llm = ScriptedLLM({"planner": [llm_plan(bad_tasks)]})
    result, events = plan(retail_env, "Why did revenue decline in Q3?", llm)
    assert result.planner == "rules"
    assert result.intent.category is IntentCategory.ROOT_CAUSE
    assert result.tasks[0].tool == "compare_periods"
    assert any("rule-based plan was used" in n for n in result.notes)
    assert [e.kind for e in events] == ["llm_call", "fallback", "plan"]


def test_partly_valid_llm_plan_keeps_the_valid_steps(retail_env: PipelineEnv) -> None:
    llm = ScriptedLLM({"planner": [llm_plan([COMPARE, ("calculate_kpi", {"metric": "nps"})])]})
    result, _ = plan(retail_env, "How did Q3 go?", llm)
    assert result.planner == "llm"
    assert [t.tool for t in result.tasks] == ["compare_periods"]
    assert (
        result.intent.missing_concepts == []
    )  # an invented metric is not a fact about the question
    assert any("cannot be calculated" in n for n in result.notes)


def test_llm_failure_falls_back_to_rules(retail_env: PipelineEnv) -> None:
    llm = ScriptedLLM({"planner": [LLMError("timeout", "slow", retryable=True)]})
    result, events = plan(retail_env, "What was total revenue in 2025?", llm)
    assert result.planner == "rules"
    assert [t.tool for t in result.tasks] == ["calculate_kpi"]
    assert events[0].kind == "fallback"
    assert events[0].detail["reason"] == "timeout"


def test_llm_refusal_of_an_answerable_question_is_overruled(retail_env: PipelineEnv) -> None:
    refusal = llm_plan([], category="unsupported", unsupported_reason="I cannot help with that.")
    result, _ = plan(
        retail_env, "What was total revenue in 2025?", ScriptedLLM({"planner": [refusal]})
    )
    assert result.planner == "rules"
    assert result.intent.category is IntentCategory.KPI


LLAMAS = llm_plan(
    [], category="unsupported", metrics=[],
    unsupported_reason="The dataset has 9,999 rows about llamas because of a mix-up.",
)  # fmt: skip


def test_llm_can_decline_a_question_that_names_no_metric(retail_env: PipelineEnv) -> None:
    result, _ = plan(retail_env, "Tell me about the regions", ScriptedLLM({"planner": [LLAMAS]}))
    assert result.planner == "llm"
    assert result.intent.category is IntentCategory.UNSUPPORTED
    # The model's reason contained a number and a cause, so it is replaced by the standard sentence.
    assert (
        result.intent.unsupported_reason
        == "The available data is insufficient to answer this reliably."
    )


@pytest.mark.parametrize(
    ("env_name", "question", "expected"),
    [
        ("retail_env", "Tell me a joke", "does not appear to be about the uploaded dataset"),
        ("minimal_env", "Which customer segments are most valuable?", "no customer identifier"),
        (
            "minimal_env",
            "What was our profit in 2025?",
            "sufficient information to calculate profit",
        ),
    ],
)
def test_when_the_llm_and_the_rules_both_decline_the_standard_refusal_is_used(
    request: pytest.FixtureRequest, env_name: str, question: str, expected: str
) -> None:
    result, _ = plan(
        request.getfixturevalue(env_name), question, ScriptedLLM({"planner": [LLAMAS]})
    )
    assert result.intent.category is IntentCategory.UNSUPPORTED
    assert expected in (result.intent.unsupported_reason or "")


def test_whether_to_recommend_is_decided_by_code_not_by_the_llm(retail_env: PipelineEnv) -> None:
    why = llm_plan([COMPARE], category="root_cause", wants_recommendation=False)
    result, _ = plan(retail_env, "Why did revenue decline in Q3?", ScriptedLLM({"planner": [why]}))
    assert result.planner == "llm"
    assert result.intent.wants_recommendation is True

    lookup = llm_plan(
        [("calculate_kpi", {"metric": "revenue", "period": "2025"})],
        category="kpi", wants_recommendation=True,
    )  # fmt: skip
    result, _ = plan(
        retail_env, "What was total revenue in 2025?", ScriptedLLM({"planner": [lookup]})
    )
    assert result.planner == "llm"
    assert result.intent.wants_recommendation is False
