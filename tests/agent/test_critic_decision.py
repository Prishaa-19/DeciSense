"""Critic and decision agent, on the four demo scenarios and against a misbehaving LLM."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from decisense.agents.critic import Critic, CriticInput, LLMConcern, LLMCritique
from decisense.agents.decision import (
    CAUSAL_LIMIT,
    DecisionAgent,
    DecisionInput,
    LLMDecision,
    LLMRecommendation,
)
from decisense.agents.decision_rules import recommendation_values
from decisense.agents.planner import LLMPlan, LLMTask
from decisense.contracts.analysis import (
    AnalysisRecord,
    AnalysisStatus,
    AnswerOutcome,
    IssueSeverity,
    TaskOutcome,
    TaskStatus,
)
from decisense.contracts.evidence import ClaimType, Evidence, Finding
from decisense.evidence.grounding import check_text, evidence_names, evidence_values
from decisense.llm.base import LLMError
from tests.fakes import ScriptedLLM
from tests.helpers import PipelineEnv

SCENARIOS = {
    "root_cause": "Why did revenue decline in Q3?",
    "forecast": "What is likely to happen to revenue over the next three months?",
    "pricing": "Did price changes appear to affect demand?",
    "ranking": "Which products should we prioritize next quarter?",
    "segments": "Which customer segments are most valuable?",
    "anomaly": "Were there any unusual weeks in revenue?",
    "advice": "What should we do to improve revenue?",
}
Run = tuple[AnalysisRecord, list[Evidence]]


@pytest.fixture(scope="module")
def runs(retail_env: PipelineEnv) -> dict[str, Run]:
    return {name: retail_env.run(question) for name, question in SCENARIOS.items()}


# --------------------------------------------------------------------------- every scenario


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenario_completes_with_grounded_claims(runs: dict[str, Run], name: str) -> None:
    record, evidence = runs[name]
    assert record.status is AnalysisStatus.COMPLETED, record.error
    result = record.result
    assert result is not None
    assert result.outcome is AnswerOutcome.ANSWERED
    assert result.executive_answer
    assert result.answer_authored_by == "rules"
    assert record.critiques
    assert record.critiques[-1].passed
    assert not [
        i for c in record.critiques for i in c.issues if i.severity is IssueSeverity.BLOCKER
    ]

    by_id = {e.id: e for e in evidence}
    names = evidence_names(evidence)
    # Every finding cites evidence that exists, and its numbers match that evidence.
    for finding in result.findings:
        assert finding.evidence_ids
        cited = [by_id[e] for e in finding.evidence_ids]
        assert not check_text(finding.statement, evidence_values(cited), names), finding.statement
    # The executive answer is grounded in the analysis as a whole.
    assert not check_text(result.executive_answer, evidence_values(evidence), names)

    # Every recommendation cites findings, and every number in it is evidence or recorded arithmetic.
    finding_ids = {f.id for f in result.findings}
    assert result.recommendations, f"{name} should produce at least one recommendation"
    for rec in result.recommendations:
        assert set(rec.finding_ids) <= finding_ids
        assert set(rec.evidence_ids) <= set(by_id)
        values = recommendation_values(rec, evidence)
        for text in (
            rec.action,
            rec.reason,
            rec.expected_impact,
            rec.risk,
            *rec.monitor,
            *rec.assumptions,
        ):
            assert not check_text(text, values, names), f"{rec.rule}: {text}"
        assert rec.authored_by == "rules"
        assert 0 < rec.confidence <= 1
    assert [r.priority for r in result.recommendations] == list(
        range(1, len(result.recommendations) + 1)
    )

    # Charts point at evidence; the confidence score is the weighted mean of its factors.
    assert result.charts
    assert all(chart.evidence_id in by_id for chart in result.charts)
    confidence = result.confidence
    assert confidence is not None
    weight = sum(f.weight for f in confidence.factors)
    assert confidence.score == pytest.approx(
        sum(f.score * f.weight for f in confidence.factors) / weight, abs=0.006
    )
    assert all(f.explanation for f in confidence.factors)


def test_root_cause_scenario_finds_the_planted_driver_through_a_critic_loop(
    runs: dict[str, Run],
) -> None:
    record, _ = runs["root_cause"]
    assert record.plan is not None
    result = record.result
    assert result is not None
    # The critic asked for a drill-down, the graph looped once, and the second review passed.
    assert [c.passed for c in record.critiques] == [False, True]
    follow_up = record.critiques[0].follow_up_tasks[0]
    assert follow_up.origin == "critic_followup"
    assert follow_up.tool == "analyze_revenue_decomposition"
    assert follow_up.arguments["filters"] == [{"column": "category", "value": "Electronics"}]
    assert record.plan.tasks[-1].id == follow_up.id

    assert "Electronics" in result.executive_answer
    assert "West" in result.executive_answer
    top = result.recommendations[0]
    assert top.rule == "address_concentrated_decline"
    assert "Electronics" in top.action
    assert "West" in top.action
    assert top.impact is not None
    # The impact figure is exactly the documented arithmetic on an evidence value.
    assert top.impact.value == pytest.approx(
        0.5 * abs(top.impact.inputs["member_change"]), abs=0.01
    )
    assert any("where the change occurred" in limit for limit in result.limitations)
    types = {f.type for f in result.findings}
    assert {ClaimType.FACT, ClaimType.INFERENCE} <= types


def test_forecast_scenario_reports_model_choice_uncertainty_and_its_own_weakness(
    runs: dict[str, Run],
) -> None:
    record, _ = runs["forecast"]
    result = record.result
    assert result is not None
    by_topic = {f.topic: f for f in result.findings}
    assert by_topic["forecast"].type is ClaimType.FORECAST
    assert "prediction interval" in by_topic["forecast"].statement
    assert "backtested" in by_topic["model_selection"].statement
    assert by_topic["forecast_momentum"].facts["lean"] == "optimistic"
    assert "may therefore be optimistic" in result.executive_answer
    assert result.limitations == ["The forecast may not reflect the recent change in level."]
    assert any(c.type == "forecast" for c in result.charts)
    factor_names = {f.name for f in (result.confidence.factors if result.confidence else [])}
    assert "Forecast model performance" in factor_names


def test_pricing_scenario_never_claims_causation(runs: dict[str, Run]) -> None:
    record, _ = runs["pricing"]
    result = record.result
    assert result is not None
    assert "is associated with" in result.executive_answer
    assert "cannot establish what caused" in result.executive_answer
    estimate = next(f for f in result.findings if f.topic == "elasticity")
    assert estimate.type is ClaimType.INFERENCE
    assert any("not a proven causal effect" in c for c in estimate.caveats)
    assert any("not proof of cause and effect" in limit for limit in result.limitations)
    assert result.recommendations[0].rule in {
        "controlled_price_test", "pricing_not_a_revenue_lever", "no_reliable_price_signal",
    }  # fmt: skip


def test_trace_is_structured_and_contains_no_reasoning_text(runs: dict[str, Run]) -> None:
    record, _ = runs["root_cause"]
    kinds = [e.kind for e in record.trace]
    assert kinds[0] == "plan"
    assert kinds[-1] == "decision"
    assert kinds.count("critique") == 2
    assert kinds.count("tool_call") == 5
    assert [e.seq for e in record.trace] == list(range(1, len(record.trace) + 1))
    agents = {e.agent.value for e in record.trace}
    assert agents == {"planner", "data_analyst", "critic", "decision"}
    for event in record.trace:
        assert (
            set(event.detail) & {"reasoning", "thinking", "chain_of_thought", "scratchpad"} == set()
        )
    meta = record.metadata
    assert meta is not None
    assert meta.llm_provider == "none"
    assert meta.tool_transport == "mcp"
    assert meta.tool_versions["compare_periods"] == "1.0.0"
    assert len(next(iter(meta.dataset_versions.values()))) == 64


# --------------------------------------------------------------------------- critic


def critic_input(
    env: PipelineEnv, record: AnalysisRecord, evidence: list[Evidence], **overrides: Any
) -> CriticInput:
    assert record.plan is not None
    assert record.result is not None
    fields: dict[str, Any] = {
        "plan": record.plan, "outcomes": record.task_outcomes, "evidence": evidence,
        "findings": list(record.result.findings), "iteration": 1, "loops_remaining": 2,
        "calls_remaining": 10, "profile": env.dataset.profile, "dataset_id": env.dataset_id,
    }  # fmt: skip
    return CriticInput(**{**fields, **overrides})


def review(env: PipelineEnv, data: CriticInput, llm: Any = None) -> Any:
    return asyncio.run(Critic(env.ctx.registry, llm).review(data))


def test_critic_removes_claims_that_fail_verification(
    retail_env: PipelineEnv, runs: dict[str, Run]
) -> None:
    record, evidence = runs["forecast"]
    assert record.result is not None
    forecast_evidence = next(
        e for e in evidence if e.provenance and e.provenance.tool == "forecast"
    )
    trend_evidence = next(
        e for e in evidence if e.provenance and e.provenance.tool == "analyze_trend"
    )
    good = list(record.result.findings)
    bad = [
        Finding(id="f_90", type=ClaimType.FACT, statement="Revenue will be 999.9K next quarter.",
                evidence_ids=[forecast_evidence.id], topic="invented_number"),
        Finding(id="f_91", type=ClaimType.FACT, statement="Revenue is forecast to hold steady.",
                evidence_ids=[forecast_evidence.id], topic="forecast_as_fact"),
        Finding(id="f_92", type=ClaimType.FACT, statement="Revenue fell because of weak marketing.",
                evidence_ids=[trend_evidence.id], topic="causal"),
        Finding(id="f_93", type=ClaimType.FACT, statement="Something happened.",
                evidence_ids=["ev_missing"], topic="dangling"),
        Finding(id="f_94", type=ClaimType.FACT, statement="Nothing supports this.", evidence_ids=[], topic="bare"),
        Finding(id="f_95", type=ClaimType.INFERENCE, statement="So the outlook is weak.",
                evidence_ids=[trend_evidence.id], derived_from=["f_92"], topic="orphan"),
    ]  # fmt: skip
    result = review(retail_env, critic_input(retail_env, record, evidence, findings=good + bad))

    assert [f.id for f in result.findings] == [f.id for f in good]  # exactly the bad ones are gone
    codes = {
        i.target_id: i.code for i in result.critique.issues if i.severity is IssueSeverity.BLOCKER
    }
    assert codes == {
        "f_90": "ungrounded_number",
        "f_91": "claim_typing",
        "f_92": "causal_language",
        "f_93": "unknown_evidence",
        "f_94": "finding_without_evidence",
        "f_95": "unsupported_inference",
    }
    assert result.critique.passed is False
    assert result.critique.score == 0.0
    assert {"references", "grounding", "claim_typing", "intent_coverage", "conflicts"} <= set(
        result.critique.checks_run
    )


def test_critic_repairs_a_plan_that_is_missing_its_core_step(retail_env: PipelineEnv) -> None:
    # An LLM plans a root-cause question with only an anomaly scan.
    incomplete = LLMPlan(
        category="root_cause", metrics=["revenue"], dimensions=[], current_period="2026-Q3",
        comparison_period="2026-Q2", is_causal_question=False, wants_recommendation=True,
        missing_concepts=[], unsupported_reason=None,
        tasks=[LLMTask(tool="detect_anomalies", arguments_json='{"metric": "revenue", "grain": "week"}',
                       rationale="Look for odd weeks.")],
    )  # fmt: skip
    record, _ = retail_env.run(
        "Why did revenue decline in Q3?", ScriptedLLM({"planner": [incomplete]})
    )
    assert record.status is AnalysisStatus.COMPLETED
    assert record.plan is not None
    assert record.plan.planner == "llm"
    first = record.critiques[0]
    assert first.passed is False
    assert "compare_periods" in [t.tool for t in first.follow_up_tasks]
    assert all(t.origin == "critic_followup" for t in first.follow_up_tasks)
    # After the loop the comparison exists and the question is answered.
    assert record.result is not None
    assert record.result.outcome is AnswerOutcome.ANSWERED
    assert any(f.topic == "period_change" for f in record.result.findings)
    assert record.critiques[-1].passed


def test_critic_loop_is_bounded(retail_env: PipelineEnv) -> None:
    record, _ = retail_env.run("Why did revenue decline in Q3?", max_critic_loops=0)
    assert len(record.critiques) == 1
    assert record.critiques[0].follow_up_tasks == []  # no loops allowed, so no follow-ups scheduled
    assert record.result is not None
    assert record.result.outcome is AnswerOutcome.ANSWERED

    tight, _ = retail_env.run("What should we do to improve revenue?", max_tool_calls=3)
    assert tight.status is AnalysisStatus.COMPLETED
    executed = [o for o in tight.task_outcomes if o.status is not TaskStatus.SKIPPED]
    assert len(executed) == 3  # the budget, not the plan, decides how many tools run
    assert any(o.error_code == "budget_exhausted" for o in tight.task_outcomes)


def test_failed_core_calculation_means_insufficient_data_not_a_guess(
    retail_env: PipelineEnv,
) -> None:
    record, evidence = retail_env.run("What was our profit in 2023?")
    assert record.status is AnalysisStatus.COMPLETED
    result = record.result
    assert result is not None
    assert result.outcome is AnswerOutcome.INSUFFICIENT_DATA
    assert result.executive_answer.startswith(
        "The available data is insufficient to answer this reliably."
    )
    assert "There is no data for 2023" in result.executive_answer
    assert result.recommendations == []
    assert result.confidence is None
    assert evidence == []
    assert any(i.code == "missing_core_evidence" for i in record.critiques[-1].issues)


def test_llm_advice_is_added_only_if_it_passes_the_same_checks(
    retail_env: PipelineEnv, runs: dict[str, Run]
) -> None:
    record, evidence = runs["ranking"]
    advice = LLMCritique(
        concerns=[
            LLMConcern(finding_id="f_1", concern="Growth is measured against a single quarter, which may be unrepresentative."),
            LLMConcern(finding_id=None, concern="Revenue actually fell 73.2% in the East."),
            LLMConcern(finding_id=None, concern="The ranking changed because of a pricing error."),
        ]
    )  # fmt: skip
    llm = ScriptedLLM({"critic": [advice]})
    result = review(retail_env, critic_input(retail_env, record, evidence), llm)
    from_llm = [i for i in result.critique.issues if i.source == "llm"]
    assert [i.message for i in from_llm] == [
        "Growth is measured against a single quarter, which may be unrepresentative."
    ]
    assert result.critique.passed is True  # advice lowers the score but cannot fail the review
    baseline = review(retail_env, critic_input(retail_env, record, evidence)).critique.score
    assert result.critique.score == pytest.approx(baseline - 0.04)
    assert [e.kind for e in result.events] == ["llm_call", "critique"]

    broken = ScriptedLLM({"critic": [LLMError("server", "down")]})
    fallback = review(retail_env, critic_input(retail_env, record, evidence), broken)
    assert fallback.critique.passed is True
    assert fallback.events[0].kind == "fallback"


# --------------------------------------------------------------------------- decision with an LLM


def decide(record: AnalysisRecord, evidence: list[Evidence], env: PipelineEnv, llm: Any) -> Any:
    assert record.plan is not None
    assert record.result is not None
    data = DecisionInput(
        plan=record.plan, outcomes=record.task_outcomes, evidence=evidence,
        findings=list(record.result.findings), critique=record.critiques[-1], profile=env.dataset.profile,
    )  # fmt: skip
    return asyncio.run(DecisionAgent(llm).decide(data))


def rewrite(
    candidate_id: str | None, action: str, finding_ids: list[str] | None = None, **fields: str
) -> LLMRecommendation:
    return LLMRecommendation(
        candidate_id=candidate_id, finding_ids=finding_ids or [], action=action,
        reason=fields.get("reason", ""), expected_impact=fields.get("expected_impact", ""),
        risk=fields.get("risk", ""), monitor=[],
    )  # fmt: skip


def test_llm_rewrite_is_accepted_when_it_stays_within_the_evidence(
    retail_env: PipelineEnv, runs: dict[str, Run]
) -> None:
    record, evidence = runs["root_cause"]
    answer = (
        "Revenue fell 11.4% between Q2 2026 and Q3 2026. Electronics accounts for 90.0% of the decline, "
        "and within Electronics the West region accounts for 55.9%."
    )
    proposal = LLMDecision(
        executive_answer=answer,
        recommendations=[
            rewrite("rec_1", "Send a team to review Electronics in the West region, where the decline is concentrated.",
                    reason="Electronics accounts for 90.0% of the decline in revenue."),
        ],
    )  # fmt: skip
    outcome = decide(record, evidence, retail_env, ScriptedLLM({"decision": [proposal]}))
    result = outcome.result
    assert result.executive_answer == answer
    assert result.answer_authored_by == "llm"
    top = result.recommendations[0]
    assert top.authored_by == "llm"
    assert top.action.startswith("Send a team")
    assert top.rule == "address_concentrated_decline"  # still tied to the rule and its findings
    assert top.impact is not None
    assert top.expected_impact  # an empty rewrite field keeps the rule's text
    assert [e.kind for e in outcome.events] == ["llm_call", "decision"]


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        (
            "Revenue fell 23.7% in Q3 2026, mostly in Electronics.",
            "does not match any calculated value",
        ),
        ("Revenue fell 11.4% because of weaker demand for Electronics.", "asserts a cause"),
        ("Revenue rose 11.4% from Q2 2026 to Q3 2026.", "contradicts the direction"),
        ("", "empty or too long"),
    ],
)
def test_llm_answer_that_invents_or_overreaches_is_discarded(
    retail_env: PipelineEnv, runs: dict[str, Run], answer: str, problem: str
) -> None:
    record, evidence = runs["root_cause"]
    assert record.result is not None
    proposal = LLMDecision(executive_answer=answer, recommendations=[])
    outcome = decide(record, evidence, retail_env, ScriptedLLM({"decision": [proposal]}))
    assert (
        outcome.result.executive_answer == record.result.executive_answer
    )  # the rule-generated text
    assert outcome.result.answer_authored_by == "rules"
    rejection = next(e for e in outcome.events if e.kind == "fallback")
    assert any(problem in reason for reason in rejection.detail["reasons"])


def test_llm_recommendations_are_checked_one_by_one(
    retail_env: PipelineEnv, runs: dict[str, Run]
) -> None:
    record, evidence = runs["ranking"]
    assert record.result is not None
    drafts = {r.id: r for r in record.result.recommendations}
    ranking_finding = next(f.id for f in record.result.findings if f.topic == "ranking")
    proposal = LLMDecision(
        executive_answer=record.result.executive_answer,
        recommendations=[
            # 1. A rewrite that invents a number: rejected, the draft is kept.
            rewrite("rec_1", "Prioritise Running Shoes to capture a 42% uplift."),
            # 2. A clean rewrite: accepted.
            rewrite("rec_2", "Decide within the quarter whether to fix or drop the three lowest-scoring products."),
            # 3. New, citing a real finding, no unverified numbers: accepted.
            rewrite(None, "Set a quarterly review of the ranking so that changes are caught early.", [ranking_finding]),
            # 4. New, citing a finding that does not exist: rejected.
            rewrite(None, "Open a new store.", ["f_999"]),
            # 5. New, with a causal claim: rejected.
            rewrite(None, "Cut prices, since high prices caused the weak sales.", [ranking_finding]),
            # 6. A rewrite of a draft that does not exist: ignored.
            rewrite("rec_77", "Do something else."),
        ],
    )  # fmt: skip
    outcome = decide(record, evidence, retail_env, ScriptedLLM({"decision": [proposal]}))
    recs = outcome.result.recommendations

    assert recs[0].action == drafts["rec_1"].action
    assert recs[0].authored_by == "rules"
    assert recs[1].action.startswith("Decide within the quarter")
    assert recs[1].authored_by == "llm"
    assert recs[2].rule == "llm_proposed"
    assert recs[2].finding_ids == [ranking_finding]
    assert recs[2].evidence_ids
    # rec_3 was not mentioned by the model; it may not be dropped silently.
    assert recs[3].action == drafts["rec_3"].action
    assert len(recs) == 4
    assert [r.priority for r in recs] == [1, 2, 3, 4]
    assert all("Open a new store" not in r.action and "caused" not in r.action for r in recs)
    rejections = [e.title for e in outcome.events if e.kind == "fallback"]
    assert rejections == [
        "LLM rewrite of rec_1 rejected",
        "LLM-proposed recommendation rejected",
        "LLM-proposed recommendation rejected",
    ]


def test_llm_answer_keeps_the_caveats_the_question_requires(retail_env: PipelineEnv) -> None:
    record, evidence = retail_env.run("Did advertising cause the revenue decline?")
    assert record.result is not None
    verified = record.result.findings[0].statement  # passes every check, but has no caveats
    proposal = LLMDecision(executive_answer=verified, recommendations=[])
    outcome = decide(record, evidence, retail_env, ScriptedLLM({"decision": [proposal]}))
    answer = outcome.result.executive_answer
    assert outcome.result.answer_authored_by == "llm"
    assert answer.startswith(verified)
    assert "The dataset has no data on advertising or marketing spend" in answer
    assert answer.endswith(CAUSAL_LIMIT)


def test_llm_cannot_add_recommendations_to_a_plain_lookup(retail_env: PipelineEnv) -> None:
    record, evidence = retail_env.run("What was total revenue in 2025?")
    assert record.result is not None
    assert record.result.recommendations == []
    kpi = record.result.findings[0].id
    proposal = LLMDecision(
        executive_answer=record.result.executive_answer,
        recommendations=[rewrite(None, "Launch a loyalty programme.", [kpi])],
    )
    outcome = decide(record, evidence, retail_env, ScriptedLLM({"decision": [proposal]}))
    assert outcome.result.recommendations == []


def test_decision_survives_an_llm_outage(retail_env: PipelineEnv, runs: dict[str, Run]) -> None:
    record, evidence = runs["forecast"]
    assert record.result is not None
    outcome = decide(
        record,
        evidence,
        retail_env,
        ScriptedLLM({"decision": [LLMError("rate_limit", "busy", retryable=True)]}),
    )
    assert outcome.result.executive_answer == record.result.executive_answer
    assert [r.action for r in outcome.result.recommendations] == [
        r.action for r in record.result.recommendations
    ]
    assert outcome.events[0].kind == "fallback"
    assert outcome.events[0].detail["reason"] == "rate_limit"


def test_decision_prompt_sends_statements_not_data(
    retail_env: PipelineEnv, runs: dict[str, Run]
) -> None:
    record, evidence = runs["segments"]
    assert record.result is not None
    llm = ScriptedLLM(
        {
            "decision": [
                LLMDecision(executive_answer=record.result.executive_answer, recommendations=[])
            ]
        }
    )
    decide(record, evidence, retail_env, llm)
    prompt = llm.calls("decision")[0].prompt
    assert record.result.findings[0].statement[:40] in prompt
    assert "C-0" not in prompt  # no customer identifiers
    assert "ORD-" not in prompt
    assert len(prompt) < 20_000


def test_outcome_is_partial_when_a_required_step_fails(
    retail_env: PipelineEnv, runs: dict[str, Run]
) -> None:
    record, evidence = runs["root_cause"]
    assert record.plan is not None
    failed = [
        TaskOutcome(task_id=o.task_id, tool=o.tool, agent=o.agent, status=TaskStatus.FAILED,
                    error_code="timeout", error_message="too slow")
        if o.tool == "analyze_revenue_decomposition" and o.task_id == "t3" else o
        for o in record.task_outcomes
    ]  # fmt: skip
    patched = record.model_copy(update={"task_outcomes": failed})
    outcome = decide(patched, evidence, retail_env, None)
    assert outcome.result.outcome is AnswerOutcome.PARTIAL
    confidence = outcome.result.confidence
    assert confidence is not None
    coverage = next(f for f in confidence.factors if f.name == "Evidence coverage")
    assert coverage.score < 1.0
