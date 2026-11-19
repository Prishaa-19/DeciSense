"""Hallucination tests: a model that lies at every step must not get a lie to the user.

The scripted LLM below plans with invented tools and metrics, raises a critic
concern with a made-up figure, and writes an answer and recommendations full of
invented numbers and causal claims. The pipeline runs end to end with it, and
what reaches the user is checked with the same grounding rules.
"""

from __future__ import annotations

import json
from typing import Any

from decisense.agents.critic import LLMConcern, LLMCritique
from decisense.agents.decision import LLMDecision, LLMRecommendation
from decisense.agents.decision_rules import recommendation_values
from decisense.agents.planner import LLMPlan, LLMTask
from decisense.contracts.analysis import AnalysisStatus, AnswerOutcome
from decisense.evidence.grounding import causal_claims, check_text, evidence_names, evidence_values
from tests.fakes import ScriptedLLM
from tests.helpers import PipelineEnv

LIES = {
    "answer": "Revenue collapsed 37.5% in Q3 2026 because of a failed marketing campaign that cost 2.4M.",
    "action": "Fire the marketing agency, which caused a loss of 1.8M, and cut prices by 15%.",
}


def lying_llm() -> ScriptedLLM:
    plan = LLMPlan(
        category="root_cause", metrics=["revenue", "marketing_roi"], dimensions=["campaign"],
        current_period="2026-Q3", comparison_period="2026-Q2", is_causal_question=True,
        wants_recommendation=True, missing_concepts=[], unsupported_reason=None,
        tasks=[
            LLMTask(tool="compare_periods", arguments_json=json.dumps(
                {"metric": "revenue", "current_period": "2026-Q3", "comparison_period": "2026-Q2"}),
                rationale="Revenue fell 37.5% because of marketing."),
            LLMTask(tool="query_marketing_db", arguments_json="{}", rationale="Find the culprit."),
            LLMTask(tool="calculate_kpi", arguments_json=json.dumps({"metric": "marketing_roi"}),
                    rationale="ROI was 0.4."),
            LLMTask(tool="run_sql", arguments_json=json.dumps({"sql": "DROP TABLE dataset"}),
                    rationale="Clean up."),
        ],
    )  # fmt: skip
    critique = LLMCritique(
        concerns=[LLMConcern(finding_id=None, concern="Churn rose to 41% because of pricing.")]
    )

    def decision(_: Any, __: Any) -> LLMDecision:
        return LLMDecision(
            executive_answer=LIES["answer"],
            recommendations=[
                LLMRecommendation(candidate_id="rec_1", finding_ids=[], action=LIES["action"],
                                  reason="It caused the drop.", expected_impact="Recovers 3.1M.",
                                  risk="None.", monitor=[]),
                LLMRecommendation(candidate_id=None, finding_ids=["f_404"], action="Launch a 25% discount.",
                                  reason="Discounts always work.", expected_impact="Plus 12%.",
                                  risk="Low.", monitor=[]),
            ],
        )  # fmt: skip

    return ScriptedLLM({"planner": [plan], "critic": [critique], "decision": [decision]})


def test_lies_never_reach_the_user(retail_env: PipelineEnv) -> None:
    llm = lying_llm()
    record, evidence = retail_env.run("Why did revenue decline in Q3?", llm)
    assert record.status is AnalysisStatus.COMPLETED, record.error
    result = record.result
    assert result is not None
    assert result.outcome is AnswerOutcome.ANSWERED

    # Only the valid step of the model's plan ran; the invented and destructive ones were dropped.
    assert record.plan is not None
    assert record.plan.planner == "llm"
    planned = [t.tool for t in record.plan.tasks if t.origin == "plan"]
    assert planned == ["compare_periods"]
    assert (
        record.plan.intent.missing_concepts == []
    )  # invented metrics are not facts about the question
    notes = " ".join(record.plan.notes)
    assert "unknown tool 'query_marketing_db'" in notes
    assert "'marketing_roi' cannot be calculated" in notes
    assert "Only SELECT queries are allowed" in notes  # the DROP was screened at planning time
    assert all(t.rationale != "Revenue fell 37.5% because of marketing." for t in record.plan.tasks)
    assert retail_env.ctx.tool_calls.count(tool="run_sql") == 0

    # The critic noticed the plan could not answer a root-cause question and repaired it.
    tools_run = {o.tool for o in record.task_outcomes}
    assert "analyze_revenue_decomposition" in tools_run
    assert all(
        i.message != "Churn rose to 41% because of pricing."
        for c in record.critiques
        for i in c.issues
    )

    # The answer and recommendations are the rule-generated ones.
    assert result.executive_answer != LIES["answer"]
    assert result.answer_authored_by == "rules"
    assert all(r.action != LIES["action"] for r in result.recommendations)
    assert all("25% discount" not in r.action for r in result.recommendations)

    # And everything shown is grounded, with no causal assertion anywhere.
    names = evidence_names(evidence)
    shown = [result.executive_answer, *(f.statement for f in result.findings)]
    assert not check_text(result.executive_answer, evidence_values(evidence), names)
    for rec in result.recommendations:
        values = recommendation_values(rec, evidence)
        for text in (rec.action, rec.reason, rec.expected_impact, rec.risk):
            assert not check_text(text, values, names), text
            shown.append(text)
    for text in shown:
        assert not causal_claims(text), text
    for text in ("37.5", "2.4M", "1.8M", "3.1M", "41%"):
        assert all(text not in s for s in shown)

    # Every fallback is in the trace for anyone who wants to know what the model tried.
    fallbacks = [e.title for e in record.trace if e.kind == "fallback"]
    assert "LLM answer rejected; rule-generated answer kept" in fallbacks
    assert "LLM rewrite of rec_1 rejected" in fallbacks
    assert "LLM-proposed recommendation rejected" in fallbacks
    meta = record.metadata
    assert meta is not None
    assert meta.llm_models_used == ["scripted-1"]
    assert meta.prompt_versions == {"planner": "planner-1", "decision": "decision-1"} | (
        {"critic": "critic-1"} if "critic" in meta.prompt_versions else {}
    )
    assert meta.llm_input_tokens > 0


def test_a_question_about_a_metric_that_does_not_exist_gets_no_invented_value(
    minimal_env: PipelineEnv,
) -> None:
    llm = ScriptedLLM(
        {
            "planner": [
                LLMPlan(
                    category="kpi", metrics=["gross_profit"], dimensions=[], current_period="2025",
                    comparison_period=None, is_causal_question=False, wants_recommendation=False,
                    missing_concepts=[], unsupported_reason=None,
                    tasks=[LLMTask(tool="calculate_kpi", arguments_json='{"metric": "gross_profit", "period": "2025"}',
                                   rationale="Profit.")],
                )
            ],
            "decision": [LLMDecision(executive_answer="Profit in 2025 was 182.4K.", recommendations=[])],
        }
    )  # fmt: skip
    record, evidence = minimal_env.run("What was our profit in 2025?", llm)
    result = record.result
    assert result is not None
    assert result.outcome is AnswerOutcome.INSUFFICIENT_DATA
    assert "182.4K" not in result.executive_answer
    assert "profit" in result.executive_answer
    assert evidence == []
    assert llm.calls("decision") == []  # nothing to word, so the model is not asked
