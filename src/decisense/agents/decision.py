"""The decision agent: validated findings in, an answer and recommendations out.

    findings ──► outcome (answered / partial / insufficient / unsupported)
             ├─► executive answer, composed from finding statements
             ├─► recommendation candidates from decision rules
             ├─► confidence, computed from explicit factors
             └─► optional LLM rewrite ──► grounding checks ──► accepted, or discarded

The LLM may reword and reorder what the rules produced and may propose at most
two further recommendations that cite existing findings. Everything it writes is
verified: a number that matches no calculated value, an asserted cause, or a
reference to a finding that does not exist causes that piece of text to be
dropped and the rule-generated version to be used. The agent cannot create
findings or evidence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from decisense.agents.confidence import assess_confidence
from decisense.agents.decision_rules import Candidate, candidates_from, recommendation_values
from decisense.agents.plan_templates import INSUFFICIENT
from decisense.agents.support import llm_failure_trace, llm_trace, trace
from decisense.contracts.analysis import (
    AgentName,
    AnalysisPlan,
    AnalysisResult,
    AnswerOutcome,
    ChartSpec,
    Critique,
    Intent,
    IntentCategory,
    IssueSeverity,
    Recommendation,
    TaskOutcome,
    TaskStatus,
    TraceEvent,
)
from decisense.contracts.dataset import DatasetProfile
from decisense.contracts.evidence import Evidence, Finding
from decisense.evidence.charts import charts_from_evidence
from decisense.evidence.grounding import (
    check_text,
    evidence_names,
    evidence_values,
    stated_values,
)
from decisense.llm.base import LLMError, LLMProvider, LLMRequest

DECISION_PROMPT_VERSION = "decision-1"
DECISION_SYSTEM = """\
You write the final answer of a business analytics system. You are given a question, verified \
findings, and draft recommendations produced by decision rules. Improve the wording so that a \
business manager can act on it. You may reorder the recommendations by importance.

Rules
- Every number you write must appear in a finding or in a draft recommendation, written the same \
way (same rounding, same unit). Do not compute new numbers. If in doubt, leave the number out.
- Do not say or imply what caused anything. The analysis shows what changed and what moved \
together. Use "accounts for", "is associated with", "is concentrated in".
- Do not add facts, names, dates or explanations that are not in the findings.
- Keep a recommendation's candidate_id when you reword a draft. To propose a new recommendation, \
set candidate_id to null and list the finding_ids that support it; propose at most two.
- A forecast is an estimate: say "is forecast", never "will be".
- The executive answer is two to four sentences that answer the question directly.
- Be specific. "Improve marketing" is not a recommendation."""

Author = Literal["rules", "llm"]
MAX_CHARTS = 8
MAX_NEW_RECOMMENDATIONS = 2
MAX_ANSWER_CHARS = 1500
WHERE_NOT_WHY = (
    "The analysis identifies where the change occurred and what it consists of. The data does not "
    "contain the reasons behind it."
)
CAUSAL_LIMIT = "This analysis shows what changed and what moved together. It cannot establish what caused the change."

# Which finding topics make up the executive answer, per kind of question, in order.
ANSWER_TOPICS: dict[IntentCategory, tuple[str, ...]] = {
    IntentCategory.KPI: ("kpi", "kpi_breakdown"),
    IntentCategory.COMPARISON: ("period_change", "contribution"),
    IntentCategory.TREND: ("trend",),
    IntentCategory.ANOMALY: ("anomaly",),
    IntentCategory.ROOT_CAUSE: ("period_change", "concentration", "contribution", "price_volume_driver", "seasonality_check"),
    IntentCategory.FORECAST: ("forecast", "forecast_momentum", "forecast_comparison", "model_selection"),
    IntentCategory.ELASTICITY: ("elasticity", "elasticity_interpretation"),
    IntentCategory.RANKING: ("ranking", "ranking_bottom"),
    IntentCategory.SEGMENTATION: ("segments", "customer_concentration"),
    IntentCategory.RECOMMENDATION: ("period_change", "concentration", "contribution", "forecast"),
    IntentCategory.PROFILE: ("dataset", "data_quality"),
}  # fmt: skip
MAX_PER_TOPIC = {"contribution": 3, "period_change": 1, "kpi": 3}


class LLMRecommendation(BaseModel):
    candidate_id: str | None = Field(
        description="Id of the draft being reworded, or null for a new one"
    )
    finding_ids: list[str]
    action: str
    reason: str
    expected_impact: str
    risk: str
    monitor: list[str]


class LLMDecision(BaseModel):
    executive_answer: str
    recommendations: list[LLMRecommendation]


@dataclass
class DecisionInput:
    plan: AnalysisPlan
    outcomes: list[TaskOutcome]
    evidence: list[Evidence]
    findings: list[Finding]
    critique: Critique | None
    profile: DatasetProfile


@dataclass
class DecisionResult:
    result: AnalysisResult
    events: list[TraceEvent] = field(default_factory=list)


class DecisionAgent:
    def __init__(self, llm: LLMProvider | None) -> None:
        self._llm = llm

    async def decide(self, data: DecisionInput) -> DecisionResult:
        events: list[TraceEvent] = []
        intent = data.plan.intent
        outcome = self._outcome(data)

        if outcome in (AnswerOutcome.UNSUPPORTED, AnswerOutcome.INSUFFICIENT_DATA):
            result = AnalysisResult(
                outcome=outcome,
                executive_answer=self._refusal(data),
                findings=_ordered(data.findings),
                limitations=self._limitations(data),
                charts=self._charts(data),
            )
            events.append(
                trace(AgentName.DECISION, "decision", f"No answer: {outcome.value}", status="info",
                      outcome=outcome.value)
            )  # fmt: skip
            return DecisionResult(result=result, events=events)

        candidates = candidates_from(data.findings) if intent.wants_recommendation else []
        assumptions = self._assumptions(data, candidates)
        confidence = assess_confidence(
            plan=data.plan, outcomes=data.outcomes, findings=data.findings, critique=data.critique,
            assumptions=assumptions, profile=data.profile,
        )  # fmt: skip
        recommendations = [
            c.to_recommendation(i, confidence.score) for i, c in enumerate(candidates, start=1)
        ]
        answer = self._answer(data)
        authored: Author = "rules"

        if self._llm is not None and data.findings:
            rewritten = await self._rewrite(data, answer, recommendations, confidence.score, events)
            if rewritten is not None:
                answer, recommendations, authored = rewritten

        result = AnalysisResult(
            outcome=outcome,
            executive_answer=answer,
            answer_authored_by=authored,
            findings=_ordered(data.findings),
            recommendations=recommendations,
            charts=self._charts(data),
            assumptions=assumptions,
            limitations=self._limitations(data),
            confidence=confidence,
        )
        events.append(
            trace(
                AgentName.DECISION, "decision",
                f"{len(recommendations)} recommendation(s); confidence {confidence.level}",
                outcome=outcome.value, confidence=confidence.score, answer_authored_by=authored,
                recommendations=[
                    {"id": r.id, "rule": r.rule, "authored_by": r.authored_by, "findings": r.finding_ids}
                    for r in recommendations
                ],
            )
        )  # fmt: skip
        return DecisionResult(result=result, events=events)

    # ------------------------------------------------------------------ outcome and refusal

    @staticmethod
    def _outcome(data: DecisionInput) -> AnswerOutcome:
        intent = data.plan.intent
        if intent.category is IntentCategory.UNSUPPORTED:
            about_data = (intent.unsupported_reason or "").startswith(
                (INSUFFICIENT, "The dataset does not contain")
            )
            return AnswerOutcome.INSUFFICIENT_DATA if about_data else AnswerOutcome.UNSUPPORTED
        issues = data.critique.issues if data.critique else []
        if not data.findings or any(i.code == "missing_core_evidence" for i in issues):
            return AnswerOutcome.INSUFFICIENT_DATA
        tasks = {t.id: t for t in data.plan.tasks}
        failed_required = any(
            o.status is not TaskStatus.COMPLETED
            and tasks.get(o.task_id)
            and tasks[o.task_id].required
            for o in data.outcomes
        )
        blocked = any(i.severity is IssueSeverity.BLOCKER for i in issues)
        if failed_required or blocked or intent.missing_concepts:
            return AnswerOutcome.PARTIAL
        return AnswerOutcome.ANSWERED

    @staticmethod
    def _refusal(data: DecisionInput) -> str:
        intent = data.plan.intent
        if intent.category is IntentCategory.UNSUPPORTED and intent.unsupported_reason:
            return intent.unsupported_reason
        reasons = list(
            dict.fromkeys(
                o.error_message
                for o in data.outcomes
                if o.status is TaskStatus.FAILED and o.error_message
            )
        )
        return (INSUFFICIENT + " " + " ".join(reasons[:2])).strip()

    # ------------------------------------------------------------------ rule-generated text

    @staticmethod
    def _answer(data: DecisionInput) -> str:
        intent = data.plan.intent
        chosen: list[Finding] = []
        for topic in ANSWER_TOPICS.get(intent.category, ()):
            matches = [f for f in data.findings if f.topic == topic]
            matches.sort(key=lambda f: -f.importance)
            if topic == "contribution":
                # Concentrated movers, plus the breakdown the question asked for by name.
                asked = set(intent.dimensions)
                matches = [
                    f
                    for f in matches
                    if (f.facts.get("concentrated") or f.facts.get("dimension") in asked)
                    and not f.facts.get("is_drill_down")
                ]
                matches.sort(key=lambda f: (f.facts.get("dimension") not in asked, -f.importance))
            if topic == "period_change":
                matches = [f for f in matches if f.facts.get("purpose") != "yoy_check"]
            chosen += matches[: MAX_PER_TOPIC.get(topic, 1)]
        if not chosen:
            chosen = sorted(data.findings, key=lambda f: -f.importance)[:3]
        return " ".join([*(f.statement for f in chosen), *_caveats(intent)])

    @staticmethod
    def _assumptions(data: DecisionInput, candidates: list[Candidate]) -> list[str]:
        assumptions: list[str] = []
        for name in data.plan.intent.metrics:
            metric = data.profile.metric(name)
            if metric and any(
                m in metric.description for m in ("treated as", "computed as", "Covers only")
            ):
                assumptions.append(f"{metric.label}: {metric.description}")
        for candidate in candidates:
            assumptions += candidate.assumptions
        return list(dict.fromkeys(assumptions))

    @staticmethod
    def _limitations(data: DecisionInput) -> list[str]:
        intent = data.plan.intent
        limits: list[str] = []
        if data.critique is not None:
            limits += [
                i.message
                for i in data.critique.issues
                if i.severity in (IssueSeverity.BLOCKER, IssueSeverity.WARNING)
            ]
        limits += [f"The dataset has no data on {c}." for c in intent.missing_concepts]
        if (
            intent.category in (IntentCategory.ROOT_CAUSE, IntentCategory.RECOMMENDATION)
            and data.findings
        ):
            limits.append(WHERE_NOT_WHY)
        if intent.is_causal_question and intent.category is not IntentCategory.UNSUPPORTED:
            limits.append(CAUSAL_LIMIT)
        if any(f.type.value in ("inference", "forecast") for f in data.findings) and any(
            f.topic in ("elasticity", "regression") for f in data.findings
        ):
            limits.append(
                "Model estimates describe associations in historical data; they are not proof of cause and effect."
            )
        limits += data.plan.notes
        return list(dict.fromkeys(limits))

    @staticmethod
    def _charts(data: DecisionInput) -> list[ChartSpec]:
        weight = {e.id: 0.0 for e in data.evidence}
        for finding in data.findings:
            for evidence_id in finding.evidence_ids:
                if evidence_id in weight:
                    weight[evidence_id] = max(weight[evidence_id], finding.importance)
        # The forecast chart already plots the history, so a separate trend of it is redundant.
        purposes = {t.id: t.purpose for t in data.plan.tasks}
        has_forecast = any(e.provenance and e.provenance.tool == "forecast" for e in data.evidence)
        charts: list[ChartSpec] = []
        for item in sorted(data.evidence, key=lambda e: -weight[e.id]):
            if has_forecast and purposes.get(item.task_id or "") == "trend_context":
                continue
            charts += charts_from_evidence(item)
        return charts[:MAX_CHARTS]

    # ------------------------------------------------------------------ LLM rewrite

    async def _rewrite(
        self,
        data: DecisionInput,
        answer: str,
        drafts: list[Recommendation],
        confidence: float,
        events: list[TraceEvent],
    ) -> tuple[str, list[Recommendation], Author] | None:
        assert self._llm is not None
        request = LLMRequest(
            system=DECISION_SYSTEM,
            prompt=json.dumps(
                {
                    "question": data.plan.question,
                    "kind_of_question": data.plan.intent.category.value,
                    "findings": [
                        {
                            "id": f.id,
                            "type": f.type.value,
                            "statement": f.statement,
                            "caveats": f.caveats[:2],
                        }
                        for f in _ordered(data.findings)
                    ],
                    "draft_executive_answer": answer,
                    "draft_recommendations": [
                        {
                            "candidate_id": r.id,
                            "action": r.action,
                            "reason": r.reason,
                            "expected_impact": r.expected_impact,
                            "risk": r.risk,
                            "monitor": r.monitor,
                            "finding_ids": r.finding_ids,
                        }
                        for r in drafts
                    ],
                    "recommendations_wanted": data.plan.intent.wants_recommendation,
                },
                indent=1,
            ),
            prompt_name="decision",
            prompt_version=DECISION_PROMPT_VERSION,
            max_tokens=8000,
            effort="medium",
        )
        try:
            response = await self._llm.generate_structured(request, LLMDecision)
        except LLMError as error:
            events.append(
                llm_failure_trace(
                    AgentName.DECISION, request, error, "kept the rule-generated answer"
                )
            )
            return None
        events.extend(llm_trace(AgentName.DECISION, request, response))
        proposal = response.value

        names = evidence_names(data.evidence)
        signed_values = evidence_values(data.evidence)
        statements = {f.id: f.statement for f in data.findings}

        def draft_texts(draft: Recommendation) -> list[str]:
            return [draft.action, draft.reason, draft.expected_impact, draft.risk, *draft.monitor]

        # The model may repeat numbers it was shown, and only those.
        shown = [*statements.values(), answer]
        for draft in drafts:
            shown += draft_texts(draft)
        final_answer = answer
        authored: Author = "rules"
        text = proposal.executive_answer.strip()
        answer_problems = (
            check_text(text, stated_values(shown, names), names, direction_values=signed_values)
            if text
            else []
        )
        if text and len(text) <= MAX_ANSWER_CHARS and not answer_problems:
            # A rewrite may not drop a caveat the question requires.
            kept = [c for c in _caveats(data.plan.intent) if c not in text]
            final_answer, authored = " ".join([text, *kept]), "llm"
        else:
            events.append(
                trace(
                    AgentName.DECISION, "fallback", "LLM answer rejected; rule-generated answer kept",
                    status="info",
                    reasons=[p.message for p in answer_problems[:5]] or ["empty or too long"],
                )
            )  # fmt: skip

        by_id = {d.id: d for d in drafts}
        findings_by_id = {f.id: f for f in data.findings}
        accepted: list[Recommendation] = []
        used: set[str] = set()
        new_count = 0
        for item in proposal.recommendations:
            fields = [item.action, item.reason, item.expected_impact, item.risk, *item.monitor]
            if item.candidate_id is not None:
                found = by_id.get(item.candidate_id)
                if found is None or found.id in used:
                    continue
                draft = found
                used.add(draft.id)
                problems = self._text_problems(
                    fields,
                    stated_values(
                        [
                            *draft_texts(draft),
                            *(statements[i] for i in draft.finding_ids if i in statements),
                        ],
                        names,
                    ),
                    names,
                    recommendation_values(draft, data.evidence),
                )
                if problems or not item.action.strip():
                    accepted.append(draft)
                    events.append(
                        trace(AgentName.DECISION, "fallback", f"LLM rewrite of {draft.id} rejected",
                              status="info", reasons=problems[:5])
                    )  # fmt: skip
                    continue
                accepted.append(
                    draft.model_copy(
                        update={
                            "action": item.action.strip(),
                            "reason": item.reason.strip() or draft.reason,
                            "expected_impact": item.expected_impact.strip()
                            or draft.expected_impact,
                            "risk": item.risk.strip() or draft.risk,
                            "monitor": [m.strip() for m in item.monitor if m.strip()]
                            or draft.monitor,
                            "authored_by": "llm",
                        }
                    )
                )
                continue

            # A recommendation the model proposes itself must stand on existing findings.
            if not data.plan.intent.wants_recommendation or new_count >= MAX_NEW_RECOMMENDATIONS:
                continue
            cited = [
                findings_by_id[i] for i in dict.fromkeys(item.finding_ids) if i in findings_by_id
            ]
            if not cited or len(cited) != len(set(item.finding_ids)) or not item.action.strip():
                events.append(
                    trace(AgentName.DECISION, "fallback", "LLM-proposed recommendation rejected",
                          status="info", reasons=["it does not cite existing findings"])
                )  # fmt: skip
                continue
            evidence_ids = list(dict.fromkeys(e for f in cited for e in f.evidence_ids))
            problems = self._text_problems(
                fields,
                stated_values([f.statement for f in cited], names),
                names,
                evidence_values([e for e in data.evidence if e.id in evidence_ids]),
            )
            if problems:
                events.append(
                    trace(AgentName.DECISION, "fallback", "LLM-proposed recommendation rejected",
                          status="info", reasons=problems[:5])
                )  # fmt: skip
                continue
            new_count += 1
            accepted.append(
                Recommendation(
                    id=f"rec_new_{new_count}", priority=1, action=item.action.strip(),
                    reason=item.reason.strip() or "See the cited findings.",
                    finding_ids=[f.id for f in cited], evidence_ids=evidence_ids,
                    expected_impact=item.expected_impact.strip() or "Not quantified.",
                    risk=item.risk.strip() or "Not assessed.",
                    monitor=[m.strip() for m in item.monitor if m.strip()],
                    confidence=round(confidence * 0.7, 2), rule="llm_proposed", authored_by="llm",
                )
            )  # fmt: skip
        accepted += [
            d for d in drafts if d.id not in used
        ]  # the model may not silently drop a draft
        final = [r.model_copy(update={"priority": i}) for i, r in enumerate(accepted, start=1)]
        return final_answer, final, authored

    @staticmethod
    def _text_problems(
        fields: list[str], stated: dict[str, float], names: set[str], signed: dict[str, float]
    ) -> list[str]:
        problems: list[str] = []
        for text in fields:
            problems += [
                issue.message for issue in check_text(text, stated, names, direction_values=signed)
            ]
        return problems


def _caveats(intent: Intent) -> list[str]:
    """Sentences every answer to this question must carry, whoever wrote the rest."""
    sentences = [
        f"The dataset has no data on {c}, so whether it played a role cannot be assessed."
        for c in intent.missing_concepts
    ]
    if intent.is_causal_question:
        sentences.append(CAUSAL_LIMIT)
    return sentences


def _ordered(findings: list[Finding]) -> list[Finding]:
    return sorted(findings, key=lambda f: -f.importance)
