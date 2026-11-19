"""The critic: checks the analysis before anything is concluded from it.

Deterministic checks decide pass or fail:

    references      every cited evidence and finding id exists
    grounding       every number matches a calculated value; no asserted cause;
                    direction words agree with the sign of the change
    claim typing    a forecast is never presented as a fact; a model estimate is
                    never presented as an observation
    coverage        the evidence this kind of question needs is present
    required tasks  a required step that failed is surfaced, not hidden
    conflicts       evidence that points in different directions is reported
    sufficiency     partial periods and thin data are reported

A finding that fails a check is removed. Where missing evidence can be obtained,
the critic schedules follow-up tasks and the graph loops (bounded by the caller).
An LLM, when configured, may add advisory concerns; it cannot overturn a check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import BaseModel

from decisense.agents.plan_templates import REQUIRED_TOOLS, rule_plan
from decisense.agents.plan_validation import RawTask, validate_tasks
from decisense.agents.question import parse_question
from decisense.agents.support import llm_failure_trace, llm_trace, trace
from decisense.contracts.analysis import (
    AgentName,
    AnalysisPlan,
    Critique,
    CritiqueIssue,
    IntentCategory,
    IssueSeverity,
    PlanTask,
    TaskOutcome,
    TaskStatus,
    TraceEvent,
)
from decisense.contracts.dataset import DatasetProfile
from decisense.contracts.evidence import ClaimType, Evidence, EvidenceType, Finding
from decisense.evidence.formatting import column_text
from decisense.evidence.grounding import (
    check_text,
    evidence_names,
    evidence_values,
    stated_values,
)
from decisense.llm.base import LLMError, LLMProvider, LLMRequest
from decisense.tools.registry import ToolRegistry

CRITIC_PROMPT_VERSION = "critic-1"
CRITIC_SYSTEM = """\
You review a data analysis before it is shown to a business user. You are given the question and \
the findings, each already verified against calculations. Point out at most three concerns of \
these kinds: an analysis that is missing, a conclusion that goes further than the findings \
support, or an alternative explanation that was not ruled out. Do not restate findings. Do not \
state any number that is not written in a finding. Do not claim to know what caused anything. \
If there is nothing worth raising, return an empty list."""

DRILL_DOWN_MIN_CONTRIBUTION = 50.0
MAX_DRILL_DOWN_MEMBERS = 50
BLOCKER_PENALTY, WARNING_PENALTY, ADVISORY_PENALTY = 0.25, 0.08, 0.04


class LLMConcern(BaseModel):
    finding_id: str | None
    concern: str


class LLMCritique(BaseModel):
    concerns: list[LLMConcern]


@dataclass
class CriticInput:
    plan: AnalysisPlan
    outcomes: list[TaskOutcome]
    evidence: list[Evidence]
    findings: list[Finding]
    iteration: int  # 1 for the first review
    loops_remaining: int
    calls_remaining: int
    profile: DatasetProfile
    dataset_id: str


@dataclass
class CriticResult:
    critique: Critique
    findings: list[Finding]  # the findings that survived
    events: list[TraceEvent] = field(default_factory=list)


class Critic:
    def __init__(
        self, registry: ToolRegistry, llm: LLMProvider | None, *, max_follow_ups: int = 3
    ) -> None:
        self._registry = registry
        self._llm = llm
        self._max_follow_ups = max_follow_ups

    async def review(self, data: CriticInput) -> CriticResult:
        issues: list[CritiqueIssue] = []
        checks: list[str] = []
        events: list[TraceEvent] = []

        findings = self._check_findings(data, issues, checks)
        self._check_tasks(data, issues, checks)
        self._check_conflicts(findings, issues, checks)
        self._check_sufficiency(findings, issues, checks)

        follow_ups: list[PlanTask] = []
        can_follow_up = data.loops_remaining > 0 and data.calls_remaining > 0
        proposed = self._coverage_follow_ups(data, issues, checks) + self._drill_down(
            data, findings
        )
        if proposed and can_follow_up:
            validated = validate_tasks(
                proposed[: self._max_follow_ups],
                registry=self._registry,
                profile=data.profile,
                dataset_id=data.dataset_id,
                max_tasks=min(self._max_follow_ups, data.calls_remaining),
                origin="critic_followup",
                existing=data.plan.tasks,
            )
            follow_ups = validated.tasks

        blockers = [i for i in issues if i.severity is IssueSeverity.BLOCKER]
        if self._llm is not None and not follow_ups and not blockers and findings:
            issues += await self._advise(data, findings, events)

        score = 1.0
        for issue in issues:
            if issue.severity is IssueSeverity.BLOCKER:
                score -= BLOCKER_PENALTY
            elif issue.severity is IssueSeverity.WARNING:
                score -= ADVISORY_PENALTY if issue.source == "llm" else WARNING_PENALTY
        critique = Critique(
            iteration=data.iteration,
            passed=not blockers and not follow_ups,
            score=round(max(0.0, score), 2),
            issues=issues,
            follow_up_tasks=follow_ups,
            checks_run=checks,
        )
        events.append(
            trace(
                AgentName.CRITIC, "critique",
                f"Review {data.iteration}: "
                + ("passed" if critique.passed else f"{len(follow_ups)} follow-up(s)" if follow_ups else "issues found"),
                status="ok" if critique.passed else "info",
                score=critique.score, checks=checks,
                issues=[{"code": i.code, "severity": i.severity.value, "message": i.message} for i in issues],
                follow_ups=[{"id": t.id, "tool": t.tool, "title": t.title} for t in follow_ups],
                findings_kept=len(findings), findings_removed=len(data.findings) - len(findings),
            )
        )  # fmt: skip
        return CriticResult(critique=critique, findings=findings, events=events)

    # ------------------------------------------------------------------ findings

    def _check_findings(
        self, data: CriticInput, issues: list[CritiqueIssue], checks: list[str]
    ) -> list[Finding]:
        checks += ["references", "grounding", "claim_typing"]
        evidence_by_id = {e.id: e for e in data.evidence}
        kept: dict[str, Finding] = {}

        def reject(finding: Finding, code: str, message: str) -> None:
            issues.append(
                CritiqueIssue(
                    code=code, severity=IssueSeverity.BLOCKER, message=message, target_id=finding.id
                )
            )

        for finding in data.findings:
            if not finding.evidence_ids:
                reject(
                    finding,
                    "finding_without_evidence",
                    "A statement with no supporting evidence was withheld.",
                )
                continue
            unknown = [e for e in finding.evidence_ids if e not in evidence_by_id]
            if unknown:
                reject(
                    finding,
                    "unknown_evidence",
                    "A statement citing evidence that does not exist was withheld.",
                )
                continue
            cited = [evidence_by_id[e] for e in finding.evidence_ids]
            problems = check_text(finding.statement, evidence_values(cited), evidence_names(cited))
            if problems:
                reject(
                    finding,
                    problems[0].code,
                    "A statement was withheld because it failed verification: "
                    + problems[0].message,
                )
                continue
            typing_problem = self._typing_problem(finding, cited)
            if typing_problem:
                reject(finding, "claim_typing", typing_problem)
                continue
            kept[finding.id] = finding

        # An inference is only as good as the findings it combines.
        changed = True
        while changed:
            changed = False
            for finding in list(kept.values()):
                if any(parent not in kept for parent in finding.derived_from):
                    del kept[finding.id]
                    reject(
                        finding,
                        "unsupported_inference",
                        "An inference was withheld because a finding it relied on was removed.",
                    )
                    changed = True
        return [f for f in data.findings if f.id in kept]

    @staticmethod
    def _typing_problem(finding: Finding, cited: list[Evidence]) -> str | None:
        types = {e.type for e in cited}
        if finding.type is ClaimType.FACT:
            if EvidenceType.FORECAST in types and finding.topic != "model_selection":
                return "A forecast was labelled as a fact and was withheld."
            if EvidenceType.MODEL_RESULT in types:
                return "A model estimate was labelled as a fact and was withheld."
        if finding.type is ClaimType.FORECAST and EvidenceType.FORECAST not in types:
            return "A statement labelled as a forecast has no forecast behind it and was withheld."
        return None

    # ------------------------------------------------------------------ tasks and coverage

    def _check_tasks(
        self, data: CriticInput, issues: list[CritiqueIssue], checks: list[str]
    ) -> None:
        checks.append("required_tasks")
        tasks = {t.id: t for t in data.plan.tasks}
        for outcome in data.outcomes:
            task = tasks.get(outcome.task_id)
            if task is None or outcome.status is TaskStatus.COMPLETED:
                continue
            what = f"'{task.title}' could not be completed: {outcome.error_message or outcome.error_code}"
            issues.append(
                CritiqueIssue(
                    code="required_task_failed" if task.required else "optional_task_failed",
                    severity=IssueSeverity.WARNING if task.required else IssueSeverity.INFO,
                    message=what,
                    target_id=task.id,
                )
            )

    def _coverage_follow_ups(
        self, data: CriticInput, issues: list[CritiqueIssue], checks: list[str]
    ) -> list[RawTask]:
        """Steps this kind of question needs that were never planned (e.g. by an incomplete LLM plan)."""
        checks.append("intent_coverage")
        intent = data.plan.intent
        needed = REQUIRED_TOOLS.get(intent.category, ())
        completed = {o.tool for o in data.outcomes if o.status is TaskStatus.COMPLETED}
        attempted = {t.tool for t in data.plan.tasks}
        proposals: list[RawTask] = []
        template: list[RawTask] | None = None
        for index, tool in enumerate(needed):
            core = index == 0  # the first tool is the one the answer cannot do without
            if tool in completed:
                continue
            if template is None:
                _, template = rule_plan(
                    parse_question(data.plan.question, data.profile), data.profile
                )
            in_template = any(t.tool == tool for t in template)
            if not core and not in_template:
                continue  # not applicable here, e.g. a ratio metric has no additive decomposition
            name = tool.replace("_", " ")
            if tool in attempted:
                issues.append(
                    CritiqueIssue(
                        code="missing_core_evidence" if core else "missing_supporting_evidence",
                        severity=IssueSeverity.BLOCKER if core else IssueSeverity.WARNING,
                        message=(
                            f"The central calculation ({name}) did not produce a result, "
                            "so the question cannot be answered reliably."
                            if core
                            else f"The {name} did not produce a result, so the answer is less complete."
                        ),
                    )
                )
                continue
            if in_template:
                proposals += [t for t in template if t.tool == tool]
            else:
                issues.append(
                    CritiqueIssue(
                        code="missing_core_evidence",
                        severity=IssueSeverity.BLOCKER,
                        message=f"The plan did not include {name}, which this question needs.",
                    )
                )
        return proposals

    def _drill_down(self, data: CriticInput, findings: list[Finding]) -> list[RawTask]:
        """If the change is concentrated in one member, look inside that member."""
        if data.plan.intent.category not in (
            IntentCategory.ROOT_CAUSE,
            IntentCategory.RECOMMENDATION,
        ):
            return []
        contributions = [f for f in findings if f.topic == "contribution"]
        if any(f.facts.get("is_drill_down") for f in contributions):
            return []
        candidates = [
            f
            for f in contributions
            if f.facts.get("concentrated")
            and float(f.facts.get("top_contribution_pct") or 0) >= DRILL_DOWN_MIN_CONTRIBUTION
            and int(f.facts.get("member_count") or 0) <= MAX_DRILL_DOWN_MEMBERS
            and not str(f.facts.get("top_member", "")).startswith("(")
        ]
        if not candidates:
            return []
        target = max(candidates, key=lambda f: (float(f.facts.get("over_index_points") or 0), f.id))
        dimension, member = str(target.facts["dimension"]), str(target.facts["top_member"])
        others = [
            str(f.facts["dimension"]) for f in contributions if f.facts["dimension"] != dimension
        ][:4]
        if not others:
            return []
        filters = [
            *target.facts.get("filters", []),
            {"column": dimension, "op": "eq", "value": member},
        ]
        return [
            RawTask(
                tool="analyze_revenue_decomposition",
                arguments={
                    "metric": target.facts["metric"],
                    "current_period": target.facts["current_period"],
                    "comparison_period": target.facts["comparison_period"],
                    "dimensions": others,
                    "filters": filters,
                },
                title=f"Look inside {member}: where within this {column_text(dimension)} did the change occur?",
                rationale=f"{member} accounts for most of the change, so the next question is what within it moved.",
                purpose="drill_down",
                required=False,
            )
        ]

    # ------------------------------------------------------------------ conflicts and sufficiency

    @staticmethod
    def _check_conflicts(
        findings: list[Finding], issues: list[CritiqueIssue], checks: list[str]
    ) -> None:
        checks.append("conflicts")
        for finding in findings:
            if finding.topic == "seasonality_check" and finding.facts.get("consistent") is False:
                issues.append(
                    CritiqueIssue(
                        code="conflicting_evidence",
                        severity=IssueSeverity.WARNING,
                        message="The comparison with the previous period and the comparison with a year "
                        "earlier point in different directions, so part of the change may be seasonal.",
                        target_id=finding.id,
                    )
                )

    @staticmethod
    def _check_sufficiency(
        findings: list[Finding], issues: list[CritiqueIssue], checks: list[str]
    ) -> None:
        checks.append("data_sufficiency")
        seen: set[str] = set()
        markers = (
            "only partly covered",
            "is incomplete",
            "Fewer than",
            "Few backtest folds",
            "differ in length",
            "may not reflect the recent change",
        )
        for finding in findings:
            for caveat in finding.caveats:
                if any(marker in caveat for marker in markers) and caveat not in seen:
                    seen.add(caveat)
                    issues.append(
                        CritiqueIssue(
                            code="data_sufficiency", severity=IssueSeverity.WARNING, message=caveat,
                            target_id=finding.id,
                        )
                    )  # fmt: skip

    # ------------------------------------------------------------------ optional LLM advice

    async def _advise(
        self, data: CriticInput, findings: list[Finding], events: list[TraceEvent]
    ) -> list[CritiqueIssue]:
        assert self._llm is not None
        request = LLMRequest(
            system=CRITIC_SYSTEM,
            prompt=json.dumps(
                {
                    "question": data.plan.question,
                    "findings": [
                        {
                            "id": f.id,
                            "type": f.type.value,
                            "statement": f.statement,
                            "caveats": f.caveats[:2],
                        }
                        for f in findings
                    ],
                },
                indent=1,
            ),
            prompt_name="critic",
            prompt_version=CRITIC_PROMPT_VERSION,
            max_tokens=4000,
            effort="low",
        )
        try:
            response = await self._llm.generate_structured(request, LLMCritique)
        except LLMError as error:
            events.append(
                llm_failure_trace(AgentName.CRITIC, request, error, "deterministic checks only")
            )
            return []
        events.extend(llm_trace(AgentName.CRITIC, request, response))

        names = evidence_names(data.evidence)
        signed = evidence_values(data.evidence)
        stated = stated_values([f.statement for f in findings], names)
        known = {f.id for f in findings}
        advice: list[CritiqueIssue] = []
        for concern in response.value.concerns[:3]:
            text = concern.concern.strip()
            if not text or check_text(text, stated, names, direction_values=signed):
                continue  # advice that states unverified numbers or causes is itself discarded
            advice.append(
                CritiqueIssue(
                    code="reviewer_concern",
                    severity=IssueSeverity.WARNING,
                    message=text[:400],
                    target_id=concern.finding_id if concern.finding_id in known else None,
                    source="llm",
                )
            )
        return advice
