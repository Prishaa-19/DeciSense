"""The planner: turns a question into a validated analysis plan.

Two ways to produce a plan, one validator:

    question ──► rule-based templates ──┐
             └─► LLM (structured output) ┴─► validate_tasks ──► AnalysisPlan

The LLM is asked only to choose tools and arguments. It is given periods that
were already resolved by code, it cannot name a tool, metric or column that
does not exist (validation drops the step), and if it fails or produces nothing
usable the rule-based plan is used and the fallback is recorded in the trace.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from decisense.agents.plan_templates import (
    INSUFFICIENT,
    NO_RECOMMENDATION,
    choose_periods,
    rule_plan,
)
from decisense.agents.plan_validation import RawTask, ValidatedPlan, validate_tasks
from decisense.agents.question import ParsedQuestion, parse_question
from decisense.agents.support import dataset_brief, llm_failure_trace, llm_trace, trace
from decisense.common.periods import (
    InvalidPeriodError,
    latest_complete_period,
    parse_period,
    same_period_last_year,
)
from decisense.contracts.analysis import (
    AgentName,
    AnalysisPlan,
    Intent,
    IntentCategory,
    TraceEvent,
)
from decisense.contracts.dataset import DatasetMeta, DatasetProfile
from decisense.evidence.formatting import column_text, period_text
from decisense.evidence.grounding import check_text
from decisense.llm.base import LLMError, LLMProvider, LLMRequest
from decisense.tools.registry import ToolRegistry

PLANNER_PROMPT_VERSION = "planner-1"
PLANNER_SYSTEM = """\
You plan data analyses for a business analytics system. You never calculate or state numbers: \
deterministic tools do that. Your only job is to decide which tools to run and with which arguments.

Rules
- Use only tools from the catalog, metric names from the dataset's metric list, and column names \
from the dataset's column list. Anything else will be discarded.
- Write periods as labels (2026, 2026-Q3, 2026-07, 2026-07-14, 2026-07-01..2026-08-15). Use the \
resolved periods you are given. Do not do date arithmetic: phrases such as "last quarter" have \
already been resolved against the last date in the data.
- If the question needs data the dataset does not have, list what is missing in missing_concepts. \
If nothing useful can be computed, set category to "unsupported" and say why in unsupported_reason, \
in one sentence without numbers.
- A question about why something changed needs: a comparison of the two periods, a comparison with \
the same period a year earlier when the data covers it, and a decomposition of the change.
- Plan only steps the question needs. Fewer, well-chosen steps are better than many.
- arguments_json is a JSON object, as a string, matching the tool's parameters. Leave out dataset_id.
- Do not explain causes. Do not answer the question. Only plan."""

_CATEGORIES = {c.value for c in IntentCategory}


class LLMTask(BaseModel):
    tool: str
    arguments_json: str = Field(description="JSON object string with the tool's arguments")
    rationale: str = Field(description="One sentence: why this step is needed")
    required: bool = True


class LLMPlan(BaseModel):
    category: str = Field(description="One of: " + ", ".join(sorted(_CATEGORIES)))
    metrics: list[str]
    dimensions: list[str]
    current_period: str | None
    comparison_period: str | None
    is_causal_question: bool
    wants_recommendation: bool
    missing_concepts: list[str]
    unsupported_reason: str | None
    tasks: list[LLMTask]


@dataclass
class PlanResult:
    plan: AnalysisPlan
    events: list[TraceEvent] = field(default_factory=list)


class Planner:
    def __init__(
        self, registry: ToolRegistry, llm: LLMProvider | None, *, max_tasks: int = 10
    ) -> None:
        self._registry = registry
        self._llm = llm
        self._max_tasks = max_tasks

    async def plan(self, question: str, dataset: DatasetMeta) -> PlanResult:
        profile = dataset.profile
        parsed = parse_question(question, profile)
        events: list[TraceEvent] = []

        intent, proposed = rule_plan(parsed, profile)
        planner = "rules"
        notes: list[str] = []

        if self._llm is not None:
            attempt = await self._llm_plan(question, dataset, parsed, events)
            if attempt is not None:
                llm_intent, llm_tasks = attempt
                validated = self._validate(llm_tasks, profile, dataset.id)
                usable = bool(validated.tasks) or llm_intent.category is IntentCategory.UNSUPPORTED
                rules_disagree = (
                    llm_intent.category is IntentCategory.UNSUPPORTED
                    and intent.category is not IntentCategory.UNSUPPORTED
                    and bool(parsed.metrics)
                )
                if usable and not rules_disagree:
                    both_decline = llm_intent.category is IntentCategory.UNSUPPORTED and (
                        intent.category is IntentCategory.UNSUPPORTED
                    )
                    if both_decline:
                        # Both decline: the rules' refusal names what is missing, in standard words.
                        llm_intent = intent
                    return self._finish(
                        question, llm_intent, validated, "llm", notes, events, profile
                    )
                why = (
                    "the model declined a question the dataset can answer"
                    if rules_disagree
                    else "none of the model's steps were valid for this dataset"
                )
                notes.append(f"The rule-based plan was used: {why}.")
                events.append(
                    trace(AgentName.PLANNER, "fallback", "LLM plan discarded", status="info",
                          reason=why, dropped=validated.notes[:5])
                )  # fmt: skip

        validated = self._validate(proposed, profile, dataset.id)
        return self._finish(question, intent, validated, planner, notes, events, profile)

    # ------------------------------------------------------------------ internals

    def _validate(
        self, tasks: list[RawTask], profile: DatasetProfile, dataset_id: str
    ) -> ValidatedPlan:
        return validate_tasks(
            tasks, registry=self._registry, profile=profile, dataset_id=dataset_id,
            max_tasks=self._max_tasks,
        )  # fmt: skip

    def _finish(
        self,
        question: str,
        intent: Intent,
        validated: ValidatedPlan,
        planner: str,
        notes: list[str],
        events: list[TraceEvent],
        profile: DatasetProfile,
    ) -> PlanResult:
        notes = [*notes, *validated.notes]
        if intent.category is not IntentCategory.UNSUPPORTED and not validated.tasks:
            intent.category = IntentCategory.UNSUPPORTED
            intent.wants_recommendation = False
            detail = " ".join(validated.notes[:2])
            intent.unsupported_reason = f"{INSUFFICIENT} {detail}".strip()
        if intent.category is IntentCategory.UNSUPPORTED:
            validated.tasks = []
        plan = AnalysisPlan(
            question=question,
            intent=intent,
            tasks=validated.tasks,
            planner="llm" if planner == "llm" else "rules",
            notes=notes,
        )
        events.append(
            trace(
                AgentName.PLANNER, "plan",
                f"Plan: {intent.category.value} ({len(plan.tasks)} step(s))",
                planner=plan.planner,
                intent=intent.model_dump(mode="json"),
                tasks=[{"id": t.id, "tool": t.tool, "agent": t.agent.value, "title": t.title} for t in plan.tasks],
                notes=notes,
            )
        )  # fmt: skip
        return PlanResult(plan=plan, events=events)

    async def _llm_plan(
        self,
        question: str,
        dataset: DatasetMeta,
        parsed: ParsedQuestion,
        events: list[TraceEvent],
    ) -> tuple[Intent, list[RawTask]] | None:
        assert self._llm is not None
        request = LLMRequest(
            system=PLANNER_SYSTEM,
            prompt=json.dumps(self._context(question, dataset, parsed), indent=1, default=str),
            prompt_name="planner",
            prompt_version=PLANNER_PROMPT_VERSION,
            max_tokens=8000,
            effort="medium",
        )
        try:
            response = await self._llm.generate_structured(request, LLMPlan)
        except LLMError as error:
            events.append(
                llm_failure_trace(AgentName.PLANNER, request, error, "used the rule-based plan")
            )
            return None
        events.extend(llm_trace(AgentName.PLANNER, request, response))
        return self._interpret(response.value, dataset.profile, parsed)

    def _context(
        self, question: str, dataset: DatasetMeta, parsed: ParsedQuestion
    ) -> dict[str, Any]:
        profile = dataset.profile
        coverage = profile.date_coverage()
        resolved: dict[str, Any] = {"periods_mentioned_in_question": parsed.periods}
        if coverage:
            current, comparison = choose_periods(parsed, coverage)
            resolved.update(
                latest_complete_quarter=latest_complete_period("quarter", coverage[1]),
                latest_complete_month=latest_complete_period("month", coverage[1]),
                suggested_current_period=current,
                suggested_comparison_period=comparison,
                same_period_a_year_earlier=same_period_last_year(current) if current else None,
            )
        if parsed.horizon:
            resolved["forecast_horizon"] = {
                "periods": parsed.horizon,
                "grain": parsed.forecast_grain,
            }
        if parsed.filters:
            resolved["filters_named_in_question"] = [
                f.model_dump(mode="json") for f in parsed.filters
            ]
        return {
            "question": question,
            "dataset": dataset_brief(dataset),
            "resolved_by_code": resolved,
            "tools": [self._tool_summary(name) for name in self._registry.names()],
            "limits": {"max_tasks": self._max_tasks},
        }

    def _tool_summary(self, name: str) -> dict[str, Any]:
        spec = self._registry.get(name)
        assert spec is not None
        schema = spec.input_model.model_json_schema()
        parameters = {}
        for field_name, info in schema.get("properties", {}).items():
            if field_name == "dataset_id":
                continue
            entry: dict[str, Any] = {}
            for key in ("type", "description", "enum", "default"):
                if key in info:
                    entry[key] = info[key]
            if field_name == "filters":
                entry = {
                    "type": "array",
                    "description": "List of {column, op, value}; op is one of eq, ne, in, not_in, gt, gte, lt, lte.",
                }
            parameters[field_name] = entry
        return {
            "name": name,
            "description": spec.description,
            "parameters": parameters,
            "required": [r for r in schema.get("required", []) if r != "dataset_id"],
        }

    def _interpret(
        self, answer: LLMPlan, profile: DatasetProfile, parsed: ParsedQuestion
    ) -> tuple[Intent, list[RawTask]]:
        category = (
            IntentCategory(answer.category)
            if answer.category in _CATEGORIES
            else IntentCategory.KPI
        )

        def period(label: str | None) -> str | None:
            if not label:
                return None
            try:
                return parse_period(label).label
            except InvalidPeriodError:
                return None

        reason = (answer.unsupported_reason or "").strip() or None
        if reason and check_text(reason, {}):
            reason = None  # never show a model-written reason that states numbers or causes
        if category is IntentCategory.UNSUPPORTED and reason is None:
            reason = INSUFFICIENT
        columns = set(profile.column_names)
        intent = Intent(
            category=category,
            metrics=[m for m in answer.metrics if profile.metric(m) is not None],
            dimensions=[d for d in answer.dimensions if d in columns],
            current_period=period(answer.current_period),
            comparison_period=period(answer.comparison_period),
            horizon=parsed.horizon,
            is_causal_question=answer.is_causal_question or parsed.is_causal,
            # Decided by code, as in the rule-based plan. The model's own flag is ignored: models
            # read it literally and switch recommendations off unless the question asks for advice.
            wants_recommendation=category not in NO_RECOMMENDATION
            or (parsed.wants_action and category is not IntentCategory.UNSUPPORTED),
            missing_concepts=list(
                dict.fromkeys([*parsed.missing_concepts, *_concepts(answer.missing_concepts)])
            ),
            unsupported_reason=reason if category is IntentCategory.UNSUPPORTED else None,
        )

        tasks: list[RawTask] = []
        seen_primary = False
        for item in answer.tasks:
            try:
                arguments = json.loads(item.arguments_json or "{}")
            except json.JSONDecodeError:
                continue
            if not isinstance(arguments, dict):
                continue
            arguments.pop("dataset_id", None)
            purpose = _purpose(item.tool, arguments, seen_primary)
            seen_primary = seen_primary or purpose == "primary_comparison"
            rationale = item.rationale.strip()
            if not rationale or check_text(rationale, {}):
                rationale = "Selected by the planner."
            tasks.append(
                RawTask(
                    tool=item.tool,
                    arguments=arguments,
                    title=task_title(item.tool, arguments, profile),
                    rationale=rationale,
                    purpose=purpose,
                    required=item.required,
                )
            )
        return intent, tasks


def _concepts(items: list[str]) -> list[str]:
    """Missing-data labels from the model: short noun phrases only, no numbers or causes."""
    kept = []
    for item in items:
        text = " ".join(item.split())
        if 0 < len(text) <= 60 and len(text.split()) <= 6 and not check_text(text, {}):
            kept.append(text.lower())
    return kept[:3]


def _purpose(tool: str, arguments: dict[str, Any], seen_primary: bool) -> str:
    """The role a step plays, inferred from what it is rather than from what a model says."""
    if tool == "compare_periods":
        current, comparison = arguments.get("current_period"), arguments.get("comparison_period")
        try:
            if (
                isinstance(current, str)
                and comparison == same_period_last_year(current)
                and seen_primary
            ):
                return "yoy_check"
        except InvalidPeriodError:
            pass
        return "component" if seen_primary else "primary_comparison"
    return {
        "analyze_revenue_decomposition": "contribution",
        "detect_anomalies": "anomaly",
        "analyze_trend": "trend",
        "forecast": "forecast",
        "calculate_elasticity": "elasticity",
        "analyze_dimension_performance": "ranking",
        "segment_customers": "segments",
        "calculate_kpi": "kpi",
        "inspect_dataset": "dataset",
        "profile_data": "data_quality",
    }.get(tool, "")


def task_title(tool: str, arguments: dict[str, Any], profile: DatasetProfile) -> str:
    """A step title built by code from the tool and its arguments (never taken from a model)."""
    metric = profile.metric(str(arguments.get("metric", "")))
    label = metric.label.lower() if metric else str(arguments.get("metric", "the metric"))

    def when(key: str) -> str:
        value = arguments.get(key)
        try:
            return period_text(parse_period(value).label) if isinstance(value, str) else ""
        except InvalidPeriodError:
            return str(value)

    if tool == "compare_periods":
        return f"Compare {label}: {when('current_period')} vs {when('comparison_period')}"
    if tool == "calculate_kpi":
        title = f"Calculate {label}"
        if arguments.get("period"):
            title += f" for {when('period')}"
        if arguments.get("group_by"):
            title += f" by {column_text(str(arguments['group_by']))}"
        return title
    if tool == "analyze_trend":
        return f"Trace {label} by {arguments.get('grain', 'month')}"
    if tool == "analyze_revenue_decomposition":
        return f"Attribute the change in {label}: {when('current_period')} vs {when('comparison_period')}"
    if tool == "detect_anomalies":
        return f"Scan {label} for unusual {arguments.get('grain', 'week')}s"
    if tool == "analyze_dimension_performance":
        return (
            f"Rank {column_text(str(arguments.get('dimension', 'members')))} values by performance"
        )
    if tool == "segment_customers":
        return "Segment customers by recency, frequency and spend"
    if tool == "forecast":
        return f"Forecast {label} for the next {arguments.get('horizon', 3)} {arguments.get('grain', 'month')}(s)"
    if tool == "calculate_elasticity":
        return "Estimate how units sold moved with price"
    if tool == "run_regression":
        return f"Regress {arguments.get('target', 'the target')} on the chosen features"
    if tool == "run_sql":
        return "Run a custom read-only query"
    if tool == "inspect_dataset":
        return "Describe the dataset's structure and metrics"
    if tool == "profile_data":
        return "Check data quality"
    return tool.replace("_", " ").capitalize()
