"""Validation every plan goes through, whoever wrote it.

A task survives only if its tool exists, its arguments satisfy the tool's input
model, and every metric, column and period it names is real for this dataset.
Anything else is dropped with a note. This is what makes an LLM-written plan
safe to execute: it can only ever select from what the registry and the dataset
actually offer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import ValidationError

from decisense.common.periods import InvalidPeriodError, parse_period
from decisense.contracts.analysis import AgentName, PlanTask
from decisense.contracts.dataset import DatasetProfile
from decisense.tools.registry import ToolRegistry

_METRIC_FIELDS = ("metric",)
_COLUMN_FIELDS = (
    "group_by", "dimension", "customer_column", "price_column", "quantity_column", "entity_column",
    "target",
)  # fmt: skip
_COLUMN_LIST_FIELDS = ("dimensions", "features", "columns")
_PERIOD_FIELDS = ("period", "current_period", "comparison_period")


@dataclass
class RawTask:
    """A task as proposed, before validation."""

    tool: str
    arguments: dict[str, Any]
    title: str
    rationale: str
    purpose: str = ""
    required: bool = True


@dataclass
class ValidatedPlan:
    tasks: list[PlanTask] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    unavailable_metrics: list[str] = field(default_factory=list)


def _problem(arguments: dict[str, Any], profile: DatasetProfile) -> tuple[str, str | None] | None:
    """(reason, unavailable metric) if the arguments name something the dataset lacks."""
    for name in _METRIC_FIELDS:
        value = arguments.get(name)
        if isinstance(value, str) and profile.metric(value) is None:
            return f"'{value}' cannot be calculated from this dataset", value
    columns = set(profile.column_names)
    for name in _COLUMN_FIELDS:
        value = arguments.get(name)
        if isinstance(value, str) and value not in columns:
            return f"there is no column '{value}'", None
    for name in _COLUMN_LIST_FIELDS:
        for value in arguments.get(name) or []:
            if value not in columns:
                return f"there is no column '{value}'", None
    for item in arguments.get("filters") or []:
        column = item.get("column") if isinstance(item, dict) else None
        if column not in columns:
            return f"there is no column '{column}' to filter on", None
    for name in _PERIOD_FIELDS:
        value = arguments.get(name)
        if isinstance(value, str):
            try:
                parse_period(value)
            except InvalidPeriodError:
                return f"'{value}' is not a valid period", None
    return None


def validate_tasks(
    proposed: list[RawTask],
    *,
    registry: ToolRegistry,
    profile: DatasetProfile,
    dataset_id: str,
    max_tasks: int,
    origin: Literal["plan", "critic_followup"] = "plan",
    existing: list[PlanTask] | None = None,
) -> ValidatedPlan:
    result = ValidatedPlan()
    existing = existing or []
    seen = {_signature(t.tool, t.arguments) for t in existing}
    counter = len(existing)

    for raw in proposed:
        if len(result.tasks) >= max_tasks:
            result.notes.append(f"Plan limited to {max_tasks} steps; further steps were dropped.")
            break
        spec = registry.get(raw.tool)
        if spec is None:
            result.notes.append(f"Dropped a step using unknown tool '{raw.tool}'.")
            continue
        arguments = {**raw.arguments, "dataset_id": dataset_id}
        try:
            validated = spec.input_model.model_validate(arguments)
        except ValidationError as exc:
            first = exc.errors(include_url=False, include_input=False)[0]
            location = ".".join(str(p) for p in first["loc"]) or "arguments"
            result.notes.append(f"Dropped '{raw.title}': invalid {location} ({first['msg']}).")
            continue
        if spec.precheck is not None:
            reason = spec.precheck(validated, profile.column_names)
            if reason:
                result.notes.append(f"Dropped '{raw.title}': {reason}")
                continue
        normalized = validated.model_dump(mode="json", exclude_defaults=True)
        normalized["dataset_id"] = dataset_id
        problem = _problem(normalized, profile)
        if problem is not None:
            reason, metric = problem
            result.notes.append(f"Dropped '{raw.title}': {reason}.")
            if metric and metric not in result.unavailable_metrics:
                result.unavailable_metrics.append(metric)
            continue
        signature = _signature(raw.tool, normalized)
        if signature in seen:
            continue
        seen.add(signature)
        counter += 1
        agent = spec.agents[0]
        assert agent in (AgentName.DATA_ANALYST, AgentName.ML_ANALYST)
        result.tasks.append(
            PlanTask(
                id=f"t{counter}",
                title=raw.title.strip()[:160] or raw.tool,
                agent=agent,
                tool=raw.tool,
                arguments=normalized,
                rationale=raw.rationale.strip()[:400],
                purpose=raw.purpose,
                required=raw.required,
                origin=origin,
            )
        )
    return result


def _signature(tool: str, arguments: dict[str, Any]) -> str:
    return tool + ":" + json.dumps(arguments, sort_keys=True, default=str)
