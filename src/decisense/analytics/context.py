"""Everything an analytics function needs to run against one dataset."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol

from decisense.analytics.errors import (
    insufficient_data,
    invalid_input,
    metric_unavailable,
    missing_column,
)
from decisense.common.sql import quote_ident as q
from decisense.contracts.dataset import ColumnKind, ColumnProfile, DatasetProfile, MetricDefinition
from decisense.contracts.tools import Filter, FilterOp, ResolvedPeriod

MISSING_LABEL = "(missing)"


class QueryRunner(Protocol):
    """What analytics needs from a database connection. Satisfied by `DatasetConnection`."""

    def fetchall(self, sql: str, params: list[Any] | None = None) -> list[tuple[Any, ...]]: ...

    def fetchone(self, sql: str, params: list[Any] | None = None) -> tuple[Any, ...] | None: ...

    def fetchdicts(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]: ...


@dataclass
class AnalysisContext:
    con: QueryRunner
    profile: DatasetProfile
    dataset_id: str

    # --- lookups ---------------------------------------------------------------

    def metric(self, name: str) -> MetricDefinition:
        metric = self.profile.metric(name)
        if metric is None:
            raise metric_unavailable(name, [m.name for m in self.profile.metrics])
        return metric

    def additive_metric(self, name: str) -> MetricDefinition:
        metric = self.metric(name)
        if not metric.additive:
            raise invalid_input(
                f"'{name}' is a ratio and cannot be split into contributions. "
                "Use an additive metric such as revenue or units.",
                additive_metrics=[m.name for m in self.profile.metrics if m.additive],
            )
        return metric

    def column(self, name: str) -> ColumnProfile:
        column = self.profile.column(name)
        if column is None:
            raise missing_column(name, self.profile.column_names)
        return column

    def numeric_column(self, name: str) -> ColumnProfile:
        column = self.column(name)
        if column.kind is not ColumnKind.NUMERIC:
            raise invalid_input(f"Column '{name}' is not numeric.")
        return column

    @property
    def date_column(self) -> str:
        if self.profile.primary_date_column is None:
            raise insufficient_data(
                "The dataset has no date column, so time-based analysis is not possible."
            )
        return self.profile.primary_date_column

    def _coverage(self) -> tuple[date, date]:
        self.date_column  # noqa: B018 - raises if there is no date column
        coverage = self.profile.date_coverage()
        assert coverage is not None
        return coverage

    @property
    def data_start(self) -> date:
        """First day the data covers (for monthly data, the first day of the first month)."""
        return self._coverage()[0]

    @property
    def data_end(self) -> date:
        """Last day the data covers (for monthly data, the last day of the last month)."""
        return self._coverage()[1]

    # --- SQL fragments -----------------------------------------------------------

    def date_expr(self) -> str:
        return f"CAST({q(self.date_column)} AS DATE)"

    def where(
        self, period: ResolvedPeriod | None = None, filters: list[Filter] | None = None
    ) -> tuple[str, list[Any]]:
        """Build a WHERE clause. Values are always bound parameters, never inlined."""
        clauses: list[str] = []
        params: list[Any] = []
        if period is not None:
            clauses.append(f"{self.date_expr()} BETWEEN ? AND ?")
            params.extend([period.start, period.end])
        for f in filters or []:
            clause, values = self._filter_sql(f)
            clauses.append(clause)
            params.extend(values)
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", params

    def _filter_sql(self, f: Filter) -> tuple[str, list[Any]]:
        column = self.column(f.column)
        cast: Callable[[Any, str], Any]
        if column.kind is ColumnKind.NUMERIC:
            lhs = q(f.column)
            cast = _to_number
        elif column.kind is ColumnKind.DATETIME:
            lhs = f"CAST({q(f.column)} AS DATE)"
            cast = _to_date
        else:
            lhs = f"CAST({q(f.column)} AS VARCHAR)"
            cast = _to_text

        if f.op in (FilterOp.IN, FilterOp.NOT_IN):
            values = f.value if isinstance(f.value, list) else [f.value]
            if not values:
                raise invalid_input(f"Filter on '{f.column}' has an empty list of values.")
            marks = ", ".join("?" for _ in values)
            keyword = "IN" if f.op is FilterOp.IN else "NOT IN"
            return f"{lhs} {keyword} ({marks})", [cast(v, f.column) for v in values]
        if isinstance(f.value, list):
            raise invalid_input(f"Filter '{f.op.value}' on '{f.column}' needs a single value.")
        operator = {
            FilterOp.EQ: "=",
            FilterOp.NE: "<>",
            FilterOp.GT: ">",
            FilterOp.GTE: ">=",
            FilterOp.LT: "<",
            FilterOp.LTE: "<=",
        }[f.op]
        if f.op not in (FilterOp.EQ, FilterOp.NE) and column.kind not in (
            ColumnKind.NUMERIC,
            ColumnKind.DATETIME,
        ):
            raise invalid_input(f"'{f.op.value}' can only be used on numeric or date columns.")
        return f"{lhs} {operator} ?", [cast(f.value, f.column)]

    def group_expr(self, column: str) -> str:
        """Expression that groups by a column, with nulls shown as '(missing)'."""
        self.column(column)
        return f"COALESCE(CAST({q(column)} AS VARCHAR), '{MISSING_LABEL}')"

    def check_period_has_data(self, period: ResolvedPeriod) -> list[str]:
        """Raise if the period is entirely outside the data; return notes if partly outside."""
        start, end = self.data_start, self.data_end
        if period.end < start or period.start > end:
            raise insufficient_data(
                f"There is no data for {period.label}. The dataset covers {start} to {end}.",
                period=period.label,
                data_start=start.isoformat(),
                data_end=end.isoformat(),
            )
        notes: list[str] = []
        if period.start < start:
            notes.append(f"{period.label} is only partly covered: the data starts on {start}.")
        if period.end > end:
            notes.append(f"{period.label} is only partly covered: the data ends on {end}.")
        return notes


def _to_number(value: Any, column: str) -> float:
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise invalid_input(f"Filter value {value!r} for '{column}' is not a number.") from exc


def _to_date(value: Any, column: str) -> date:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError as exc:
        raise invalid_input(f"Filter value {value!r} for '{column}' is not a date.") from exc


def _to_text(value: Any, _column: str) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


# --- number hygiene -------------------------------------------------------------


def num(value: Any, digits: int = 4) -> float | None:
    """Convert a database/NumPy value to a rounded float, or None for null/NaN/inf."""
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    rounded = round(result, digits)
    return 0.0 if rounded == 0 else rounded  # avoid -0.0


def req(value: Any, digits: int = 4) -> float:
    """Like `num`, but null becomes 0.0 (for additive quantities)."""
    result = num(value, digits)
    return 0.0 if result is None else result


def pct_change(current: float | None, previous: float | None) -> float | None:
    if current is None or previous is None or previous == 0:
        return None
    return num(100.0 * (current - previous) / abs(previous))


def to_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])
