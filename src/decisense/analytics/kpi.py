"""KPI calculation and period comparison."""

from __future__ import annotations

from typing import Literal

from decisense.analytics.context import AnalysisContext, num, pct_change
from decisense.analytics.errors import insufficient_data, invalid_input
from decisense.analytics.periods import parse_period
from decisense.contracts.tools import (
    CalculateKpiInput,
    CalculateKpiOutput,
    ComparePeriodsInput,
    ComparePeriodsOutput,
    KpiGroupValue,
)


def calculate_kpi(ctx: AnalysisContext, args: CalculateKpiInput) -> CalculateKpiOutput:
    metric = ctx.metric(args.metric)
    notes: list[str] = []
    period = None
    if args.period is not None:
        period = parse_period(args.period)
        notes.extend(ctx.check_period_has_data(period))
    where, params = ctx.where(period, args.filters)

    row = ctx.con.fetchone(f"SELECT {metric.expression}, COUNT(*) FROM dataset{where}", params)
    assert row is not None
    value, row_count = num(row[0]), int(row[1])
    if row_count == 0:
        raise insufficient_data("No rows match the requested period and filters.")

    groups: list[KpiGroupValue] = []
    truncated = False
    if args.group_by is not None:
        column = ctx.column(args.group_by)
        if column.unique_count > 5000:
            raise invalid_input(
                f"'{args.group_by}' has {column.unique_count:,} distinct values; "
                "it is not a useful grouping."
            )
        group = ctx.group_expr(args.group_by)
        rows = ctx.con.fetchall(
            f"SELECT {group} AS g, {metric.expression} AS v FROM dataset{where} "
            "GROUP BY 1 ORDER BY v DESC NULLS LAST, g ASC",
            params,
        )
        truncated = len(rows) > args.top_n
        for name, raw in rows[: args.top_n]:
            v = num(raw)
            share = None
            if metric.additive and v is not None and value:
                share = num(v / value, 6)
            groups.append(KpiGroupValue(group=str(name), value=v, share=share))
        if truncated:
            notes.append(f"Showing the top {args.top_n} of {len(rows)} groups.")

    return CalculateKpiOutput(
        metric=metric.name,
        label=metric.label,
        unit=metric.unit.value,
        value=value,
        period=period,
        group_by=args.group_by,
        groups=groups,
        groups_truncated=truncated,
        row_count=row_count,
        notes=notes,
    )


def compare_periods(ctx: AnalysisContext, args: ComparePeriodsInput) -> ComparePeriodsOutput:
    metric = ctx.metric(args.metric)
    current = parse_period(args.current_period)
    comparison = parse_period(args.comparison_period)
    notes = ctx.check_period_has_data(current) + ctx.check_period_has_data(comparison)

    values: list[float | None] = []
    counts: list[int] = []
    for period in (current, comparison):
        where, params = ctx.where(period, args.filters)
        row = ctx.con.fetchone(f"SELECT {metric.expression}, COUNT(*) FROM dataset{where}", params)
        assert row is not None
        values.append(num(row[0]))
        counts.append(int(row[1]))
        if counts[-1] == 0:
            raise insufficient_data(f"No rows match {period.label} with the given filters.")

    current_value, comparison_value = values
    absolute = (
        num(current_value - comparison_value)
        if current_value is not None and comparison_value is not None
        else None
    )
    percentage = pct_change(current_value, comparison_value)
    direction: Literal["up", "down", "flat", "undefined"]
    if absolute is None:
        direction = "undefined"
    elif absolute > 0:
        direction = "up"
    elif absolute < 0:
        direction = "down"
    else:
        direction = "flat"

    current_days = (current.end - current.start).days + 1
    comparison_days = (comparison.end - comparison.start).days + 1
    if metric.additive and abs(current_days - comparison_days) > 3:
        notes.append(
            f"The periods differ in length ({current_days} vs {comparison_days} days); "
            "totals are not directly comparable."
        )

    return ComparePeriodsOutput(
        metric=metric.name,
        label=metric.label,
        unit=metric.unit.value,
        current_period=current,
        comparison_period=comparison,
        current_value=current_value,
        comparison_value=comparison_value,
        absolute_change=absolute,
        percentage_change=percentage,
        direction=direction,
        current_row_count=counts[0],
        comparison_row_count=counts[1],
        notes=notes,
    )
