"""Rank the members of a dimension (products, categories, regions, ...).

The composite score is a weighted average of percentile ranks, so it has no
hidden scale effects, and the weights are returned with the result.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from decisense.analytics.context import MISSING_LABEL, AnalysisContext, num, pct_change, req
from decisense.analytics.decomposition import _two_period_values
from decisense.analytics.errors import insufficient_data, invalid_input
from decisense.analytics.periods import (
    latest_complete_period,
    parse_period,
    previous_period,
    same_period_last_year,
)
from decisense.contracts.tools import (
    DimensionPerformanceInput,
    DimensionPerformanceOutput,
    MemberPerformance,
    ScoreComponent,
)

BASE_WEIGHTS = {"size": 0.35, "growth": 0.30, "margin": 0.20, "stability": 0.15}
MAX_MEMBERS = 2000
MIN_MONTHS_FOR_VOLATILITY = 6


def _percentiles(values: list[float | None], *, higher_is_better: bool = True) -> list[float]:
    """Percentile rank in 0..1 (ties share the average rank). Missing values get 0.5."""
    known = [v for v in values if v is not None]
    if len(known) <= 1:
        return [0.5 for _ in values]
    ordered = np.array(known, dtype=float)
    result: list[float] = []
    for v in values:
        if v is None:
            result.append(0.5)
            continue
        below = float((ordered < v).sum())
        equal = float((ordered == v).sum())
        rank = (below + (equal - 1) / 2.0) / (len(known) - 1)
        result.append(rank if higher_is_better else 1.0 - rank)
    return result


def _default_periods(ctx: AnalysisContext) -> tuple[str, str, str]:
    current = latest_complete_period("quarter", ctx.data_end)
    last_year = same_period_last_year(current)
    if parse_period(last_year).start >= ctx.data_start:
        return current, last_year, "the same quarter a year earlier (removes seasonality)"
    return current, previous_period(current), "the preceding quarter"


def analyze_dimension_performance(
    ctx: AnalysisContext, args: DimensionPerformanceInput
) -> DimensionPerformanceOutput:
    metric = ctx.additive_metric(args.metric)
    column = ctx.column(args.dimension)
    if column.unique_count > MAX_MEMBERS:
        raise invalid_input(
            f"'{args.dimension}' has {column.unique_count:,} distinct values; choose a coarser dimension."
        )
    notes: list[str] = []
    if args.current_period is None:
        current_label, comparison_label, basis = _default_periods(ctx)
        if args.comparison_period is not None:
            comparison_label = args.comparison_period
        else:
            notes.append(f"Growth compares {current_label} with {basis}.")
    else:
        current_label = args.current_period
        comparison_label = args.comparison_period or previous_period(current_label)
    current, comparison = parse_period(current_label), parse_period(comparison_label)
    notes += ctx.check_period_has_data(current) + ctx.check_period_has_data(comparison)

    group = ctx.group_expr(args.dimension)
    values = _two_period_values(ctx, metric.expression, group, current, comparison, args.filters)
    values = {m: v for m, v in values.items() if v[0] != 0 or v[1] != 0}
    if not values:
        raise insufficient_data("No rows match the requested periods and filters.")
    members = sorted(values)
    total = sum(values[m][0] for m in members)

    # Margin per member in the current period, if the dataset supports it.
    margins: dict[str, float | None] = {}
    margin_metric = ctx.profile.metric("gross_margin")
    if margin_metric is not None:
        where, params = ctx.where(current, args.filters)
        for member, value in ctx.con.fetchall(
            f"SELECT {group} AS m, {margin_metric.expression} FROM dataset{where} GROUP BY 1 ORDER BY 1",
            params,
        ):
            margins[str(member)] = num(value)

    # Volatility: coefficient of variation of the monthly metric up to the end of the current period.
    volatility: dict[str, float | None] = {}
    where, params = ctx.where(None, args.filters)
    connector = " AND " if where else " WHERE "
    monthly: dict[str, dict[date, float]] = {}
    months: set[date] = set()
    for member, month, value in ctx.con.fetchall(
        f"SELECT {group} AS m, CAST(date_trunc('month', {ctx.date_expr()}) AS DATE) AS month, "
        f"{metric.expression} FROM dataset{where}{connector}{ctx.date_expr()} <= ? "
        "GROUP BY 1, 2 ORDER BY 1, 2",
        [*params, current.end],
    ):
        monthly.setdefault(str(member), {})[month] = req(value)
        months.add(month)
    all_months = sorted(months)[-12:]
    if len(all_months) >= MIN_MONTHS_FOR_VOLATILITY:
        for member in members:
            series = np.array([monthly.get(member, {}).get(m, 0.0) for m in all_months])
            mean = float(series.mean())
            volatility[member] = num(float(series.std(ddof=1)) / mean, 6) if mean > 0 else None
    else:
        notes.append(
            f"Stability is not scored: it needs at least {MIN_MONTHS_FOR_VOLATILITY} months of history."
        )

    growth = {m: pct_change(values[m][0], values[m][1]) for m in members}
    components: dict[str, list[float]] = {
        "size": _percentiles([values[m][0] for m in members]),
        "growth": _percentiles([growth[m] for m in members]),
    }
    if any(v is not None for v in margins.values()):
        components["margin"] = _percentiles([margins.get(m) for m in members])
    if any(v is not None for v in volatility.values()):
        components["stability"] = _percentiles(
            [volatility.get(m) for m in members], higher_is_better=False
        )
    weight_sum = sum(BASE_WEIGHTS[name] for name in components)
    weights = {name: round(BASE_WEIGHTS[name] / weight_sum, 4) for name in components}

    scored: list[tuple[float, str, list[ScoreComponent]]] = []
    for i, member in enumerate(members):
        parts = [
            ScoreComponent(name=name, weight=weights[name], percentile=round(ranks[i], 4))
            for name, ranks in components.items()
        ]
        score = round(100.0 * sum(p.weight * p.percentile for p in parts), 2)
        scored.append((score, member, parts))
    scored.sort(key=lambda item: (-item[0], -values[item[1]][0], item[1]))

    listed = [
        MemberPerformance(
            member=member,
            rank=rank,
            value=values[member][0],
            share=req(values[member][0] / total, 6) if total else 0.0,
            comparison_value=values[member][1],
            growth_pct=growth[member],
            margin_pct=margins.get(member),
            volatility=volatility.get(member),
            score=score,
            score_components=parts,
        )
        for rank, (score, member, parts) in enumerate(scored, start=1)
    ][: args.top_n]

    if MISSING_LABEL in members:
        notes.append(f"Rows with no '{args.dimension}' are grouped as {MISSING_LABEL}.")
    if len(members) > args.top_n:
        notes.append(f"Showing the top {args.top_n} of {len(members)} members by score.")

    return DimensionPerformanceOutput(
        dimension=args.dimension,
        metric=metric.name,
        label=metric.label,
        current_period=current,
        comparison_period=comparison,
        member_count=len(members),
        total_value=req(total),
        score_weights=weights,
        members=listed,
        top_share=req(sum(m.value for m in listed) / total, 6) if total else 0.0,
        notes=notes,
    )
