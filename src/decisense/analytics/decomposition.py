"""Attribute the change in an additive metric between two periods.

Two views of the same change:

1. By dimension: how much each member (product, region, ...) moved, as a share
   of the total change. Shares across all members of a dimension sum to 100%.

2. Price / volume / mix bridge (revenue only, when units exist), at the
   granularity of one entity column e:

       volume = (Q1 - Q0) * P0_avg                 more or fewer units at the old average price
       mix    = sum_e (q1_e - q0_e) * p0_e - volume  shift between cheap and expensive entities
       price  = sum_e (p1_e - p0_e) * q1_e          change in each entity's own price

   volume + mix + price equals the revenue change exactly.
"""

from __future__ import annotations

from decisense.analytics.context import AnalysisContext, num, pct_change, req
from decisense.analytics.errors import insufficient_data
from decisense.analytics.periods import parse_period
from decisense.common.sql import quote_ident as q
from decisense.contracts.tools import (
    Contributor,
    DecompositionInput,
    DecompositionOutput,
    DimensionContribution,
    Filter,
    PriceVolumeEffect,
    ResolvedPeriod,
)

MAX_AUTO_DIMENSIONS = 5
MAX_MEMBERS = 200
_PREFERRED_ORDER = ["category", "product", "region", "channel", "promotion"]


def default_dimensions(ctx: AnalysisContext) -> list[str]:
    """Dimensions worth attributing to: business-meaningful first, low cardinality only."""
    profile = ctx.profile
    usable = [
        c.name
        for c in profile.columns
        if c.name in profile.dimensions and 2 <= c.unique_count <= MAX_MEMBERS
    ]
    preferred = [profile.semantic[m] for m in _PREFERRED_ORDER if profile.semantic.get(m) in usable]
    rest = [c for c in usable if c not in preferred]
    return (preferred + rest)[:MAX_AUTO_DIMENSIONS]


def _two_period_values(
    ctx: AnalysisContext,
    expression: str,
    group: str,
    current: ResolvedPeriod,
    comparison: ResolvedPeriod,
    filters: list[Filter],
) -> dict[str, tuple[float, float]]:
    """member -> (current value, comparison value)."""
    where, params = ctx.where(None, filters)
    date = ctx.date_expr()
    connector = " AND " if where else " WHERE "
    rows = ctx.con.fetchall(
        f"SELECT {group} AS member, "
        f"CASE WHEN {date} BETWEEN ? AND ? THEN 'current' ELSE 'comparison' END AS which, "
        f"{expression} AS value FROM dataset{where}{connector}"
        f"({date} BETWEEN ? AND ? OR {date} BETWEEN ? AND ?) GROUP BY 1, 2 ORDER BY 1, 2",
        [
            current.start, current.end, *params,
            current.start, current.end, comparison.start, comparison.end,
        ],
    )  # fmt: skip
    values: dict[str, list[float]] = {}
    for member, which, value in rows:
        slot = values.setdefault(str(member), [0.0, 0.0])
        slot[0 if which == "current" else 1] = req(value)
    return {member: (v[0], v[1]) for member, v in values.items()}


def decompose_change(ctx: AnalysisContext, args: DecompositionInput) -> DecompositionOutput:
    metric = ctx.additive_metric(args.metric)
    current = parse_period(args.current_period)
    comparison = parse_period(args.comparison_period)
    notes = ctx.check_period_has_data(current) + ctx.check_period_has_data(comparison)

    totals = _two_period_values(ctx, metric.expression, "'all'", current, comparison, args.filters)
    if "all" not in totals:
        raise insufficient_data("No rows match either period with the given filters.")
    current_total, comparison_total = totals["all"]
    total_change = req(current_total - comparison_total)

    dimensions = args.dimensions or default_dimensions(ctx)
    if not dimensions:
        notes.append("The dataset has no suitable dimensions to attribute the change to.")

    by_dimension: list[DimensionContribution] = []
    for dimension in dimensions:
        column = ctx.column(dimension)
        if column.unique_count > 5000:
            notes.append(f"'{dimension}' was skipped: {column.unique_count:,} distinct values.")
            continue
        members = _two_period_values(
            ctx, metric.expression, ctx.group_expr(dimension), current, comparison, args.filters
        )
        contributors = [
            Contributor(
                member=member,
                current_value=cur,
                comparison_value=cmp_,
                absolute_change=req(cur - cmp_),
                percentage_change=pct_change(cur, cmp_),
                contribution_pct=(
                    num(100.0 * (cur - cmp_) / total_change) if total_change != 0 else None
                ),
                comparison_share_pct=(
                    num(100.0 * cmp_ / comparison_total) if comparison_total != 0 else None
                ),
            )
            for member, (cur, cmp_) in members.items()
        ]
        # Biggest movers in the direction of the total change come first.
        sign = -1.0 if total_change < 0 else 1.0
        contributors.sort(key=lambda c: (-sign * c.absolute_change, c.member))
        gross = sum(abs(c.absolute_change) for c in contributors)
        concentration = num(abs(contributors[0].absolute_change) / gross, 6) if gross > 0 else None
        by_dimension.append(
            DimensionContribution(
                dimension=dimension,
                member_count=len(contributors),
                contributors=contributors[: args.top_n],
                concentration=concentration,
            )
        )

    price_volume = None
    if metric.name == "revenue":
        price_volume = _price_volume_mix(ctx, metric.expression, current, comparison, args.filters)
        if price_volume is None:
            notes.append(
                "A price/volume/mix bridge was not computed: it needs a units column and a "
                "product-like column."
            )

    return DecompositionOutput(
        metric=metric.name,
        label=metric.label,
        unit=metric.unit.value,
        current_period=current,
        comparison_period=comparison,
        current_value=current_total,
        comparison_value=comparison_total,
        total_change=total_change,
        total_change_pct=pct_change(current_total, comparison_total),
        by_dimension=by_dimension,
        price_volume=price_volume,
        notes=notes,
    )


def _price_volume_mix(
    ctx: AnalysisContext,
    revenue_expression: str,
    current: ResolvedPeriod,
    comparison: ResolvedPeriod,
    filters: list[Filter],
) -> PriceVolumeEffect | None:
    semantic = ctx.profile.semantic
    units = semantic.get("units")
    entity = semantic.get("product") or semantic.get("category")
    if units is None or entity is None:
        return None

    group = ctx.group_expr(entity)
    revenue = _two_period_values(ctx, revenue_expression, group, current, comparison, filters)
    volume = _two_period_values(ctx, f"SUM({q(units)})", group, current, comparison, filters)

    q1_total = sum(volume.get(e, (0.0, 0.0))[0] for e in revenue)
    q0_total = sum(volume.get(e, (0.0, 0.0))[1] for e in revenue)
    r1_total = sum(v[0] for v in revenue.values())
    r0_total = sum(v[1] for v in revenue.values())
    if q0_total <= 0 or q1_total <= 0:
        return None
    p0_avg = r0_total / q0_total

    volume_effect = (q1_total - q0_total) * p0_avg
    at_old_prices = 0.0  # sum_e (q1_e - q0_e) * p0_e
    price_effect = 0.0
    for e, (r1, r0) in revenue.items():
        q1, q0 = volume.get(e, (0.0, 0.0))
        p1 = r1 / q1 if q1 > 0 else None
        p0 = r0 / q0 if q0 > 0 else None
        # An entity sold in only one period has no price change; its whole revenue is volume/mix.
        if p0 is None and p1 is None:
            continue
        if p0 is None:
            p0 = p1
        if p1 is None:
            p1 = p0
        assert p0 is not None
        assert p1 is not None
        at_old_prices += (q1 - q0) * p0
        price_effect += (p1 - p0) * q1

    total_change = r1_total - r0_total
    mix_effect = at_old_prices - volume_effect

    def share(effect: float) -> float | None:
        return num(100.0 * effect / total_change) if total_change != 0 else None

    return PriceVolumeEffect(
        entity_column=entity,
        price_definition="revenue divided by units, per " + entity,
        volume_effect=req(volume_effect),
        price_effect=req(price_effect),
        mix_effect=req(mix_effect),
        total_change=req(total_change),
        volume_share_pct=share(volume_effect),
        mix_share_pct=share(mix_effect),
        price_share_pct=share(price_effect),
        current_avg_price=num(r1_total / q1_total),
        comparison_avg_price=num(p0_avg),
        current_volume=req(q1_total),
        comparison_volume=req(q0_total),
    )
