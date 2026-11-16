"""Trend analysis of a metric over time."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import stats

from decisense.analytics.context import AnalysisContext, num, pct_change
from decisense.analytics.periods import parse_period
from decisense.analytics.timeseries import metric_series
from decisense.contracts.tools import AnalyzeTrendInput, AnalyzeTrendOutput

SIGNIFICANCE = 0.05


def analyze_trend(ctx: AnalysisContext, args: AnalyzeTrendInput) -> AnalyzeTrendOutput:
    period = parse_period(args.period) if args.period else None
    notes = ctx.check_period_has_data(period) if period else []
    series = metric_series(ctx, args.metric, args.grain, period=period, filters=args.filters)

    # Statistics use only complete buckets: a half-finished month is not a decline.
    usable = [p for p in series.complete() if p.value is not None]
    if series.last_period_partial:
        notes.append(
            f"The last {args.grain} ({series.points[-1].label}) is incomplete and is excluded "
            "from growth and trend statistics."
        )
    if series.first_period_partial:
        notes.append(
            f"The first {args.grain} ({series.points[0].label}) is incomplete and is excluded "
            "from growth and trend statistics."
        )

    values = np.array([p.value for p in usable], dtype=float)
    n = len(values)
    first = num(values[0]) if n else None
    last = num(values[-1]) if n else None

    average_growth = None
    if n >= 2 and values[0] > 0 and values[-1] > 0:
        average_growth = num(100.0 * ((values[-1] / values[0]) ** (1.0 / (n - 1)) - 1.0))

    slope = p_value = None
    direction: Literal["increasing", "decreasing", "flat", "undetermined"] = "undetermined"
    if n >= 3 and float(np.ptp(values)) > 0:
        fit = stats.linregress(np.arange(n, dtype=float), values)
        slope, p_value = num(fit.slope), num(fit.pvalue, 6)
        if p_value is not None and p_value < SIGNIFICANCE:
            direction = "increasing" if fit.slope > 0 else "decreasing"
        else:
            direction = "flat"
    elif n >= 3:
        slope, direction = 0.0, "flat"
    else:
        notes.append("Fewer than 3 complete periods: a trend cannot be determined.")

    peak = max(usable, key=lambda p: (p.value or 0.0, p.period_start), default=None)
    trough = min(usable, key=lambda p: (p.value or 0.0, p.period_start), default=None)

    return AnalyzeTrendOutput(
        metric=series.metric.name,
        label=series.metric.label,
        unit=series.metric.unit.value,
        grain=args.grain,
        points=series.points,
        n_periods=n,
        first_label=usable[0].label if usable else None,
        last_label=usable[-1].label if usable else None,
        first_value=first,
        last_value=last,
        total_change_pct=pct_change(last, first),
        average_period_growth_pct=average_growth,
        slope_per_period=slope,
        slope_p_value=p_value,
        trend_direction=direction,
        peak=peak,
        trough=trough,
        last_period_partial=series.last_period_partial,
        notes=notes,
    )
