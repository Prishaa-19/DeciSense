"""A metric as a regular time series: one value per bucket, gaps made explicit."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from decisense.analytics.context import AnalysisContext, num, to_date
from decisense.analytics.errors import insufficient_data
from decisense.analytics.periods import bucket_end, bucket_label, next_bucket
from decisense.contracts.dataset import MetricDefinition
from decisense.contracts.tools import Filter, ResolvedPeriod, TimePoint


@dataclass
class MetricSeries:
    metric: MetricDefinition
    grain: str
    points: list[TimePoint]
    first_period_partial: bool
    last_period_partial: bool

    def complete(self) -> list[TimePoint]:
        """Points excluding buckets cut off by the edges of the data."""
        points = self.points
        if self.last_period_partial and points:
            points = points[:-1]
        if self.first_period_partial and points:
            points = points[1:]
        return points


def metric_series(
    ctx: AnalysisContext,
    metric_name: str,
    grain: str,
    *,
    period: ResolvedPeriod | None = None,
    filters: list[Filter] | None = None,
) -> MetricSeries:
    metric = ctx.metric(metric_name)
    where, params = ctx.where(period, filters)
    rows = ctx.con.fetchall(
        f"SELECT CAST(date_trunc('{grain}', {ctx.date_expr()}) AS DATE) AS bucket, "
        f"{metric.expression} AS value FROM dataset{where} GROUP BY 1 ORDER BY 1",
        params,
    )
    if not rows:
        raise insufficient_data("No rows match the requested period and filters.")

    observed = {to_date(r[0]): num(r[1]) for r in rows}
    first_bucket, last_bucket = to_date(rows[0][0]), to_date(rows[-1][0])

    # Fill missing buckets: nothing sold is 0 for an additive metric, unknown for a ratio.
    points: list[TimePoint] = []
    cursor = first_bucket
    while cursor <= last_bucket:
        value = observed.get(cursor, 0.0 if metric.additive else None)
        points.append(
            TimePoint(period_start=cursor, label=bucket_label(cursor, grain), value=value)
        )
        cursor = next_bucket(cursor, grain)

    # A bucket is partial when the *data* (or the requested period) stops inside it.
    lower: date = max(ctx.data_start, period.start) if period else ctx.data_start
    upper: date = min(ctx.data_end, period.end) if period else ctx.data_end
    return MetricSeries(
        metric=metric,
        grain=grain,
        points=points,
        first_period_partial=grain != "day" and lower > first_bucket,
        last_period_partial=grain != "day" and upper < bucket_end(last_bucket, grain),
    )
