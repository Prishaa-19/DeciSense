"""Deterministic analytics checked against hand-computed values (see tests/helpers.tiny_sales)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from decisense.analytics.context import AnalysisContext
from decisense.analytics.decomposition import decompose_change, default_dimensions
from decisense.analytics.errors import AnalyticsError
from decisense.analytics.kpi import calculate_kpi, compare_periods
from decisense.analytics.performance import analyze_dimension_performance
from decisense.analytics.periods import (
    bucket_end,
    bucket_label,
    latest_complete_period,
    parse_period,
    previous_period,
    same_period_last_year,
)
from decisense.analytics.trend import analyze_trend
from decisense.contracts.tools import (
    AnalyzeTrendInput,
    CalculateKpiInput,
    ComparePeriodsInput,
    DecompositionInput,
    DimensionPerformanceInput,
    Filter,
    FilterOp,
    ToolErrorCode,
)
from tests.helpers import analysis_context, tiny_sales

DS = "ds_table"


@pytest.fixture
def ctx(tmp_path: Path):  # type: ignore[no-untyped-def]
    with analysis_context(tiny_sales(), tmp_path) as context:
        yield context


# --------------------------------------------------------------------------- periods


@pytest.mark.parametrize(
    ("label", "start", "end"),
    [
        ("2026", date(2026, 1, 1), date(2026, 12, 31)),
        ("2026-Q3", date(2026, 7, 1), date(2026, 9, 30)),
        ("2026q1", date(2026, 1, 1), date(2026, 3, 31)),
        ("2024-02", date(2024, 2, 1), date(2024, 2, 29)),  # leap year
        ("2026-07-14", date(2026, 7, 14), date(2026, 7, 14)),
        ("2026-07-01..2026-08-15", date(2026, 7, 1), date(2026, 8, 15)),
    ],
)
def test_parse_period(label: str, start: date, end: date) -> None:
    period = parse_period(label)
    assert (period.start, period.end) == (start, end)


@pytest.mark.parametrize(
    "label",
    ["Q3", "2026-13", "2026-Q5", "last quarter", "2026-02-30", "2026-08-01..2026-07-01", ""],
)
def test_invalid_periods_are_rejected(label: str) -> None:
    with pytest.raises(AnalyticsError) as excinfo:
        parse_period(label)
    assert excinfo.value.code is ToolErrorCode.INVALID_INPUT


@pytest.mark.parametrize(
    ("label", "previous", "last_year"),
    [
        ("2026", "2025", "2025"),
        ("2026-Q1", "2025-Q4", "2025-Q1"),
        ("2026-Q3", "2026-Q2", "2025-Q3"),
        ("2026-01", "2025-12", "2025-01"),
        ("2026-03-01", "2026-02-28", "2025-03-01"),
        ("2026-03-01..2026-03-10", "2026-02-19..2026-02-28", "2025-03-01..2025-03-10"),
        ("2024-02-29", "2024-02-28", "2023-02-28"),
    ],
)
def test_previous_and_year_ago_periods(label: str, previous: str, last_year: str) -> None:
    assert previous_period(label) == previous
    assert same_period_last_year(label) == last_year


def test_latest_complete_period_and_buckets() -> None:
    assert latest_complete_period("quarter", date(2026, 9, 30)) == "2026-Q3"
    assert latest_complete_period("quarter", date(2026, 9, 29)) == "2026-Q2"
    assert latest_complete_period("month", date(2026, 1, 15)) == "2025-12"
    assert latest_complete_period("year", date(2026, 6, 1)) == "2025"
    assert bucket_label(date(2026, 7, 1), "quarter") == "2026-Q3"
    assert bucket_label(date(2026, 7, 1), "month") == "2026-07"
    assert bucket_end(date(2026, 7, 6), "week") == date(2026, 7, 12)
    assert bucket_end(date(2026, 2, 1), "month") == date(2026, 2, 28)


# --------------------------------------------------------------------------- KPI


def test_kpi_totals(ctx: AnalysisContext) -> None:
    def kpi(metric: str, **kwargs: object) -> float | None:
        return calculate_kpi(ctx, CalculateKpiInput(dataset_id=DS, metric=metric, **kwargs)).value  # type: ignore[arg-type]

    assert kpi("revenue") == 360.0
    assert kpi("units") == 47.0
    assert kpi("cost") == 190.0
    assert kpi("gross_profit") == 170.0
    assert kpi("gross_margin") == pytest.approx(100 * 170 / 360, abs=1e-4)
    assert kpi("average_price") == pytest.approx(360 / 47, abs=1e-4)
    assert kpi("customer_count") == 3.0
    assert kpi("row_count") == 6.0
    assert kpi("revenue", period="2026-Q1") == 200.0
    assert kpi("gross_margin", period="2026-Q1") == 45.0
    assert kpi("gross_margin", period="2026-Q2") == 50.0
    assert kpi("revenue", period="2026-03") == 100.0


def test_kpi_group_by_gives_shares_in_stable_order(ctx: AnalysisContext) -> None:
    out = calculate_kpi(ctx, CalculateKpiInput(dataset_id=DS, metric="revenue", group_by="region"))
    assert [(g.group, g.value) for g in out.groups] == [("North", 238.0), ("South", 122.0)]
    assert out.groups[0].share == pytest.approx(238 / 360, abs=1e-6)
    assert sum(g.share or 0 for g in out.groups) == pytest.approx(1.0, abs=1e-6)
    # A ratio metric has no meaningful share of total.
    margin = calculate_kpi(
        ctx, CalculateKpiInput(dataset_id=DS, metric="gross_margin", group_by="product")
    )
    assert all(g.share is None for g in margin.groups)


def test_kpi_filters(ctx: AnalysisContext) -> None:
    def revenue(*filters: Filter) -> float | None:
        return calculate_kpi(
            ctx, CalculateKpiInput(dataset_id=DS, metric="revenue", filters=list(filters))
        ).value

    assert revenue(Filter(column="product", value="A")) == 220.0
    assert revenue(Filter(column="product", op=FilterOp.NE, value="A")) == 140.0
    assert revenue(Filter(column="region", op=FilterOp.IN, value=["North", "South"])) == 360.0
    assert revenue(Filter(column="units", op=FilterOp.GTE, value=10)) == 172.0
    assert (
        revenue(Filter(column="product", value="A"), Filter(column="region", value="South"))
        == 122.0
    )
    assert revenue(Filter(column="date", op=FilterOp.GTE, value="2026-04-01")) == 160.0


def test_filter_values_are_bound_not_interpolated(ctx: AnalysisContext) -> None:
    hostile = "A' OR '1'='1"
    with pytest.raises(AnalyticsError) as excinfo:
        calculate_kpi(
            ctx,
            CalculateKpiInput(
                dataset_id=DS, metric="revenue", filters=[Filter(column="product", value=hostile)]
            ),
        )
    assert excinfo.value.code is ToolErrorCode.INSUFFICIENT_DATA  # matched nothing; did not inject
    assert all(hostile not in query for query in ctx.con.queries)  # type: ignore[attr-defined]


def test_kpi_errors_are_typed(ctx: AnalysisContext) -> None:
    cases = [
        (CalculateKpiInput(dataset_id=DS, metric="ad_spend"), ToolErrorCode.METRIC_UNAVAILABLE),
        (
            CalculateKpiInput(dataset_id=DS, metric="revenue", group_by="store"),
            ToolErrorCode.MISSING_COLUMN,
        ),
        (
            CalculateKpiInput(dataset_id=DS, metric="revenue", period="2030"),
            ToolErrorCode.INSUFFICIENT_DATA,
        ),
        (
            CalculateKpiInput(
                dataset_id=DS,
                metric="revenue",
                filters=[Filter(column="product", op=FilterOp.GT, value="A")],
            ),
            ToolErrorCode.INVALID_INPUT,
        ),
    ]
    for args, code in cases:
        with pytest.raises(AnalyticsError) as excinfo:
            calculate_kpi(ctx, args)
        assert excinfo.value.code is code, args
    with pytest.raises(AnalyticsError) as excinfo:
        calculate_kpi(ctx, CalculateKpiInput(dataset_id=DS, metric="ad_spend"))
    assert "revenue" in excinfo.value.details["available_metrics"]


# --------------------------------------------------------------------------- comparison


def test_compare_periods_exact_values(ctx: AnalysisContext) -> None:
    out = compare_periods(
        ctx,
        ComparePeriodsInput(
            dataset_id=DS, metric="revenue", current_period="2026-Q2", comparison_period="2026-Q1"
        ),
    )
    assert out.current_value == 160.0
    assert out.comparison_value == 200.0
    assert out.absolute_change == -40.0
    assert out.percentage_change == -20.0
    assert out.direction == "down"
    assert (out.current_row_count, out.comparison_row_count) == (3, 3)
    assert out.notes == []


def test_compare_periods_on_a_ratio_metric(ctx: AnalysisContext) -> None:
    out = compare_periods(
        ctx,
        ComparePeriodsInput(
            dataset_id=DS,
            metric="gross_margin",
            current_period="2026-Q2",
            comparison_period="2026-Q1",
        ),
    )
    assert (out.comparison_value, out.current_value) == (45.0, 50.0)
    assert out.absolute_change == 5.0
    assert out.percentage_change == pytest.approx(100 * 5 / 45, abs=1e-4)
    assert out.direction == "up"


def test_compare_periods_flags_partial_coverage_and_refuses_empty_periods(
    ctx: AnalysisContext,
) -> None:
    partial = compare_periods(
        ctx,
        ComparePeriodsInput(
            dataset_id=DS, metric="revenue", current_period="2026", comparison_period="2026-Q1"
        ),
    )
    assert any("only partly covered" in n for n in partial.notes)
    assert any("differ in length" in n for n in partial.notes)
    with pytest.raises(AnalyticsError) as excinfo:
        compare_periods(
            ctx,
            ComparePeriodsInput(
                dataset_id=DS,
                metric="revenue",
                current_period="2026-Q2",
                comparison_period="2025-Q2",
            ),
        )
    assert excinfo.value.code is ToolErrorCode.INSUFFICIENT_DATA
    assert "2026-01-01" in excinfo.value.message


# --------------------------------------------------------------------------- trend


def test_trend_statistics(ctx: AnalysisContext) -> None:
    out = analyze_trend(ctx, AnalyzeTrendInput(dataset_id=DS, metric="revenue", grain="month"))
    assert [p.value for p in out.points] == [50.0, 50.0, 100.0, 48.0, 72.0, 40.0]
    assert [p.label for p in out.points][:2] == ["2026-01", "2026-02"]
    assert out.n_periods == 6
    assert (out.first_value, out.last_value) == (50.0, 40.0)
    assert out.total_change_pct == -20.0
    assert out.average_period_growth_pct == pytest.approx(
        100 * ((40 / 50) ** (1 / 5) - 1), abs=1e-4
    )
    assert out.slope_per_period == pytest.approx(-18 / 17.5, abs=1e-4)
    assert out.trend_direction == "flat"  # the slope is nowhere near significant
    assert out.peak is not None
    assert out.peak.label == "2026-03"
    assert out.trough is not None
    assert out.trough.label == "2026-06"
    assert out.last_period_partial is False


def test_trend_fills_gaps_and_excludes_partial_last_period(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-01", "2026-01-31", "2026-03-31", "2026-04-10"]),
            "revenue": [10.0, 20.0, 60.0, 5.0],
        }
    )
    with analysis_context(frame, tmp_path) as context:
        out = analyze_trend(context, AnalyzeTrendInput(dataset_id=DS, metric="revenue"))
    # February had no sales: an additive metric is 0 there, not missing.
    assert [(p.label, p.value) for p in out.points] == [
        ("2026-01", 30.0),
        ("2026-02", 0.0),
        ("2026-03", 60.0),
        ("2026-04", 5.0),
    ]
    assert out.last_period_partial is True
    assert out.n_periods == 3  # April is cut off by the end of the data
    assert out.last_value == 60.0
    assert any("incomplete" in n for n in out.notes)


def test_significant_trend_is_detected(tmp_path: Path) -> None:
    months = pd.date_range("2025-01-01", periods=12, freq="MS")
    frame = pd.DataFrame({"date": months, "revenue": [100.0 + 10 * i for i in range(12)]})
    frame.loc[len(frame)] = [pd.Timestamp("2025-12-31"), 0.0]  # make December a complete month
    with analysis_context(frame, tmp_path) as context:
        out = analyze_trend(context, AnalyzeTrendInput(dataset_id=DS, metric="revenue"))
    assert out.trend_direction == "increasing"
    assert out.slope_per_period == 10.0
    assert out.slope_p_value is not None
    assert out.slope_p_value < 0.001


# --------------------------------------------------------------------------- decomposition


def _decompose(ctx: AnalysisContext, **kwargs: object):  # type: ignore[no-untyped-def]
    return decompose_change(
        ctx,
        DecompositionInput(
            dataset_id=DS,
            current_period="2026-Q2",
            comparison_period="2026-Q1",
            **kwargs,  # type: ignore[arg-type]
        ),
    )


def test_contributions_by_dimension(ctx: AnalysisContext) -> None:
    out = _decompose(ctx, dimensions=["product", "region"])
    assert (out.comparison_value, out.current_value, out.total_change) == (200.0, 160.0, -40.0)
    assert out.total_change_pct == -20.0

    product = out.by_dimension[0]
    assert [c.member for c in product.contributors] == ["B", "A"]  # biggest decliner first
    b, a = product.contributors
    assert (b.comparison_value, b.current_value, b.absolute_change) == (100.0, 40.0, -60.0)
    assert b.percentage_change == -60.0
    assert b.contribution_pct == 150.0
    assert (a.absolute_change, a.percentage_change, a.contribution_pct) == (20.0, 20.0, -50.0)
    assert product.concentration == 0.75  # 60 of 80 gross movement

    region = out.by_dimension[1]
    north, south = region.contributors
    assert (north.member, north.absolute_change, north.contribution_pct) == ("North", -62.0, 155.0)
    assert (south.member, south.absolute_change, south.contribution_pct) == ("South", 22.0, -55.0)
    for dimension in out.by_dimension:
        assert sum(c.contribution_pct or 0 for c in dimension.contributors) == pytest.approx(100.0)
        assert sum(c.absolute_change for c in dimension.contributors) == pytest.approx(-40.0)


def test_price_volume_mix_bridge_is_exact(ctx: AnalysisContext) -> None:
    pvm = _decompose(ctx).price_volume
    assert pvm is not None
    assert pvm.entity_column == "product"
    assert pvm.volume_effect == -24.0  # (22 - 25) units x 8.00 average price
    assert pvm.mix_effect == -36.0  # fewer of the expensive product B
    assert pvm.price_effect == 20.0  # A went from 5.00 to 6.00 on 20 units
    assert pvm.volume_effect + pvm.mix_effect + pvm.price_effect == pvm.total_change == -40.0
    assert pvm.comparison_avg_price == 8.0
    assert pvm.current_avg_price == pytest.approx(160 / 22, abs=1e-4)


def test_bridge_handles_products_that_appear_or_disappear(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-10", "2026-01-11", "2026-02-10", "2026-02-11"]),
            "product": ["Old", "Stays", "Stays", "New"],
            "units": [10, 10, 10, 4],
            "revenue": [100.0, 50.0, 60.0, 80.0],
        }
    )
    with analysis_context(frame, tmp_path) as context:
        out = decompose_change(
            context,
            DecompositionInput(
                dataset_id=DS, current_period="2026-02", comparison_period="2026-01"
            ),
        )
    pvm = out.price_volume
    assert pvm is not None
    assert out.total_change == -10.0
    assert pvm.price_effect == 10.0  # only 'Stays' has a price in both months: 5 -> 6 on 10 units
    assert pvm.volume_effect + pvm.mix_effect + pvm.price_effect == pytest.approx(-10.0)


def test_decomposition_defaults_and_guards(ctx: AnalysisContext) -> None:
    assert default_dimensions(ctx) == ["product", "region"]
    assert [d.dimension for d in _decompose(ctx).by_dimension] == ["product", "region"]
    with pytest.raises(AnalyticsError) as excinfo:
        _decompose(ctx, metric="gross_margin")
    assert excinfo.value.code is ToolErrorCode.INVALID_INPUT
    assert "revenue" in excinfo.value.details["additive_metrics"]
    # Units decompose too, but have no price/volume bridge.
    units = _decompose(ctx, metric="units")
    assert units.total_change == -3.0
    assert units.price_volume is None


# --------------------------------------------------------------------------- ranking


def test_dimension_performance_scores(ctx: AnalysisContext) -> None:
    out = analyze_dimension_performance(
        ctx,
        DimensionPerformanceInput(
            dataset_id=DS,
            dimension="product",
            current_period="2026-Q2",
            comparison_period="2026-Q1",
        ),
    )
    assert out.score_weights == {"size": 0.35, "growth": 0.3, "margin": 0.2, "stability": 0.15}
    a, b = out.members
    assert (a.member, a.rank, a.value, a.growth_pct, a.margin_pct) == ("A", 1, 120.0, 20.0, 50.0)
    assert (b.member, b.rank, b.value, b.growth_pct, b.margin_pct) == ("B", 2, 40.0, -60.0, 50.0)
    assert a.share == 0.75
    # A leads on size, growth and stability; margins tie at the 50th percentile.
    assert a.score == 90.0
    assert b.score == 10.0
    assert a.volatility == pytest.approx(0.811, abs=1e-3)
    assert b.volatility == pytest.approx(1.75, abs=1e-3)
    assert out.total_value == 160.0
    assert out.top_share == 1.0


def test_dimension_performance_defaults_to_latest_complete_quarter(ctx: AnalysisContext) -> None:
    out = analyze_dimension_performance(
        ctx, DimensionPerformanceInput(dataset_id=DS, dimension="region")
    )
    assert out.current_period.label == "2026-Q2"
    assert out.comparison_period.label == "2026-Q1"  # no data a year earlier
    assert any("preceding quarter" in n for n in out.notes)


def test_monthly_table_treats_its_last_month_as_complete(tmp_path: Path) -> None:
    # One row per month, stamped on the 1st. The data "ends" on 1 June, but June is covered.
    months = pd.date_range("2025-01-01", periods=18, freq="MS")
    frame = pd.DataFrame({"month": months, "sales": [100.0 + 5 * i for i in range(18)]})
    with analysis_context(frame, tmp_path) as context:
        assert context.profile.date_range is not None
        assert context.profile.date_range.inferred_grain == "month"
        assert context.data_end == date(2026, 6, 30)
        out = analyze_trend(context, AnalyzeTrendInput(dataset_id=DS, metric="revenue"))
        june = calculate_kpi(
            context, CalculateKpiInput(dataset_id=DS, metric="revenue", period="2026-06")
        )
    assert out.last_period_partial is False
    assert out.n_periods == 18
    assert out.last_label == "2026-06"
    assert june.value == 185.0
    assert june.notes == []  # not flagged as partly covered
    assert latest_complete_period("month", date(2026, 6, 30)) == "2026-06"
