"""Anomaly detection, segmentation, forecasting, elasticity and regression on constructed data
where the right answer is known exactly."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decisense.analytics.anomalies import detect_anomalies
from decisense.analytics.elasticity import calculate_elasticity
from decisense.analytics.errors import AnalyticsError
from decisense.analytics.forecasting import MODEL_NAMES, forecast_metric
from decisense.analytics.regression import run_regression
from decisense.analytics.segmentation import segment_customers
from decisense.contracts.tools import (
    DetectAnomaliesInput,
    ElasticityInput,
    ForecastInput,
    RegressionInput,
    SegmentCustomersInput,
    ToolErrorCode,
)
from tests.helpers import analysis_context, tiny_sales

DS = "ds_table"


def _daily(values: list[float], start: str = "2026-01-01") -> pd.DataFrame:
    return pd.DataFrame(
        {"date": pd.date_range(start, periods=len(values), freq="D"), "revenue": values}
    )


def _monthly(values: list[float], start: str = "2023-01-01") -> pd.DataFrame:
    """One row on the first and one (zero) on the last day of each month, so months are complete."""
    firsts = pd.date_range(start, periods=len(values), freq="MS")
    lasts = firsts + pd.offsets.MonthEnd(0)
    return pd.concat(
        [
            pd.DataFrame({"date": firsts, "revenue": values}),
            pd.DataFrame({"date": lasts, "revenue": 0.0}),
        ],
        ignore_index=True,
    )


# --------------------------------------------------------------------------- anomalies


@pytest.mark.parametrize("method", ["zscore", "iqr", "rolling"])
def test_a_single_spike_is_found_by_every_method(tmp_path: Path, method: str) -> None:
    values = [100.0 + (i % 5) for i in range(60)]
    values[40] = 300.0
    with analysis_context(_daily(values), tmp_path) as ctx:
        out = detect_anomalies(
            ctx,
            DetectAnomaliesInput(dataset_id=DS, metric="revenue", grain="day", method=method),  # type: ignore[arg-type]
        )
    assert [a.label for a in out.anomalies] == ["2026-02-10"]
    spike = out.anomalies[0]
    assert spike.value == 300.0
    assert spike.direction == "high"
    assert spike.deviation == pytest.approx(300.0 - spike.expected)
    assert spike.score > out.threshold
    assert out.n_periods == 60
    assert any("does not explain" in n for n in out.notes)


def test_zscore_values_are_exact(tmp_path: Path) -> None:
    values = [10.0] * 19 + [30.0]
    with analysis_context(_daily(values), tmp_path) as ctx:
        out = detect_anomalies(
            ctx, DetectAnomaliesInput(dataset_id=DS, metric="revenue", grain="day", method="zscore")
        )
    mean, std = np.mean(values), np.std(values, ddof=1)
    assert out.anomalies[0].expected == pytest.approx(mean)
    assert out.anomalies[0].score == pytest.approx((30 - mean) / std, abs=1e-3)


def test_a_dip_is_flagged_as_low_and_a_calm_series_has_no_anomalies(tmp_path: Path) -> None:
    values = [100.0 + (i % 3) for i in range(40)]
    with analysis_context(_daily(values), tmp_path, "calm") as ctx:
        calm = detect_anomalies(
            ctx, DetectAnomaliesInput(dataset_id=DS, metric="revenue", grain="day")
        )
    assert calm.anomalies == []
    values[30] = 20.0
    with analysis_context(_daily(values), tmp_path, "dip") as ctx:
        dipped = detect_anomalies(
            ctx, DetectAnomaliesInput(dataset_id=DS, metric="revenue", grain="day")
        )
    assert [(a.label, a.direction) for a in dipped.anomalies] == [("2026-01-31", "low")]


def test_seasonal_method_ignores_the_seasonal_peak_but_finds_the_outlier(tmp_path: Path) -> None:
    months = 48
    values = [1000.0 + 300.0 * np.sin(2 * np.pi * i / 12) + 5.0 * i for i in range(months)]
    values[29] += 600.0
    with analysis_context(_monthly(values), tmp_path) as ctx:
        out = detect_anomalies(
            ctx,
            DetectAnomaliesInput(
                dataset_id=DS, metric="revenue", grain="month", method="seasonal_residual"
            ),
        )
    assert out.method == "seasonal_residual"
    assert out.anomalies[0].label == "2025-06"
    assert len(out.anomalies) <= 2


def test_seasonal_method_falls_back_and_says_so_when_history_is_short(tmp_path: Path) -> None:
    with analysis_context(_monthly([100.0 + i for i in range(14)]), tmp_path) as ctx:
        out = detect_anomalies(
            ctx,
            DetectAnomaliesInput(
                dataset_id=DS, metric="revenue", grain="month", method="seasonal_residual"
            ),
        )
    assert out.method == "rolling"
    assert any("rolling method was used instead" in n for n in out.notes)


def test_anomaly_detection_refuses_too_little_data(tmp_path: Path) -> None:
    with (
        analysis_context(_daily([1.0, 2.0, 3.0, 4.0, 5.0]), tmp_path) as ctx,
        pytest.raises(AnalyticsError) as excinfo,
    ):
        detect_anomalies(ctx, DetectAnomaliesInput(dataset_id=DS, metric="revenue", grain="day"))
    assert excinfo.value.code is ToolErrorCode.INSUFFICIENT_DATA


# --------------------------------------------------------------------------- segmentation


def _customers() -> pd.DataFrame:
    """30 customers. c00 buys every week to the end; c29 bought once, long ago."""
    rows = []
    end = pd.Timestamp("2026-06-30")
    for i in range(30):
        purchases = 30 - i  # c00: 30 purchases ... c29: 1 purchase
        last = end - pd.Timedelta(days=6 * i)  # c00 most recent ... c29 least recent
        for k in range(purchases):
            rows.append(
                {
                    "date": last - pd.Timedelta(days=7 * k),
                    "customer_id": f"c{i:02d}",
                    "revenue": 100.0 - 2 * i,
                }
            )
    return pd.DataFrame(rows)


def test_rfm_segments(tmp_path: Path) -> None:
    with analysis_context(_customers(), tmp_path) as ctx:
        out = segment_customers(ctx, SegmentCustomersInput(dataset_id=DS))
    assert out.customer_column == "customer_id"
    assert out.customer_count == 30
    assert out.as_of_date.isoformat() == "2026-06-30"
    by_name = {s.segment: s for s in out.segments}
    # Recency, frequency and spend are perfectly aligned here, so the top 12 customers
    # (two best quintiles on every axis) are Champions and the bottom 12 are Lapsed.
    assert by_name["Champions"].customer_count == 12
    assert by_name["Lapsed"].customer_count == 12
    assert sum(s.customer_count for s in out.segments) == 30
    assert sum(s.customer_share for s in out.segments) == pytest.approx(1.0, abs=1e-5)
    assert sum(s.value_share for s in out.segments) == pytest.approx(1.0, abs=1e-5)
    assert by_name["Champions"].avg_recency_days < by_name["Lapsed"].avg_recency_days
    assert by_name["Champions"].value_share > 0.6

    spend = sorted((30 - i) * (100.0 - 2 * i) for i in range(30))[::-1]
    assert out.top_decile_value_share == pytest.approx(sum(spend[:3]) / sum(spend), abs=1e-6)
    assert out.top_10_customers_value_share == pytest.approx(sum(spend[:10]) / sum(spend), abs=1e-6)
    assert out.repeat_customer_rate == pytest.approx(29 / 30, abs=1e-6)


def test_segmentation_refuses_when_data_cannot_support_it(tmp_path: Path) -> None:
    with (
        analysis_context(tiny_sales(), tmp_path, "few") as ctx,
        pytest.raises(AnalyticsError) as excinfo,
    ):
        segment_customers(ctx, SegmentCustomersInput(dataset_id=DS))
    assert excinfo.value.code is ToolErrorCode.INSUFFICIENT_DATA
    assert "at least 20 customers" in excinfo.value.message

    no_customer = tiny_sales().drop(columns=["customer_id"])
    with (
        analysis_context(no_customer, tmp_path, "none") as ctx,
        pytest.raises(AnalyticsError) as excinfo,
    ):
        segment_customers(ctx, SegmentCustomersInput(dataset_id=DS))
    assert "no customer identifier" in excinfo.value.message


# --------------------------------------------------------------------------- forecasting


def test_linear_series_selects_drift_and_extrapolates_exactly(tmp_path: Path) -> None:
    with analysis_context(_monthly([100.0 + 10 * i for i in range(24)]), tmp_path) as ctx:
        out = forecast_metric(ctx, ForecastInput(dataset_id=DS, metric="revenue", horizon=3))
    assert out.selected_model == "drift"
    assert [p.label for p in out.forecast] == ["2025-01", "2025-02", "2025-03"]
    assert [p.value for p in out.forecast] == pytest.approx([340.0, 350.0, 360.0], abs=1e-6)
    assert out.forecast_total == pytest.approx(1050.0, abs=1e-6)
    assert out.prior_equivalent_total == 960.0  # 310 + 320 + 330
    assert out.change_vs_prior_pct == pytest.approx(100 * 90 / 960, abs=1e-3)
    assert out.skill_vs_naive_pct == pytest.approx(100.0, abs=1e-3)
    # A perfect backtest gives a zero-width interval.
    assert out.forecast[0].lower_95 == pytest.approx(out.forecast[0].upper_95, abs=1e-6)

    table = {row.model: row for row in out.backtests}
    assert list(table) == MODEL_NAMES
    assert table["drift"].mae == pytest.approx(0.0, abs=1e-6)
    assert table["naive"].mae == pytest.approx(20.0, abs=1e-6)  # errors of 10, 20, 30
    assert table["naive"].rmse == pytest.approx(np.sqrt((100 + 400 + 900) / 3), abs=1e-4)
    assert all(row.n_folds == table["naive"].n_folds for row in out.backtests if row.status == "ok")


def test_seasonal_series_prefers_a_seasonal_model_and_beats_naive(tmp_path: Path) -> None:
    values = [
        (1000.0 + 8.0 * i) * (1.0 + 0.3 * np.sin(2 * np.pi * (i % 12) / 12)) for i in range(48)
    ]
    with analysis_context(_monthly(values), tmp_path) as ctx:
        out = forecast_metric(ctx, ForecastInput(dataset_id=DS, metric="revenue", horizon=6))
    assert out.selected_model in {"seasonal_naive", "seasonal_growth", "holt_winters"}
    assert out.skill_vs_naive_pct is not None
    assert out.skill_vs_naive_pct > 60
    truth = [
        (1000.0 + 8.0 * i) * (1.0 + 0.3 * np.sin(2 * np.pi * (i % 12) / 12)) for i in range(48, 54)
    ]
    mape = np.mean([abs(p.value - t) / t for p, t in zip(out.forecast, truth, strict=True)])
    assert mape < 0.05
    for point in out.forecast:
        assert point.lower_95 <= point.lower_80 <= point.value <= point.upper_80 <= point.upper_95
    widths = [p.upper_95 - p.lower_95 for p in out.forecast]
    assert widths == sorted(widths)  # uncertainty never shrinks with the horizon
    assert out.year_ago_equivalent_total == pytest.approx(sum(values[36:42]), abs=1e-3)


def test_short_history_excludes_seasonal_models_and_says_so(tmp_path: Path) -> None:
    with analysis_context(_monthly([100.0 + 3 * i for i in range(14)]), tmp_path) as ctx:
        out = forecast_metric(ctx, ForecastInput(dataset_id=DS, metric="revenue", horizon=2))
    table = {row.model: row for row in out.backtests}
    assert table["holt_winters"].status == "skipped"
    assert "Needs" in (table["holt_winters"].reason or "")
    assert out.selected_model not in {"holt_winters", "seasonal_growth"}
    assert any("Less than two years" in n for n in out.notes)


def test_partial_last_period_is_excluded_from_history(tmp_path: Path) -> None:
    frame = _monthly([100.0 + 10 * i for i in range(12)])
    frame.loc[len(frame)] = [pd.Timestamp("2024-01-10"), 5.0]  # ten days of January
    with analysis_context(frame, tmp_path) as ctx:
        out = forecast_metric(ctx, ForecastInput(dataset_id=DS, metric="revenue", horizon=2))
    assert out.excluded_partial_period == "2024-01"
    assert out.n_history == 12
    assert out.forecast[0].label == "2024-01"


def test_forecast_guards(tmp_path: Path) -> None:
    with (
        analysis_context(_monthly([1.0, 2.0, 3.0, 4.0, 5.0]), tmp_path, "short") as ctx,
        pytest.raises(AnalyticsError) as excinfo,
    ):
        forecast_metric(ctx, ForecastInput(dataset_id=DS, metric="revenue"))
    assert excinfo.value.code is ToolErrorCode.INSUFFICIENT_DATA

    with analysis_context(_monthly([100.0 + i for i in range(24)]), tmp_path, "ok") as ctx:
        with pytest.raises(AnalyticsError) as excinfo:
            forecast_metric(ctx, ForecastInput(dataset_id=DS, metric="revenue", model="lstm"))
        assert excinfo.value.code is ToolErrorCode.INVALID_INPUT
        assert "naive" in excinfo.value.details["available_models"]
        forced = forecast_metric(
            ctx, ForecastInput(dataset_id=DS, metric="revenue", model="naive", horizon=2)
        )
        assert forced.selected_model == "naive"
        assert [p.value for p in forced.forecast] == [123.0, 123.0]
        assert "requested explicitly" in forced.selection_reason


# --------------------------------------------------------------------------- elasticity


def _panel(beta: float, *, weeks: int = 41, vary_price: bool = True) -> pd.DataFrame:
    """Noise-free panel: log(q) = product effect + week effect + beta * log(price)."""
    rows = []
    mondays = pd.date_range("2025-01-06", periods=weeks, freq="W-MON")
    for p, (name, base_price, level) in enumerate(
        [("A", 10.0, 6.0), ("B", 25.0, 5.0), ("C", 60.0, 4.0)]
    ):
        for t, monday in enumerate(mondays):
            factor = 1.0 + 0.1 * (((t + 2 * p) % 5) - 2) / 2 if vary_price else 1.0
            price = base_price * factor
            week_effect = 0.2 * np.sin(t / 3.0)
            quantity = float(np.exp(level + week_effect + beta * np.log(price / base_price)))
            rows.append({"date": monday, "product": name, "units": quantity, "price": price})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("beta", [-1.5, -0.4])
def test_elasticity_recovers_the_true_coefficient_exactly(tmp_path: Path, beta: float) -> None:
    with analysis_context(_panel(beta), tmp_path) as ctx:
        out = calculate_elasticity(ctx, ElasticityInput(dataset_id=DS))
    assert out.elasticity == pytest.approx(beta, abs=1e-4)
    assert out.ci_low <= beta <= out.ci_high or out.std_error < 1e-6
    assert out.p_value < 0.001
    assert out.interpretation == ("elastic" if beta < -1 else "inelastic")
    assert out.n_entities == 3
    assert out.n_obs == 3 * 40  # the last week is cut off by the end of the data
    assert "fixed effects" in out.specification
    assert "not a proven causal effect" in out.causal_warning
    assert out.entity_column == "product"


def test_fixed_effects_prevent_cross_product_price_differences_from_biasing_the_estimate(
    tmp_path: Path,
) -> None:
    # Expensive products sell fewer units here regardless of price changes. A naive pooled
    # regression would read that as strong elasticity; the fixed-effects estimate must not.
    with analysis_context(_panel(-0.4), tmp_path) as ctx:
        out = calculate_elasticity(ctx, ElasticityInput(dataset_id=DS))
    frame = _panel(-0.4)
    naive = np.polyfit(np.log(frame["price"]), np.log(frame["units"]), 1)[0]
    assert naive < -1.0
    assert out.elasticity == pytest.approx(-0.4, abs=1e-4)


def test_elasticity_refuses_without_price_variation_or_columns(tmp_path: Path) -> None:
    with (
        analysis_context(_panel(-1.0, vary_price=False), tmp_path, "flat") as ctx,
        pytest.raises(AnalyticsError) as excinfo,
    ):
        calculate_elasticity(ctx, ElasticityInput(dataset_id=DS))
    assert excinfo.value.code is ToolErrorCode.INSUFFICIENT_DATA
    assert "barely change" in excinfo.value.message

    with (
        analysis_context(tiny_sales(), tmp_path, "tiny") as ctx,
        pytest.raises(AnalyticsError) as excinfo,
    ):
        calculate_elasticity(ctx, ElasticityInput(dataset_id=DS))
    assert excinfo.value.code is ToolErrorCode.INSUFFICIENT_DATA

    no_units = pd.DataFrame(
        {"date": pd.date_range("2026-01-01", periods=5), "revenue": [1.0, 2.0, 3.0, 4.0, 5.0]}
    )
    with (
        analysis_context(no_units, tmp_path, "nounits") as ctx,
        pytest.raises(AnalyticsError) as excinfo,
    ):
        calculate_elasticity(ctx, ElasticityInput(dataset_id=DS))
    assert "no units/quantity column" in excinfo.value.message


def test_per_entity_elasticities_are_listed_most_sensitive_first(tmp_path: Path) -> None:
    frames = []
    for name, beta in [("Elastic", -2.0), ("Inelastic", -0.3)]:
        part = _panel(beta, weeks=61)
        part = part.loc[part["product"] == "A"].assign(product=name)
        frames.append(part)
    with analysis_context(pd.concat(frames, ignore_index=True), tmp_path) as ctx:
        out = calculate_elasticity(ctx, ElasticityInput(dataset_id=DS))
    # Both products change price on the same weeks, so week effects would absorb all price
    # variation. The pooled model must notice and say what it did instead.
    assert any("move together" in n for n in out.notes)
    assert "linear trend" in out.specification
    # With two different true elasticities and only a trend control there is no single right
    # pooled value; it must at least lie between the two.
    assert -2.0 < out.elasticity < -0.3
    assert [e.entity for e in out.by_entity] == ["Elastic", "Inelastic"]
    assert out.by_entity[0].elasticity < out.by_entity[1].elasticity
    assert out.by_entity[0].distinct_prices == 5


# --------------------------------------------------------------------------- regression


def _regression_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    group = np.where(np.arange(n) % 2 == 0, "control", "treated")
    y = 3.0 + 2.0 * x1 - 1.0 * x2 + 5.0 * (group == "treated")
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "noise": rng.normal(size=n), "arm": group})


def test_regression_recovers_exact_coefficients(tmp_path: Path) -> None:
    with analysis_context(_regression_frame(), tmp_path) as ctx:
        out = run_regression(
            ctx, RegressionInput(dataset_id=DS, target="y", features=["x1", "x2", "arm"])
        )
    coefficients = {c.term: c for c in out.coefficients}
    assert coefficients["intercept"].estimate == pytest.approx(3.0, abs=1e-6)
    assert coefficients["x1"].estimate == pytest.approx(2.0, abs=1e-6)
    assert coefficients["x2"].estimate == pytest.approx(-1.0, abs=1e-6)
    assert coefficients["arm=treated"].estimate == pytest.approx(5.0, abs=1e-6)
    assert out.r_squared == pytest.approx(1.0, abs=1e-9)
    assert out.n_obs == 200
    assert any("baseline category 'control'" in n for n in out.notes)
    assert "not causal" in out.causal_warning


def test_regression_reports_an_irrelevant_feature_as_not_significant(tmp_path: Path) -> None:
    frame = _regression_frame()
    frame["y"] = frame["y"] + np.random.default_rng(1).normal(scale=0.5, size=len(frame))
    with analysis_context(frame, tmp_path) as ctx:
        out = run_regression(
            ctx, RegressionInput(dataset_id=DS, target="y", features=["x1", "noise"])
        )
    coefficients = {c.term: c for c in out.coefficients}
    assert coefficients["x1"].significant is True
    assert coefficients["noise"].significant is False


def test_regression_guards(tmp_path: Path) -> None:
    frame = _regression_frame().assign(x1_copy=lambda f: f["x1"] * 2.0)
    with analysis_context(frame, tmp_path) as ctx:
        cases = [
            (RegressionInput(dataset_id=DS, target="y", features=["x1", "x1_copy"]), ToolErrorCode.INVALID_INPUT),
            (RegressionInput(dataset_id=DS, target="y", features=["y"]), ToolErrorCode.INVALID_INPUT),
            (RegressionInput(dataset_id=DS, target="arm", features=["x1"]), ToolErrorCode.INVALID_INPUT),
            (RegressionInput(dataset_id=DS, target="y", features=["nope"]), ToolErrorCode.MISSING_COLUMN),
        ]  # fmt: skip
        for args, code in cases:
            with pytest.raises(AnalyticsError) as excinfo:
                run_regression(ctx, args)
            assert excinfo.value.code is code, args
    with (
        analysis_context(frame.head(10), tmp_path, "small") as ctx,
        pytest.raises(AnalyticsError) as excinfo,
    ):
        run_regression(ctx, RegressionInput(dataset_id=DS, target="y", features=["x1"]))
    assert excinfo.value.code is ToolErrorCode.INSUFFICIENT_DATA
