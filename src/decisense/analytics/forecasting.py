"""Forecasting as a model-selection workflow.

No model is used because it is sophisticated. Every candidate is backtested
with a rolling origin on the same folds; the simplest model within 5% of the
best error is selected; and the full backtest table is returned with the
forecast so the choice can be inspected.

Prediction intervals come from the selected model's own backtest errors at
each step ahead, not from a distributional assumption about the model.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

from decisense.analytics.context import AnalysisContext, num, pct_change, req
from decisense.analytics.errors import insufficient_data, invalid_input
from decisense.analytics.periods import bucket_label, next_bucket
from decisense.analytics.timeseries import metric_series
from decisense.contracts.tools import (
    ForecastInput,
    ForecastOutput,
    ForecastPoint,
    ModelBacktest,
)

MIN_HISTORY = 8
MAX_FOLDS = 6
PARSIMONY_TOLERANCE = 1.05
SEASON_LENGTH = {"week": 52, "month": 12, "quarter": 4}
Z80, Z95 = 1.2816, 1.96

Predictor = Callable[[np.ndarray, int, int], np.ndarray]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    complexity: int  # lower is simpler; used to break near-ties
    min_train: Callable[[int], int]  # season length -> observations needed
    predict: Predictor  # (history, horizon, season length) -> forecasts


def _naive(y: np.ndarray, h: int, _m: int) -> np.ndarray:
    return np.full(h, y[-1])


def _moving_average(y: np.ndarray, h: int, _m: int) -> np.ndarray:
    return np.full(h, y[-3:].mean())


def _drift(y: np.ndarray, h: int, _m: int) -> np.ndarray:
    slope = (y[-1] - y[0]) / (len(y) - 1)
    return np.asarray(y[-1] + slope * np.arange(1, h + 1), dtype=float)


def _seasonal_naive(y: np.ndarray, h: int, m: int) -> np.ndarray:
    return np.array([y[len(y) - m + (k % m)] for k in range(h)])


def _seasonal_growth(y: np.ndarray, h: int, m: int) -> np.ndarray:
    """Same period last year, scaled by the latest year-over-year growth."""
    previous = y[-2 * m : -m].sum()
    growth = y[-m:].sum() / previous if previous > 0 else 1.0
    return _seasonal_naive(y, h, m) * growth


def _ses(y: np.ndarray, h: int, _m: int) -> np.ndarray:
    fit = SimpleExpSmoothing(y, initialization_method="estimated").fit()
    return np.asarray(fit.forecast(h))


def _holt(y: np.ndarray, h: int, _m: int) -> np.ndarray:
    fit = ExponentialSmoothing(
        y, trend="add", damped_trend=True, initialization_method="estimated"
    ).fit()
    return np.asarray(fit.forecast(h))


def _holt_winters(y: np.ndarray, h: int, m: int) -> np.ndarray:
    fit = ExponentialSmoothing(
        y, trend="add", seasonal="add", seasonal_periods=m, initialization_method="estimated"
    ).fit()
    return np.asarray(fit.forecast(h))


MODELS: list[ModelSpec] = [
    ModelSpec("naive", "Last observed value", 0, lambda m: 2, _naive),
    ModelSpec("moving_average", "Mean of the last 3 periods", 1, lambda m: 3, _moving_average),
    ModelSpec("seasonal_naive", "Value from the same period one year earlier", 1, lambda m: m, _seasonal_naive),
    ModelSpec("drift", "Last value plus the average historical change", 2, lambda m: 3, _drift),
    ModelSpec("seasonal_growth", "Same period last year scaled by year-over-year growth", 2, lambda m: 2 * m, _seasonal_growth),
    ModelSpec("exponential_smoothing", "Simple exponential smoothing (level only)", 3, lambda m: 6, _ses),
    ModelSpec("holt", "Exponential smoothing with a damped trend", 4, lambda m: 8, _holt),
    ModelSpec("holt_winters", "Exponential smoothing with trend and yearly seasonality", 5, lambda m: 2 * m + 2, _holt_winters),
]  # fmt: skip
MODEL_NAMES = [m.name for m in MODELS]


def _safe_predict(model: ModelSpec, y: np.ndarray, h: int, m: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        forecast = model.predict(y, h, m)
    if not np.all(np.isfinite(forecast)):
        raise ValueError("model produced non-finite values")
    return forecast


def _backtest(
    y: np.ndarray, models: list[ModelSpec], h: int, m: int
) -> tuple[list[ModelBacktest], dict[str, np.ndarray]]:
    """Rolling-origin evaluation. Returns the table and each model's error matrix (folds x h)."""
    n = len(y)
    feasible = [mod for mod in models if mod.min_train(m) <= n - h]
    table: list[ModelBacktest] = []
    errors: dict[str, np.ndarray] = {}
    if not feasible:
        return [
            ModelBacktest(
                model=mod.name, description=mod.description, mae=None, rmse=None, smape=None,
                n_folds=0, status="skipped",
                reason=f"Needs {mod.min_train(m) + h} periods; {n} available.",
            )
            for mod in models
        ], errors  # fmt: skip

    # Every model is scored on the same folds, so the comparison is fair.
    first_origin = max(max(mod.min_train(m) for mod in feasible), 4)
    origins = list(range(first_origin, n - h + 1))[-MAX_FOLDS:]

    for mod in models:
        if mod not in feasible:
            table.append(
                ModelBacktest(
                    model=mod.name, description=mod.description, mae=None, rmse=None, smape=None,
                    n_folds=0, status="skipped",
                    reason=f"Needs {mod.min_train(m) + h} periods; {n} available.",
                )
            )  # fmt: skip
            continue
        try:
            folds = np.array(
                [
                    _safe_predict(mod, y[:origin], h, m) - y[origin : origin + h]
                    for origin in origins
                ]
            )
        except Exception as exc:
            table.append(
                ModelBacktest(
                    model=mod.name, description=mod.description, mae=None, rmse=None, smape=None,
                    n_folds=0, status="failed", reason=f"{type(exc).__name__}: {str(exc)[:120]}",
                )
            )  # fmt: skip
            continue
        actuals = np.array([y[origin : origin + h] for origin in origins])
        predictions = folds + actuals
        denominator = np.abs(actuals) + np.abs(predictions)
        smape = np.where(denominator > 0, 2.0 * np.abs(folds) / denominator, 0.0)
        errors[mod.name] = folds
        table.append(
            ModelBacktest(
                model=mod.name,
                description=mod.description,
                mae=num(np.abs(folds).mean()),
                rmse=num(np.sqrt((folds**2).mean())),
                smape=num(100.0 * smape.mean()),
                n_folds=len(origins),
                status="ok",
            )
        )
    return table, errors


def _select(table: list[ModelBacktest], requested: str) -> tuple[str, str]:
    scored = [row for row in table if row.status == "ok" and row.mae is not None]
    if requested != "auto":
        row = next(r for r in table if r.model == requested)
        if row.status == "ok":
            return requested, f"'{requested}' was requested explicitly."
        raise insufficient_data(f"The requested model '{requested}' cannot be used: {row.reason}")
    if not scored:
        raise insufficient_data("There is not enough history to backtest any forecasting model.")
    complexity = {m.name: m.complexity for m in MODELS}
    best = min(scored, key=lambda r: (r.mae, complexity[r.model]))
    assert best.mae is not None
    close = [r for r in scored if r.mae is not None and r.mae <= best.mae * PARSIMONY_TOLERANCE]
    chosen = min(close, key=lambda r: (complexity[r.model], r.mae))
    if chosen.model == best.model:
        reason = f"Lowest backtest MAE ({best.mae:,.2f}) of {len(scored)} models evaluated."
    else:
        reason = (
            f"MAE {chosen.mae:,.2f} is within 5% of the best ({best.model}, {best.mae:,.2f}) "
            "and the model is simpler."
        )
    return chosen.model, reason


def forecast_metric(ctx: AnalysisContext, args: ForecastInput) -> ForecastOutput:
    if args.model != "auto" and args.model not in MODEL_NAMES:
        raise invalid_input(
            f"Unknown forecasting model '{args.model}'.", available_models=["auto", *MODEL_NAMES]
        )
    series = metric_series(ctx, args.metric, args.grain, filters=args.filters)
    metric = series.metric
    notes: list[str] = []
    history = series.complete()
    excluded = None
    if series.last_period_partial:
        excluded = series.points[-1].label
        notes.append(
            f"{excluded} is incomplete and was excluded from the history; "
            "the forecast therefore starts with that period."
        )
    if any(p.value is None for p in history):
        raise insufficient_data(
            f"'{metric.name}' has periods with no value, so it cannot be forecast reliably."
        )
    y = np.array([p.value for p in history], dtype=float)
    n = len(y)
    if n < MIN_HISTORY:
        raise insufficient_data(
            f"Forecasting needs at least {MIN_HISTORY} complete {args.grain}s; {n} are available.",
            periods_available=n,
        )

    m = SEASON_LENGTH[args.grain]
    backtest_horizon = max(1, min(args.horizon, 6, n // 6))
    if backtest_horizon < args.horizon:
        notes.append(
            f"Models were backtested {backtest_horizon} step(s) ahead; the forecast extends to "
            f"{args.horizon}, where errors are likely to be larger than the backtest suggests."
        )
    table, errors = _backtest(y, MODELS, backtest_horizon, m)
    selected, reason = _select(table, args.model)
    spec = next(mod for mod in MODELS if mod.name == selected)
    if n < 2 * m:
        notes.append(
            "Less than two years of history: yearly seasonality cannot be estimated, "
            "so seasonal models were not candidates."
        )

    point = _safe_predict(spec, y, args.horizon, m)

    # Interval width per step from the selected model's backtest errors.
    fold_errors = errors[selected]
    step_rmse = np.sqrt((fold_errors**2).mean(axis=0))
    pooled = float(np.sqrt((fold_errors**2).mean()))
    if fold_errors.shape[0] >= 3:
        sd = [
            float(step_rmse[k]) if k < backtest_horizon
            else float(step_rmse[-1]) * np.sqrt((k + 1) / backtest_horizon)
            for k in range(args.horizon)
        ]  # fmt: skip
        interval_method = (
            f"Empirical: RMSE of the selected model's backtest errors at each step ahead "
            f"({fold_errors.shape[0]} folds), scaled by a normal quantile."
        )
    else:
        sd = [pooled * float(np.sqrt(k + 1)) for k in range(args.horizon)]
        interval_method = (
            "Approximate: pooled backtest RMSE growing with the square root of the horizon "
            f"(only {fold_errors.shape[0]} backtest fold(s) were possible)."
        )
        notes.append("Few backtest folds were possible; treat the intervals as rough.")
    sd = list(np.maximum.accumulate(sd))
    non_negative = bool((y >= 0).all())

    def clip(value: float) -> float:
        return max(value, 0.0) if non_negative else value

    forecast: list[ForecastPoint] = []
    cursor = next_bucket(history[-1].period_start, args.grain)
    for k in range(args.horizon):
        value = float(point[k])
        forecast.append(
            ForecastPoint(
                period_start=cursor,
                label=bucket_label(cursor, args.grain),
                value=req(clip(value)),
                lower_80=req(clip(value - Z80 * sd[k])),
                upper_80=req(value + Z80 * sd[k]),
                lower_95=req(clip(value - Z95 * sd[k])),
                upper_95=req(value + Z95 * sd[k]),
            )
        )
        cursor = next_bucket(cursor, args.grain)

    def aggregate(values: np.ndarray) -> float:
        return float(values.sum()) if metric.additive else float(values.mean())

    forecast_total = req(aggregate(np.array([p.value for p in forecast])))
    prior_total = req(aggregate(y[-args.horizon :])) if n >= args.horizon else None
    year_ago_total = None
    if n >= m:
        # The same calendar periods one year before the forecast window.
        start = n - m
        window = y[start : start + args.horizon]
        if len(window) == args.horizon:
            year_ago_total = req(aggregate(window))
    # How the most recent periods compare with a year earlier: the forecast should be read
    # against this, because a model can lag a recent change in level.
    recent_yoy = None
    if n >= m + args.horizon:
        recent_yoy = pct_change(
            aggregate(y[-args.horizon :]), aggregate(y[-args.horizon - m : n - m])
        )
    if not metric.additive:
        notes.append("This metric is a ratio: totals are averages over the periods, not sums.")

    naive_row = next(r for r in table if r.model == "naive")
    selected_row = next(r for r in table if r.model == selected)
    skill = None
    if naive_row.mae and selected_row.mae is not None:
        skill = num(100.0 * (1.0 - selected_row.mae / naive_row.mae))

    return ForecastOutput(
        metric=metric.name,
        label=metric.label,
        unit=metric.unit.value,
        grain=args.grain,
        horizon=args.horizon,
        history=history,
        n_history=n,
        excluded_partial_period=excluded,
        selected_model=selected,
        selection_reason=reason,
        backtests=table,
        backtest_horizon=backtest_horizon,
        forecast=forecast,
        forecast_total=forecast_total,
        total_is_average=not metric.additive,
        prior_equivalent_total=prior_total,
        change_vs_prior_pct=pct_change(forecast_total, prior_total),
        year_ago_equivalent_total=year_ago_total,
        change_vs_year_ago_pct=pct_change(forecast_total, year_ago_total),
        recent_change_vs_year_ago_pct=recent_yoy,
        skill_vs_naive_pct=skill,
        interval_method=interval_method,
        notes=notes,
    )
