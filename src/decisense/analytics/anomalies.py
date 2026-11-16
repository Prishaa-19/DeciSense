"""Deterministic anomaly detection on a metric time series.

An anomaly is an observation that deserves a look. It is never, by itself, an
explanation of anything.

Methods
    zscore             distance from the overall mean in standard deviations
    iqr                outside Tukey fences (Q1 - k*IQR, Q3 + k*IQR)
    rolling            relative distance from the median of the preceding window, scaled
                       by the series-wide MAD of such distances (robust; follows level changes)
    seasonal_residual  STL decomposition; robust z-score of the residual
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from statsmodels.tsa.seasonal import STL

from decisense.analytics.context import AnalysisContext, num, req
from decisense.analytics.errors import insufficient_data
from decisense.analytics.periods import parse_period
from decisense.analytics.timeseries import metric_series
from decisense.contracts.tools import (
    Anomaly,
    DetectAnomaliesInput,
    DetectAnomaliesOutput,
    TimePoint,
)

MIN_PERIODS = 8
MAD_TO_SIGMA = 1.4826
_DEFAULT_THRESHOLD = {"zscore": 3.0, "iqr": 1.5, "rolling": 3.5, "seasonal_residual": 3.5}
_ROLLING_WINDOW = {"day": 14, "week": 8, "month": 6, "quarter": 4, "year": 3}
_SEASON_LENGTH = {"day": 7, "week": 52, "month": 12, "quarter": 4}
# Full seasonal cycles needed before a seasonal decomposition is trustworthy. Weekly data has
# 52 seasonal positions, so two cycles leave one or two observations per position.
_MIN_CYCLES = {"day": 4, "week": 3, "month": 2, "quarter": 3}


def _robust_scale(values: np.ndarray, center: float) -> float:
    mad = float(np.median(np.abs(values - center)))
    # Floor the scale so a perfectly flat window does not make every wiggle "infinite".
    return max(MAD_TO_SIGMA * mad, 0.02 * abs(center), 1e-9)


def _zscore(values: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, std = float(values.mean()), float(values.std(ddof=1))
    expected = np.full_like(values, mean)
    scores = (values - mean) / std if std > 0 else np.zeros_like(values)
    return expected, scores, np.abs(scores) > threshold


def _iqr(values: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q1, median, q3 = (float(x) for x in np.percentile(values, [25, 50, 75]))
    iqr = q3 - q1
    expected = np.full_like(values, median)
    scale = iqr / 1.349 if iqr > 0 else 1e-9
    flagged = (values < q1 - k * iqr) | (values > q3 + k * iqr)
    return expected, (values - median) / scale, flagged


def _rolling(
    values: np.ndarray, threshold: float, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Relative deviation from the trailing median, scaled by how much such deviations
    normally vary across the whole series.

    The scale is estimated once from all assessable periods rather than per window: a
    handful of points gives a very noisy spread, and a noisy spread produces false alarms.
    """
    expected = np.full_like(values, np.nan)
    relative = np.zeros_like(values)
    for i in range(window, len(values)):
        center = float(np.median(values[i - window : i]))
        expected[i] = center
        relative[i] = (values[i] - center) / abs(center) if center != 0 else 0.0
    assessed = relative[window:]
    spread = MAD_TO_SIGMA * float(np.median(np.abs(assessed - np.median(assessed))))
    scale = max(spread, 0.01)  # never treat moves under ~1% as extreme
    scores = np.zeros_like(values)
    scores[window:] = assessed / scale
    return expected, scores, np.abs(scores) > threshold


def _seasonal(
    values: np.ndarray, threshold: float, season: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    result = STL(values, period=season, robust=True).fit()
    residual = np.asarray(result.resid)
    expected = np.asarray(result.trend) + np.asarray(result.seasonal)
    scale = _robust_scale(residual, float(np.median(residual)))
    scale = max(scale, 0.02 * float(np.median(np.abs(values))))
    scores = (residual - float(np.median(residual))) / scale
    return expected, scores, np.abs(scores) > threshold


def detect_anomalies(ctx: AnalysisContext, args: DetectAnomaliesInput) -> DetectAnomaliesOutput:
    period = parse_period(args.period) if args.period else None
    notes = ctx.check_period_has_data(period) if period else []
    series = metric_series(ctx, args.metric, args.grain, period=period, filters=args.filters)
    points: list[TimePoint] = [p for p in series.complete() if p.value is not None]
    if len(points) < MIN_PERIODS:
        raise insufficient_data(
            f"Anomaly detection needs at least {MIN_PERIODS} complete {args.grain}s; "
            f"only {len(points)} are available.",
            periods_available=len(points),
        )
    values = np.array([p.value for p in points], dtype=float)

    method: Literal["zscore", "iqr", "rolling", "seasonal_residual"] = args.method
    threshold = args.threshold if args.threshold is not None else _DEFAULT_THRESHOLD[method]

    if method == "seasonal_residual":
        season = _SEASON_LENGTH.get(args.grain)
        needed = _MIN_CYCLES[args.grain] * season + 1 if season else None
        if season is None or needed is None or len(values) < needed:
            notes.append(
                "Seasonal decomposition needs more history than is available"
                + (f" ({needed} {args.grain}s)" if needed else "")
                + "; the rolling method was used instead."
            )
            method = "rolling"
            threshold = args.threshold if args.threshold is not None else _DEFAULT_THRESHOLD[method]

    if method == "zscore":
        expected, scores, flagged = _zscore(values, threshold)
    elif method == "iqr":
        expected, scores, flagged = _iqr(values, threshold)
    elif method == "rolling":
        window = min(_ROLLING_WINDOW[args.grain], max(3, len(values) // 3))
        expected, scores, flagged = _rolling(values, threshold, window)
        notes.append(
            f"Each {args.grain} is compared with the median of the previous {window}; "
            f"the first {window} cannot be assessed."
        )
    else:
        expected, scores, flagged = _seasonal(values, threshold, _SEASON_LENGTH[args.grain])

    anomalies = [
        Anomaly(
            period_start=points[i].period_start,
            label=points[i].label,
            value=req(values[i]),
            expected=req(expected[i]),
            deviation=req(values[i] - expected[i]),
            deviation_pct=(
                num(100.0 * (values[i] - expected[i]) / abs(expected[i]))
                if expected[i] != 0
                else None
            ),
            score=req(scores[i], 3),
            direction="high" if values[i] > expected[i] else "low",
        )
        for i in np.flatnonzero(flagged)
    ]
    anomalies.sort(key=lambda a: (-abs(a.score), a.period_start))
    if series.last_period_partial:
        notes.append(
            f"The incomplete last {args.grain} ({series.points[-1].label}) was not assessed."
        )
    notes.append("An anomaly marks an unusual value; it does not explain what caused it.")

    return DetectAnomaliesOutput(
        metric=series.metric.name,
        label=series.metric.label,
        grain=args.grain,
        method=method,
        threshold=num(threshold) or threshold,
        n_periods=len(points),
        anomaly_count=len(anomalies),
        anomalies=anomalies,
        series=points,
        notes=notes,
    )
