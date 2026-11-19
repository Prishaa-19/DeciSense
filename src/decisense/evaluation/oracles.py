"""Ground truth for the numeric checks, computed with plain pandas.

Nothing here imports the analytics engine or DuckDB. If the engine and these
functions agree, it is because both are right, not because they share code.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from decisense.evaluation.synthetic import PlantedTruth

Oracle = Callable[[pd.DataFrame], float]


def _between(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return frame.loc[(frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= pd.Timestamp(end))]


def _revenue(frame: pd.DataFrame, start: str, end: str) -> float:
    return float(_between(frame, start, end)["revenue"].sum())


def _pct(current: float, previous: float) -> float:
    return 100.0 * (current - previous) / abs(previous)


def _top_decile_share(frame: pd.DataFrame) -> float:
    spend = frame.groupby("customer_id")["revenue"].sum().sort_values(ascending=False)
    top = max(1, round(len(spend) / 10))
    return float(spend.iloc[:top].sum() / spend.sum())


RETAIL: dict[str, Oracle] = {
    "row_count": lambda f: float(len(f)),
    "revenue_2025": lambda f: _revenue(f, "2025-01-01", "2025-12-31"),
    "units_2026_03": lambda f: float(_between(f, "2026-03-01", "2026-03-31")["units"].sum()),
    "customers_total": lambda f: float(f["customer_id"].nunique()),
    "gross_margin_2025": lambda f: (
        lambda y: 100.0 * (y["revenue"].sum() - y["cost"].sum()) / y["revenue"].sum()
    )(_between(f, "2025-01-01", "2025-12-31")),
    "revenue_2026_q3": lambda f: _revenue(f, "2026-07-01", "2026-09-30"),
    "revenue_2026_09": lambda f: _revenue(f, "2026-09-01", "2026-09-30"),
    "q3_vs_q2_pct": lambda f: _pct(
        _revenue(f, "2026-07-01", "2026-09-30"), _revenue(f, "2026-04-01", "2026-06-30")
    ),
    "revenue_2025_vs_2024_pct": lambda f: _pct(
        _revenue(f, "2025-01-01", "2025-12-31"), _revenue(f, "2024-01-01", "2024-12-31")
    ),
    "electronics_change_q3_q2": lambda f: (
        lambda e: _revenue(e, "2026-07-01", "2026-09-30") - _revenue(e, "2026-04-01", "2026-06-30")
    )(f.loc[f["category"] == "Electronics"]),
    "west_q3_vs_q2_pct": lambda f: (
        lambda w: _pct(
            _revenue(w, "2026-07-01", "2026-09-30"), _revenue(w, "2026-04-01", "2026-06-30")
        )
    )(f.loc[f["region"] == "West"]),
    "top_decile_revenue_share": _top_decile_share,
}

MINIMAL: dict[str, Oracle] = {
    "minimal_sales_last_month": lambda f: float(
        f.loc[f["month"] == f["month"].max(), "sales"].sum()
    ),
}


def planted(truth: PlantedTruth) -> dict[str, float]:
    """Values known from the generator rather than computed from the data."""
    elasticities = list(truth.elasticities.values())
    return {"planted_mean_elasticity": sum(elasticities) / len(elasticities)}
