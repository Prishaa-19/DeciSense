"""Synthetic retail data with planted, known effects.

Everything here is invented. No real company, product line or customer is
represented. The generator exists so that the evaluation knows the right
answer in advance: the effects listed in `PlantedTruth` are put into the data
on purpose, and the tests check that the analytics find them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

# (product_id, name, category, base_price, unit_cost_ratio, base_lines_per_day, true_elasticity)
_PRODUCTS: list[tuple[str, str, str, float, float, float, float]] = [
    ("P-101", "Wireless Earbuds", "Electronics", 79.0, 0.62, 9.0, -1.5),
    ("P-102", "Smart Speaker", "Electronics", 129.0, 0.66, 6.0, -1.3),
    ("P-103", "Tablet 10in", "Electronics", 329.0, 0.74, 3.2, -1.6),
    ("P-104", "Fitness Watch", "Electronics", 199.0, 0.68, 4.5, -1.4),
    ("P-105", "Bluetooth Headphones", "Electronics", 149.0, 0.64, 5.0, -1.2),
    ("P-201", "Air Fryer", "Home & Kitchen", 119.0, 0.58, 4.0, -1.1),
    ("P-202", "Coffee Maker", "Home & Kitchen", 89.0, 0.56, 5.0, -0.9),
    ("P-203", "Blender", "Home & Kitchen", 59.0, 0.55, 5.0, -1.0),
    ("P-204", "Cookware Set", "Home & Kitchen", 149.0, 0.6, 2.5, -0.8),
    ("P-205", "Vacuum Cleaner", "Home & Kitchen", 229.0, 0.63, 2.0, -1.0),
    ("P-301", "Running Shoes", "Apparel", 95.0, 0.48, 6.0, -1.6),
    ("P-302", "Rain Jacket", "Apparel", 110.0, 0.5, 3.0, -1.8),
    ("P-303", "Denim Jeans", "Apparel", 60.0, 0.45, 6.0, -1.5),
    ("P-304", "Cotton T-Shirt", "Apparel", 22.0, 0.4, 12.0, -1.4),
    ("P-305", "Wool Sweater", "Apparel", 75.0, 0.47, 3.5, -1.7),
    ("P-401", "Coffee Beans 1kg", "Grocery", 18.0, 0.7, 14.0, -0.5),
    ("P-402", "Olive Oil 1L", "Grocery", 14.0, 0.72, 12.0, -0.4),
    ("P-403", "Protein Bars 12pk", "Grocery", 24.0, 0.68, 10.0, -0.6),
    ("P-404", "Green Tea 100ct", "Grocery", 11.0, 0.65, 9.0, -0.3),
    ("P-405", "Pasta Variety Pack", "Grocery", 16.0, 0.7, 9.0, -0.5),
]
_REGIONS = {"North": 0.30, "South": 0.25, "East": 0.25, "West": 0.20}
_CHANNELS = {"Online": 0.55, "Retail": 0.45}
_MONTH_SEASONALITY = [0.92, 0.90, 0.97, 1.00, 1.02, 1.03, 1.00, 0.99, 1.01, 1.05, 1.18, 1.30]
_WEEKDAY = [0.95, 0.93, 0.95, 1.00, 1.08, 1.15, 1.05]  # Monday..Sunday
_VOLUME_SCALE = 0.35
_ANNUAL_GROWTH = 0.07
_PROMO_DISCOUNT = 0.15
_PROMO_WEEK_SHARE = 0.09


@dataclass(frozen=True)
class PlantedTruth:
    """Effects deliberately placed in the data."""

    start: date
    end: date
    decline_start: date = date(2026, 7, 1)
    decline_category: str = "Electronics"
    decline_category_factor: float = 0.85
    decline_region: str = "West"
    decline_region_factor: float = 0.45
    # A one-off event (think: a product going viral). Deliberately not in the holiday season:
    # a spike in late November would be indistinguishable from yearly seasonality.
    spike_week_start: date = date(2025, 5, 12)
    spike_factor: float = 2.0
    outage_week_start: date = date(2025, 3, 10)
    outage_channel: str = "Online"
    outage_factor: float = 0.25
    promo_discount: float = _PROMO_DISCOUNT
    elasticities: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SyntheticRetail:
    transactions: pd.DataFrame  # the dataset a user would upload
    holdout_monthly: pd.DataFrame  # future months, never shown to the system
    truth: PlantedTruth


def generate_retail(
    *,
    seed: int = 42,
    start: date = date(2024, 1, 1),
    end: date = date(2026, 9, 30),
    holdout_end: date = date(2026, 12, 31),
    n_customers: int = 1200,
) -> SyntheticRetail:
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, holdout_end, freq="D")
    n_days = len(days)
    truth = PlantedTruth(start=start, end=end, elasticities={p[1]: p[6] for p in _PRODUCTS})

    # --- time factors shared by all products ---------------------------------
    years_elapsed = np.arange(n_days) / 365.25
    trend = 1.0 + _ANNUAL_GROWTH * years_elapsed
    season = np.array([_MONTH_SEASONALITY[m - 1] for m in days.month])
    weekday = np.array([_WEEKDAY[d] for d in days.dayofweek])
    week_start = (days - pd.to_timedelta(days.dayofweek, unit="D")).normalize()
    spike = np.where(week_start == pd.Timestamp(truth.spike_week_start), truth.spike_factor, 1.0)
    in_outage = np.asarray(week_start == pd.Timestamp(truth.outage_week_start))
    in_decline = np.asarray(days >= pd.Timestamp(truth.decline_start))
    week_index = pd.factorize(week_start)[0]
    n_weeks = int(week_index.max()) + 1

    frames: list[pd.DataFrame] = []
    for pid, name, category, base_price, cost_ratio, base_lines, elasticity in _PRODUCTS:
        # Price path: a few permanent list-price changes, plus promotional weeks.
        list_price = np.full(n_days, base_price)
        change_days = np.sort(rng.choice(np.arange(60, n_days - 60), size=4, replace=False))
        for change_day in change_days:
            list_price[change_day:] *= 1.0 + rng.choice([-1, 1]) * rng.uniform(0.04, 0.12)
        promo_weeks = rng.random(n_weeks) < _PROMO_WEEK_SHARE
        on_promo = promo_weeks[week_index]
        price = np.round(list_price * np.where(on_promo, 1.0 - _PROMO_DISCOUNT, 1.0), 2)
        price_effect = (price / base_price) ** elasticity

        for region, region_weight in _REGIONS.items():
            for channel, channel_weight in _CHANNELS.items():
                shock = np.ones(n_days)
                if category == truth.decline_category:
                    shock = np.where(in_decline, truth.decline_category_factor, shock)
                    if region == truth.decline_region:
                        shock = np.where(in_decline, shock * truth.decline_region_factor, shock)
                if channel == truth.outage_channel:
                    shock = np.where(in_outage, shock * truth.outage_factor, shock)
                lam = (
                    base_lines * _VOLUME_SCALE * region_weight * channel_weight
                    * trend * season * weekday * spike * price_effect * shock
                )  # fmt: skip
                lines = rng.poisson(lam)
                day_idx = np.repeat(np.arange(n_days), lines)
                if day_idx.size == 0:
                    continue
                units = 1 + rng.poisson(0.5, size=day_idx.size)
                frames.append(
                    pd.DataFrame(
                        {
                            "date": days[day_idx],
                            "product_id": pid,
                            "product_name": name,
                            "category": category,
                            "region": region,
                            "channel": channel,
                            "units": units,
                            "price": price[day_idx],
                            "unit_cost": round(base_price * cost_ratio, 2),
                            "promotion": on_promo[day_idx].astype(int),
                        }
                    )
                )

    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values(["date", "product_id", "region", "channel"], kind="stable").reset_index(
        drop=True
    )
    data["revenue"] = (data["units"] * data["price"]).round(2)
    data["cost"] = (data["units"] * data["unit_cost"]).round(2)
    data = data.drop(columns=["unit_cost"])
    data["customer_id"] = _assign_customers(rng, data, n_customers, start, holdout_end)
    data.insert(1, "order_id", [f"ORD-{i:07d}" for i in range(1, len(data) + 1)])

    columns = [
        "date", "order_id", "customer_id", "product_id", "product_name", "category", "region",
        "channel", "units", "price", "revenue", "cost", "promotion",
    ]  # fmt: skip
    data = data[columns]

    cutoff = pd.Timestamp(end)
    visible = data.loc[data["date"] <= cutoff].reset_index(drop=True)
    future = data.loc[data["date"] > cutoff]
    holdout = (
        future.assign(month=future["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month", as_index=False)
        .agg(revenue=("revenue", "sum"), units=("units", "sum"))
    )
    holdout["revenue"] = holdout["revenue"].round(2)
    return SyntheticRetail(transactions=visible, holdout_monthly=holdout, truth=truth)


def _assign_customers(
    rng: np.random.Generator, data: pd.DataFrame, n_customers: int, start: date, end: date
) -> np.ndarray:
    """Give each row a customer from its region, with skewed activity and some joiners/leavers."""
    total_days = (end - start).days
    regions = list(_REGIONS)
    home = rng.choice(len(regions), size=n_customers, p=list(_REGIONS.values()))
    weight = rng.lognormal(mean=0.0, sigma=1.1, size=n_customers)
    first_day = np.zeros(n_customers, dtype=int)
    last_day = np.full(n_customers, total_days, dtype=int)
    kind = rng.random(n_customers)
    joiners = kind < 0.15
    leavers = (kind >= 0.15) & (kind < 0.30)
    first_day[joiners] = rng.integers(60, total_days - 120, size=int(joiners.sum()))
    last_day[leavers] = rng.integers(120, total_days - 60, size=int(leavers.sum()))

    row_day = (data["date"] - pd.Timestamp(start)).dt.days.to_numpy()
    row_region = data["region"].map({r: i for i, r in enumerate(regions)}).to_numpy()
    assigned = np.full(len(data), -1, dtype=int)
    for region_idx in range(len(regions)):
        members = np.flatnonzero(home == region_idx)
        always_active = members[(first_day[members] == 0) & (last_day[members] == total_days)]
        probabilities = weight[members] / weight[members].sum()
        rows = np.flatnonzero(row_region == region_idx)
        pending = rows
        for _ in range(8):
            if pending.size == 0:
                break
            picks = rng.choice(members, size=pending.size, p=probabilities)
            active = (first_day[picks] <= row_day[pending]) & (row_day[pending] <= last_day[picks])
            assigned[pending[active]] = picks[active]
            pending = pending[~active]
        if pending.size:
            assigned[pending] = rng.choice(always_active, size=pending.size)
    return np.array([f"C-{i + 1:05d}" for i in assigned])


def generate_minimal(*, seed: int = 7) -> pd.DataFrame:
    """A small table with no cost, customer or price columns.

    Used to test that the system declines to compute what the data cannot support.
    """
    rng = np.random.default_rng(seed)
    months = pd.date_range("2025-01-01", "2026-06-01", freq="MS")
    rows = []
    for month in months:
        for store in ("Downtown", "Airport", "Suburb"):
            rows.append(
                {
                    "month": month,
                    "store": store,
                    "sales": round(float(rng.normal(50_000, 4_000)), 2),
                    "footfall": int(rng.normal(9_000, 600)),
                }
            )
    return pd.DataFrame(rows)
