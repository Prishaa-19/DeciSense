"""Customer segmentation: RFM (recency, frequency, monetary) and concentration."""

from __future__ import annotations

import numpy as np
import pandas as pd

from decisense.analytics.context import AnalysisContext, req, to_date
from decisense.analytics.errors import insufficient_data
from decisense.analytics.periods import parse_period
from decisense.common.sql import quote_ident as q
from decisense.contracts.tools import CustomerSegment, SegmentCustomersInput, SegmentCustomersOutput

MIN_CUSTOMERS = 20

# (name, definition, rule) evaluated in order; first match wins.
SEGMENT_RULES: list[tuple[str, str]] = [
    ("Champions", "Bought recently, buy often, spend the most (R>=4, F>=4, M>=4)"),
    ("Loyal", "Buy often and fairly recently (R>=3, F>=4)"),
    ("New", "Bought recently but only once or twice (R>=4, F<=2)"),
    ("At risk", "Used to buy often but not recently (R<=2, F>=3)"),
    ("Lapsed", "Bought rarely and not recently (R<=2, F<=2)"),
    ("Occasional", "Everyone else: moderate recency and frequency"),
]


def _quintile(values: pd.Series, *, ascending: bool) -> pd.Series:
    """Score 1..5 by rank. Ties are broken by position, which is already deterministic."""
    ranks = values.rank(method="first", ascending=ascending)
    bins = min(5, len(values))
    scores = pd.qcut(ranks, bins, labels=False) + 1
    return scores.astype(int)


def _assign(r: int, f: int, m: int) -> str:
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if r >= 3 and f >= 4:
        return "Loyal"
    if r >= 4 and f <= 2:
        return "New"
    if r <= 2 and f >= 3:
        return "At risk"
    if r <= 2 and f <= 2:
        return "Lapsed"
    return "Occasional"


def segment_customers(ctx: AnalysisContext, args: SegmentCustomersInput) -> SegmentCustomersOutput:
    customer = args.customer_column or ctx.profile.semantic.get("customer")
    if customer is None:
        raise insufficient_data(
            "The dataset has no customer identifier column, so customers cannot be segmented."
        )
    ctx.column(customer)
    metric = ctx.additive_metric(args.metric)
    period = parse_period(args.period) if args.period else None
    notes = ctx.check_period_has_data(period) if period else []
    where, params = ctx.where(period, args.filters)
    connector = " AND " if where else " WHERE "

    rows = ctx.con.fetchall(
        f"SELECT CAST({q(customer)} AS VARCHAR) AS customer, MAX({ctx.date_expr()}) AS last_purchase, "
        f"COUNT(DISTINCT {ctx.date_expr()}) AS purchase_days, {metric.expression} AS value "
        f"FROM dataset{where}{connector}{q(customer)} IS NOT NULL GROUP BY 1 ORDER BY 1",
        params,
    )
    if len(rows) < MIN_CUSTOMERS:
        raise insufficient_data(
            f"Segmentation needs at least {MIN_CUSTOMERS} customers; {len(rows)} were found.",
            customers=len(rows),
        )

    frame = pd.DataFrame(rows, columns=["customer", "last_purchase", "frequency", "monetary"])
    frame["monetary"] = frame["monetary"].astype(float).fillna(0.0)
    as_of = max(to_date(d) for d in frame["last_purchase"])
    frame["recency"] = [(as_of - to_date(d)).days for d in frame["last_purchase"]]
    frame["r"] = _quintile(frame["recency"], ascending=False)  # most recent -> 5
    frame["f"] = _quintile(frame["frequency"], ascending=True)
    frame["m"] = _quintile(frame["monetary"], ascending=True)
    frame["segment"] = [
        _assign(int(r), int(f), int(m))
        for r, f, m in zip(frame["r"], frame["f"], frame["m"], strict=True)
    ]

    n = len(frame)
    total = float(frame["monetary"].sum())
    segments: list[CustomerSegment] = []
    for name, definition in SEGMENT_RULES:
        part = frame.loc[frame["segment"] == name]
        if part.empty:
            continue
        value = float(part["monetary"].sum())
        segments.append(
            CustomerSegment(
                segment=name,
                definition=definition,
                customer_count=len(part),
                customer_share=req(len(part) / n, 6),
                value=req(value),
                value_share=req(value / total, 6) if total else 0.0,
                avg_recency_days=req(part["recency"].mean(), 2),
                avg_frequency=req(part["frequency"].mean(), 2),
                avg_monetary=req(part["monetary"].mean(), 2),
            )
        )

    ranked = np.sort(frame["monetary"].to_numpy())[::-1]
    top_decile = max(1, round(n / 10))
    notes.append(
        "Frequency is the number of distinct days on which the customer bought. "
        "Scores are quintiles within this dataset, not absolute thresholds."
    )
    return SegmentCustomersOutput(
        customer_column=customer,
        metric=metric.name,
        as_of_date=as_of,
        customer_count=n,
        segments=segments,
        top_decile_value_share=req(float(ranked[:top_decile].sum()) / total, 6) if total else 0.0,
        top_10_customers_value_share=req(float(ranked[:10].sum()) / total, 6) if total else 0.0,
        repeat_customer_rate=req(float((frame["frequency"] >= 2).mean()), 6),
        method="RFM quintile scoring (recency, frequency, monetary) with rule-based segments",
        notes=notes,
    )
