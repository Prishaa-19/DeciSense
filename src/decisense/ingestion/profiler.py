"""Dataset profiling: everything the UI and the planner know about a table."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from decisense.contracts.dataset import (
    CategoryCount,
    ColumnKind,
    ColumnProfile,
    ColumnRole,
    DatasetProfile,
    DateRange,
    NumericStats,
)
from decisense.ingestion.semantics import build_metric_catalog, infer_role, infer_semantics

TOP_VALUES = 10
_PREFERRED_DATE_NAMES = [
    "date", "order_date", "transaction_date", "invoice_date", "sale_date", "sales_date",
    "purchase_date", "timestamp", "datetime", "created_at", "day", "period", "month", "week",
]  # fmt: skip


def _kind(series: pd.Series) -> ColumnKind:
    if pd.api.types.is_bool_dtype(series):
        return ColumnKind.BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(series):
        return ColumnKind.DATETIME
    if pd.api.types.is_numeric_dtype(series):
        return ColumnKind.NUMERIC
    return ColumnKind.CATEGORICAL


def _dtype_label(series: pd.Series, kind: ColumnKind) -> str:
    if kind is ColumnKind.BOOLEAN:
        return "BOOLEAN"
    if kind is ColumnKind.DATETIME:
        return "TIMESTAMP"
    if kind is ColumnKind.NUMERIC:
        return "BIGINT" if pd.api.types.is_integer_dtype(series) else "DOUBLE"
    return "VARCHAR"


def _numeric_stats(values: pd.Series) -> NumericStats:
    v = values.astype("float64")
    return NumericStats(
        min=float(v.min()),
        max=float(v.max()),
        mean=float(v.mean()),
        median=float(v.median()),
        std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        p25=float(v.quantile(0.25)),
        p75=float(v.quantile(0.75)),
        sum=float(v.sum()),
        zero_count=int((v == 0).sum()),
        negative_count=int((v < 0).sum()),
    )


def _infer_grain(
    dates: pd.Series,
) -> Literal["day", "week", "month", "quarter", "year", "irregular"]:
    days = pd.Series(dates.dt.normalize().unique()).sort_values()
    if len(days) < 3:
        return "irregular"
    gap = float(days.diff().dropna().dt.days.median())
    if gap <= 1:
        return "day"
    if gap == 7:
        return "week"

    # A table is monthly (quarterly, yearly) only if it has one date stamp per calendar
    # month (quarter, year). The typical gap alone is not enough: a few scattered
    # transactions can be a month apart on average.
    def one_stamp_per(period: str) -> bool:
        return int(days.dt.to_period(period).nunique()) == len(days)

    if 28 <= gap <= 31 and one_stamp_per("M"):
        return "month"
    if 89 <= gap <= 92 and one_stamp_per("Q"):
        return "quarter"
    if 365 <= gap <= 366 and one_stamp_per("Y"):
        return "year"
    return "irregular"


def profile_table(
    frame: pd.DataFrame, original_names: dict[str, str], extra_warnings: list[str] | None = None
) -> DatasetProfile:
    row_count = len(frame)
    warnings = list(extra_warnings or [])
    columns: list[ColumnProfile] = []

    for name in frame.columns:
        series = frame[name]
        values = series.dropna()
        kind = _kind(series)
        non_null = len(values)
        unique = int(values.nunique())
        is_integer = kind is ColumnKind.NUMERIC and pd.api.types.is_integer_dtype(series)
        if kind is ColumnKind.CATEGORICAL and non_null and values.astype(str).str.len().mean() > 60:
            kind = ColumnKind.TEXT
        role = (
            ColumnRole.OTHER
            if kind is ColumnKind.TEXT
            else infer_role(
                name=name,
                kind=kind,
                unique_count=unique,
                non_null_count=non_null,
                is_integer=is_integer,
                is_binary=bool(is_integer and non_null and set(values.unique()) <= {0, 1}),
            )
        )
        profile = ColumnProfile(
            name=name,
            original_name=original_names.get(name, name),
            kind=kind,
            role=role,
            dtype=_dtype_label(series, kind),
            non_null_count=non_null,
            missing_count=row_count - non_null,
            missing_pct=round(100.0 * (row_count - non_null) / row_count, 2) if row_count else 0.0,
            unique_count=unique,
        )
        if kind is ColumnKind.NUMERIC and non_null:
            profile.numeric = _numeric_stats(values)
        if kind is ColumnKind.DATETIME and non_null:
            profile.date_min = values.min().to_pydatetime()
            profile.date_max = values.max().to_pydatetime()
        if role is ColumnRole.DIMENSION and non_null:
            counts = values.astype(str).value_counts()
            # Sort by count then value so the listing does not depend on row order.
            ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_VALUES]
            profile.top_values = [
                CategoryCount(value=str(v), count=int(c), share=round(c / non_null, 4))
                for v, c in ordered
            ]
        columns.append(profile)

        if profile.missing_pct >= 20:
            warnings.append(f"'{name}' is missing in {profile.missing_pct:.0f}% of rows.")
        if non_null and unique == 1 and row_count > 1:
            warnings.append(f"'{name}' has the same value in every row.")

    duplicate_rows = int(frame.duplicated().sum())
    if duplicate_rows:
        warnings.append(
            f"{duplicate_rows:,} row(s) are exact duplicates of another row. They are kept; "
            "check whether they are genuine repeat transactions."
        )

    date_columns = [c for c in columns if c.role is ColumnRole.DATE and c.non_null_count]
    primary_date: str | None = None
    date_range: DateRange | None = None
    if date_columns:
        by_name = {c.name: c for c in date_columns}
        primary_date = (
            next((n for n in _PREFERRED_DATE_NAMES if n in by_name), None)
            or max(
                date_columns, key=lambda c: (c.non_null_count, -list(frame.columns).index(c.name))
            ).name
        )
        dates = frame[primary_date].dropna()
        date_range = DateRange(
            column=primary_date,
            start=dates.min().to_pydatetime(),
            end=dates.max().to_pydatetime(),
            distinct_days=int(dates.dt.normalize().nunique()),
            inferred_grain=_infer_grain(dates),
        )
    else:
        warnings.append(
            "No date column was detected. Period comparisons, trends, anomaly detection and "
            "forecasting are unavailable for this dataset."
        )

    semantic = infer_semantics(columns)
    metrics = build_metric_catalog(columns, semantic)

    for meaning in ("revenue", "units"):
        col = next((c for c in columns if c.name == semantic.get(meaning)), None)
        if col and col.numeric and col.numeric.negative_count:
            warnings.append(
                f"'{col.name}' has {col.numeric.negative_count:,} negative value(s) "
                "(possibly returns or corrections). They are included in totals."
            )

    return DatasetProfile(
        row_count=row_count,
        column_count=len(columns),
        duplicate_row_count=duplicate_rows,
        columns=columns,
        primary_date_column=primary_date,
        date_range=date_range,
        measures=[c.name for c in columns if c.role is ColumnRole.MEASURE],
        dimensions=[c.name for c in columns if c.role is ColumnRole.DIMENSION],
        identifiers=[c.name for c in columns if c.role is ColumnRole.IDENTIFIER],
        potential_targets=[semantic[m] for m in ("revenue", "units", "profit") if m in semantic],
        metrics=metrics,
        semantic=semantic,
        warnings=warnings,
    )
