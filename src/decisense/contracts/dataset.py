"""Dataset contracts: what the system knows about an uploaded table.

A dataset is immutable once ingested. Its `content_hash` is its version: any
analysis records the hash it ran against, which makes results reproducible.
"""

from __future__ import annotations

import calendar
from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

PROFILE_VERSION = "1.0"


def _month_end(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


class ColumnKind(StrEnum):
    """Physical kind of a column after type inference."""

    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    DATETIME = "datetime"
    BOOLEAN = "boolean"
    TEXT = "text"


class ColumnRole(StrEnum):
    """Analytical role a column can play. Inferred, never assumed silently."""

    MEASURE = "measure"  # numeric quantity that is meaningful to aggregate
    DIMENSION = "dimension"  # low/medium-cardinality attribute to group by
    DATE = "date"  # time axis
    IDENTIFIER = "identifier"  # entity key (customer_id, order_id, ...)
    OTHER = "other"  # free text / unusable for analysis


class NumericStats(BaseModel):
    min: float
    max: float
    mean: float
    median: float
    std: float
    p25: float
    p75: float
    sum: float
    zero_count: int
    negative_count: int


class CategoryCount(BaseModel):
    value: str
    count: int
    share: float = Field(description="Fraction of non-null rows, 0..1")


class ColumnProfile(BaseModel):
    name: str = Field(description="Normalized, SQL-safe column name used everywhere internally")
    original_name: str = Field(description="Header exactly as it appeared in the uploaded file")
    kind: ColumnKind
    role: ColumnRole
    dtype: str = Field(description="Storage type, e.g. DOUBLE, BIGINT, VARCHAR, TIMESTAMP")
    non_null_count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    numeric: NumericStats | None = None
    top_values: list[CategoryCount] = Field(default_factory=list)
    date_min: datetime | None = None
    date_max: datetime | None = None


class Transformation(BaseModel):
    """A recorded change between the uploaded file and the stored table.

    User data is never modified silently: every rename or type coercion that
    ingestion performs is listed here and shown in the UI.
    """

    step: Literal[
        "rename_column",
        "parse_dates",
        "coerce_numeric",
        "drop_empty_column",
        "drop_empty_rows",
        "trim_whitespace",
        "file_note",
    ]
    column: str | None = None
    detail: str


class MetricKind(StrEnum):
    SUM = "sum"
    MEAN = "mean"
    COUNT_ROWS = "count_rows"
    COUNT_DISTINCT = "count_distinct"
    RATIO = "ratio"  # SUM(a) / SUM(b)
    DIFFERENCE = "difference"  # SUM(a) - SUM(b)
    MARGIN = "margin"  # (SUM(a) - SUM(b)) / SUM(a)


class MetricUnit(StrEnum):
    CURRENCY = "currency"
    COUNT = "count"
    RATIO = "ratio"
    PERCENT = "percent"
    NUMBER = "number"


class MetricDefinition(BaseModel):
    """A metric the dataset can actually support.

    The catalog is derived deterministically from the columns present. Tools
    accept metric *names* from this catalog and nothing else, so neither a user
    nor an LLM can inject an arbitrary expression — and a metric whose columns
    are missing (e.g. profit without a cost column) simply does not exist.
    """

    name: str
    label: str
    kind: MetricKind
    expression: str = Field(
        description="DuckDB aggregate expression built from validated column names"
    )
    columns: list[str]
    unit: MetricUnit
    additive: bool = Field(
        description="True if the metric can be summed across groups (needed for contribution analysis)"
    )
    higher_is_better: bool = True
    description: str
    aliases: list[str] = Field(
        default_factory=list, description="Words a user might use for this metric"
    )


class DateRange(BaseModel):
    column: str
    start: datetime
    end: datetime
    distinct_days: int
    inferred_grain: Literal["day", "week", "month", "quarter", "year", "irregular"]


class DatasetProfile(BaseModel):
    profile_version: str = PROFILE_VERSION
    row_count: int
    column_count: int
    duplicate_row_count: int
    columns: list[ColumnProfile]
    primary_date_column: str | None = None
    date_range: DateRange | None = None
    measures: list[str] = Field(default_factory=list)
    dimensions: list[str] = Field(default_factory=list)
    identifiers: list[str] = Field(default_factory=list)
    potential_targets: list[str] = Field(default_factory=list)
    metrics: list[MetricDefinition] = Field(default_factory=list)
    semantic: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Business meaning -> column, e.g. {'revenue': 'net_sales', 'units': 'qty', "
            "'price': 'unit_price', 'customer': 'customer_id', 'product': 'product_name'}"
        ),
    )
    warnings: list[str] = Field(default_factory=list)

    def column(self, name: str) -> ColumnProfile | None:
        return next((c for c in self.columns if c.name == name), None)

    def metric(self, name: str) -> MetricDefinition | None:
        return next((m for m in self.metrics if m.name == name), None)

    def date_coverage(self) -> tuple[date, date] | None:
        """First and last day the data covers, or None when there is no date column.

        A table with one row per month, stamped on some day of that month, covers the whole
        month: its last period is complete even though the last stamp is not the month's last
        day. The same holds for quarterly and yearly tables. Daily, weekly and irregular data
        is taken as covering exactly first..last (a weekly stamp may mark the start or the end
        of its week, so nothing is assumed).
        """
        if self.date_range is None:
            return None
        first, last = self.date_range.start.date(), self.date_range.end.date()
        grain = self.date_range.inferred_grain
        if grain == "month":
            return date(first.year, first.month, 1), _month_end(last.year, last.month)
        if grain == "quarter":
            start_month = 3 * ((first.month - 1) // 3) + 1
            end_month = 3 * ((last.month - 1) // 3) + 3
            return date(first.year, start_month, 1), _month_end(last.year, end_month)
        if grain == "year":
            return date(first.year, 1, 1), date(last.year, 12, 31)
        return first, last

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


class DatasetMeta(BaseModel):
    id: str
    name: str
    filename: str
    file_type: Literal["csv", "xlsx"]
    size_bytes: int
    content_hash: str = Field(
        description="SHA-256 of the uploaded bytes; acts as the dataset version"
    )
    is_synthetic: bool = False
    owner: str = "anonymous"
    created_at: datetime
    transformations: list[Transformation] = Field(default_factory=list)
    profile: DatasetProfile
