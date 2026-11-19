"""Tool contracts: typed input and output for every analytics tool.

These models are the single source of truth. The tool registry, the MCP server
schemas, the planner's argument validation and the docs are all generated from
them. Every tool is deterministic: same dataset version + same input = same
output.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from decisense.contracts.dataset import ColumnProfile, DateRange, MetricDefinition

# --------------------------------------------------------------------------- #
# Shared building blocks
# --------------------------------------------------------------------------- #


class ToolInput(BaseModel):
    """Base for all tool inputs. Unknown arguments are rejected, not ignored."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str


class ToolOutput(BaseModel):
    """Base for all tool outputs."""

    notes: list[str] = Field(
        default_factory=list,
        description="Caveats produced by the calculation itself (e.g. 'only 5 periods available').",
    )


class FilterOp(StrEnum):
    EQ = "eq"
    NE = "ne"
    IN = "in"
    NOT_IN = "not_in"
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str
    op: FilterOp = FilterOp.EQ
    value: str | float | int | bool | list[str] | list[float] | list[int]


Grain = Literal["day", "week", "month", "quarter", "year"]

PERIOD_DESCRIPTION = (
    "Period label: 'YYYY' (year), 'YYYY-Qn' (quarter), 'YYYY-MM' (month), "
    "'YYYY-MM-DD' (day) or 'YYYY-MM-DD..YYYY-MM-DD' (inclusive custom range)."
)


class ResolvedPeriod(BaseModel):
    label: str
    start: date
    end: date = Field(description="Inclusive end date")


class ToolErrorCode(StrEnum):
    INVALID_INPUT = "invalid_input"
    DATASET_NOT_FOUND = "dataset_not_found"
    ACCESS_DENIED = "access_denied"
    MISSING_COLUMN = "missing_column"
    METRIC_UNAVAILABLE = "metric_unavailable"
    INSUFFICIENT_DATA = "insufficient_data"
    SQL_REJECTED = "sql_rejected"
    TIMEOUT = "timeout"
    EXECUTION_ERROR = "execution_error"
    UNKNOWN_TOOL = "unknown_tool"


class ToolError(BaseModel):
    code: ToolErrorCode
    message: str
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class Provenance(BaseModel):
    """Everything needed to re-run a calculation and get the same answer."""

    tool: str
    tool_version: str
    dataset_id: str
    dataset_version: str = Field(description="Content hash of the dataset the tool ran against")
    input: dict[str, Any]
    queries: list[str] = Field(
        default_factory=list, description="SQL actually executed against DuckDB"
    )
    executed_at: datetime
    duration_ms: float


class ToolResult(BaseModel):
    """Envelope returned by every tool call, over MCP or in-process."""

    ok: bool
    tool: str
    output: dict[str, Any] | None = None
    error: ToolError | None = None
    provenance: Provenance | None = None


# --------------------------------------------------------------------------- #
# inspect_dataset / profile_data
# --------------------------------------------------------------------------- #


class InspectDatasetInput(ToolInput):
    pass


class ColumnSummary(BaseModel):
    name: str
    kind: str
    role: str
    unique_count: int
    missing_pct: float
    example_values: list[str] = Field(
        default_factory=list, description="Top values for dimensions only"
    )


class InspectDatasetOutput(ToolOutput):
    dataset_id: str
    name: str
    row_count: int
    columns: list[ColumnSummary]
    primary_date_column: str | None
    date_range: DateRange | None
    measures: list[str]
    dimensions: list[str]
    identifiers: list[str]
    metrics: list[MetricDefinition]


class ProfileDataInput(ToolInput):
    columns: list[str] | None = Field(
        default=None, description="Restrict to these columns; default all"
    )


class ProfileDataOutput(ToolOutput):
    row_count: int
    duplicate_row_count: int
    columns: list[ColumnProfile]
    warnings: list[str]


# --------------------------------------------------------------------------- #
# run_sql
# --------------------------------------------------------------------------- #


class RunSqlInput(ToolInput):
    sql: str = Field(description="A single read-only SELECT over the table named `dataset`.")
    max_rows: int = Field(default=200, ge=1, le=1000)


class RunSqlOutput(ToolOutput):
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    executed_sql: str


# --------------------------------------------------------------------------- #
# calculate_kpi
# --------------------------------------------------------------------------- #


class CalculateKpiInput(ToolInput):
    metric: str = Field(description="Metric name from the dataset's metric catalog")
    period: str | None = Field(default=None, description=PERIOD_DESCRIPTION)
    group_by: str | None = Field(
        default=None, description="Optional dimension to break the metric down by"
    )
    filters: list[Filter] = Field(default_factory=list)
    top_n: int = Field(default=15, ge=1, le=100)


class KpiGroupValue(BaseModel):
    group: str
    value: float | None
    share: float | None = Field(
        default=None, description="Share of total; only for additive metrics"
    )


class CalculateKpiOutput(ToolOutput):
    metric: str
    label: str
    unit: str
    value: float | None
    period: ResolvedPeriod | None
    group_by: str | None = None
    groups: list[KpiGroupValue] = Field(default_factory=list)
    groups_truncated: bool = False
    row_count: int


# --------------------------------------------------------------------------- #
# compare_periods
# --------------------------------------------------------------------------- #


class ComparePeriodsInput(ToolInput):
    metric: str
    current_period: str = Field(description=PERIOD_DESCRIPTION)
    comparison_period: str = Field(description=PERIOD_DESCRIPTION)
    filters: list[Filter] = Field(default_factory=list)


class ComparePeriodsOutput(ToolOutput):
    metric: str
    label: str
    unit: str
    current_period: ResolvedPeriod
    comparison_period: ResolvedPeriod
    current_value: float | None
    comparison_value: float | None
    absolute_change: float | None
    percentage_change: float | None = Field(description="Percent, e.g. -12.82 means -12.82%")
    direction: Literal["up", "down", "flat", "undefined"]
    current_row_count: int
    comparison_row_count: int


# --------------------------------------------------------------------------- #
# analyze_trend
# --------------------------------------------------------------------------- #


class AnalyzeTrendInput(ToolInput):
    metric: str
    grain: Grain = "month"
    period: str | None = Field(default=None, description=PERIOD_DESCRIPTION)
    filters: list[Filter] = Field(default_factory=list)


class TimePoint(BaseModel):
    period_start: date
    label: str
    value: float | None


class AnalyzeTrendOutput(ToolOutput):
    metric: str
    label: str
    unit: str
    grain: Grain
    points: list[TimePoint]
    n_periods: int
    first_label: str | None = Field(default=None, description="First complete period")
    last_label: str | None = Field(default=None, description="Last complete period")
    first_value: float | None
    last_value: float | None
    total_change_pct: float | None
    average_period_growth_pct: float | None
    slope_per_period: float | None = Field(description="OLS slope of value on period index")
    slope_p_value: float | None
    trend_direction: Literal["increasing", "decreasing", "flat", "undetermined"]
    peak: TimePoint | None
    trough: TimePoint | None
    last_period_partial: bool = Field(
        description="True if the final period is cut off by the end of the data"
    )


# --------------------------------------------------------------------------- #
# analyze_revenue_decomposition
# --------------------------------------------------------------------------- #


class DecompositionInput(ToolInput):
    metric: str = Field(default="revenue", description="Additive metric to decompose")
    current_period: str = Field(description=PERIOD_DESCRIPTION)
    comparison_period: str = Field(description=PERIOD_DESCRIPTION)
    dimensions: list[str] = Field(
        default_factory=list,
        description="Dimensions to attribute the change to. Empty = all suitable dimensions.",
        max_length=6,
    )
    filters: list[Filter] = Field(default_factory=list)
    top_n: int = Field(default=8, ge=1, le=50)


class Contributor(BaseModel):
    member: str
    current_value: float
    comparison_value: float
    absolute_change: float
    percentage_change: float | None
    contribution_pct: float | None = Field(
        description="This member's change as a percent of the total change (sums to 100 across all members)"
    )
    comparison_share_pct: float | None = Field(
        default=None,
        description=(
            "This member's share of the metric in the comparison period. A member whose "
            "contribution is far above this share is over-represented in the change."
        ),
    )


class DimensionContribution(BaseModel):
    dimension: str
    member_count: int
    contributors: list[Contributor] = Field(
        description="Sorted by absolute change, most negative first when total fell"
    )
    concentration: float | None = Field(
        description="Share of the gross movement explained by the single largest mover, 0..1"
    )


class PriceVolumeEffect(BaseModel):
    """Exact price/volume/mix bridge at the granularity of `entity_column`.

    volume_effect + price_effect + mix_effect == total_change (to rounding).
    """

    entity_column: str
    price_definition: str
    volume_effect: float
    price_effect: float
    mix_effect: float
    total_change: float
    volume_share_pct: float | None = Field(
        default=None, description="Volume effect as a percent of the total change"
    )
    mix_share_pct: float | None = None
    price_share_pct: float | None = None
    current_avg_price: float | None
    comparison_avg_price: float | None
    current_volume: float
    comparison_volume: float


class DecompositionOutput(ToolOutput):
    metric: str
    label: str
    unit: str
    current_period: ResolvedPeriod
    comparison_period: ResolvedPeriod
    current_value: float
    comparison_value: float
    total_change: float
    total_change_pct: float | None
    by_dimension: list[DimensionContribution]
    price_volume: PriceVolumeEffect | None = None


# --------------------------------------------------------------------------- #
# detect_anomalies
# --------------------------------------------------------------------------- #

AnomalyMethod = Literal["zscore", "iqr", "rolling", "seasonal_residual"]


class DetectAnomaliesInput(ToolInput):
    metric: str
    grain: Grain = "week"
    method: AnomalyMethod = "rolling"
    threshold: float | None = Field(
        default=None,
        gt=0,
        description="z-score cutoff (zscore/rolling/seasonal_residual, default 3.0) or IQR multiplier (iqr, default 1.5)",
    )
    period: str | None = Field(default=None, description=PERIOD_DESCRIPTION)
    filters: list[Filter] = Field(default_factory=list)


class Anomaly(BaseModel):
    period_start: date
    label: str
    value: float
    expected: float
    deviation: float
    deviation_pct: float | None = Field(
        default=None, description="Deviation as a percent of the expected value"
    )
    score: float = Field(description="Standardized deviation (z-like) under the chosen method")
    direction: Literal["high", "low"]


class DetectAnomaliesOutput(ToolOutput):
    metric: str
    label: str
    grain: Grain
    method: AnomalyMethod
    threshold: float
    n_periods: int
    anomaly_count: int = 0
    anomalies: list[Anomaly]
    series: list[TimePoint]


# --------------------------------------------------------------------------- #
# analyze_dimension_performance
# --------------------------------------------------------------------------- #


class DimensionPerformanceInput(ToolInput):
    dimension: str = Field(description="Dimension whose members are ranked, e.g. product_name")
    metric: str = Field(
        default="revenue", description="Additive metric used for size, growth and share"
    )
    current_period: str | None = Field(
        default=None, description=PERIOD_DESCRIPTION + " Default: latest full quarter."
    )
    comparison_period: str | None = Field(
        default=None, description=PERIOD_DESCRIPTION + " Default: the preceding period."
    )
    filters: list[Filter] = Field(default_factory=list)
    top_n: int = Field(default=10, ge=1, le=50)


class ScoreComponent(BaseModel):
    name: str
    weight: float
    percentile: float = Field(description="Member's percentile rank on this component, 0..1")


class MemberPerformance(BaseModel):
    member: str
    rank: int
    value: float
    share: float
    comparison_value: float
    growth_pct: float | None
    margin_pct: float | None = None
    volatility: float | None = Field(
        default=None, description="Coefficient of variation of the monthly metric"
    )
    score: float = Field(description="Weighted percentile score, 0..100")
    score_components: list[ScoreComponent]


class DimensionPerformanceOutput(ToolOutput):
    dimension: str
    metric: str
    label: str
    current_period: ResolvedPeriod
    comparison_period: ResolvedPeriod
    member_count: int
    total_value: float
    score_weights: dict[str, float] = Field(
        description="Weights used for the composite score, shown to the user"
    )
    members: list[MemberPerformance]
    top_share: float = Field(description="Share of the metric held by the listed members")


# --------------------------------------------------------------------------- #
# segment_customers
# --------------------------------------------------------------------------- #


class SegmentCustomersInput(ToolInput):
    customer_column: str | None = Field(
        default=None, description="Default: the inferred customer identifier"
    )
    metric: str = Field(default="revenue")
    period: str | None = Field(default=None, description=PERIOD_DESCRIPTION)
    filters: list[Filter] = Field(default_factory=list)


class CustomerSegment(BaseModel):
    segment: str
    definition: str
    customer_count: int
    customer_share: float
    value: float
    value_share: float
    avg_recency_days: float
    avg_frequency: float
    avg_monetary: float


class SegmentCustomersOutput(ToolOutput):
    customer_column: str
    metric: str
    as_of_date: date
    customer_count: int
    segments: list[CustomerSegment]
    top_decile_value_share: float = Field(
        description="Share of value from the top 10% of customers"
    )
    top_10_customers_value_share: float
    repeat_customer_rate: float
    method: str


# --------------------------------------------------------------------------- #
# forecast
# --------------------------------------------------------------------------- #


class ForecastInput(ToolInput):
    metric: str
    horizon: int = Field(default=3, ge=1, le=24, description="Number of future periods")
    grain: Literal["week", "month", "quarter"] = "month"
    model: str = Field(
        default="auto", description="'auto' selects by backtest, or a specific model name"
    )
    filters: list[Filter] = Field(default_factory=list)


class ModelBacktest(BaseModel):
    model: str
    description: str
    mae: float | None
    rmse: float | None
    smape: float | None = Field(description="Symmetric MAPE in percent")
    n_folds: int
    status: Literal["ok", "failed", "skipped"]
    reason: str | None = None


class ForecastPoint(BaseModel):
    period_start: date
    label: str
    value: float
    lower_80: float
    upper_80: float
    lower_95: float
    upper_95: float


class ForecastOutput(ToolOutput):
    metric: str
    label: str
    unit: str
    grain: str
    horizon: int
    history: list[TimePoint]
    n_history: int
    excluded_partial_period: str | None
    selected_model: str
    selection_reason: str
    backtests: list[ModelBacktest]
    backtest_horizon: int
    forecast: list[ForecastPoint]
    forecast_total: float
    total_is_average: bool = Field(
        default=False,
        description="True for ratio metrics, whose 'total' is the mean over the periods, not a sum",
    )
    prior_equivalent_total: float | None = Field(
        description="Actual total of the last `horizon` periods"
    )
    change_vs_prior_pct: float | None
    year_ago_equivalent_total: float | None = Field(
        default=None, description="Actual total of the same periods one year earlier"
    )
    change_vs_year_ago_pct: float | None = None
    recent_change_vs_year_ago_pct: float | None = Field(
        default=None,
        description="Change of the last `horizon` actual periods against the same periods a year earlier",
    )
    skill_vs_naive_pct: float | None = Field(
        description="Percent MAE improvement of the selected model over the naive baseline"
    )
    interval_method: str


# --------------------------------------------------------------------------- #
# calculate_elasticity
# --------------------------------------------------------------------------- #


class ElasticityInput(ToolInput):
    price_column: str | None = Field(
        default=None, description="Default: inferred unit-price column"
    )
    quantity_column: str | None = Field(default=None, description="Default: inferred units column")
    entity_column: str | None = Field(
        default=None,
        description="Product-like column. Entity fixed effects are used so cross-product price differences do not masquerade as elasticity.",
    )
    grain: Literal["week", "month"] = "week"
    filters: list[Filter] = Field(default_factory=list)
    top_n: int = Field(default=8, ge=0, le=30)


class EntityElasticity(BaseModel):
    entity: str
    elasticity: float
    std_error: float
    p_value: float
    n_obs: int
    distinct_prices: int
    price_range_pct: float


class ElasticityOutput(ToolOutput):
    price_column: str
    quantity_column: str
    entity_column: str | None
    grain: str
    specification: str
    elasticity: float
    std_error: float
    ci_low: float
    ci_high: float
    p_value: float
    r_squared: float
    n_obs: int
    n_entities: int
    price_variation_pct: float = Field(
        description="Median within-entity price range as percent of mean price"
    )
    interpretation: Literal[
        "elastic", "inelastic", "unit_elastic", "not_significant", "positive_unexpected"
    ]
    by_entity: list[EntityElasticity]
    causal_warning: str


# --------------------------------------------------------------------------- #
# run_regression
# --------------------------------------------------------------------------- #


class RegressionInput(ToolInput):
    target: str = Field(description="Numeric column to explain")
    features: list[str] = Field(
        min_length=1, max_length=8, description="Numeric or low-cardinality categorical columns"
    )
    grain: Literal["row", "day", "week", "month"] = Field(
        default="row",
        description="'row' fits on raw rows; otherwise numeric columns are summed and prices averaged per period",
    )
    filters: list[Filter] = Field(default_factory=list)


class Coefficient(BaseModel):
    term: str
    estimate: float
    std_error: float
    t_value: float
    p_value: float
    ci_low: float
    ci_high: float
    significant: bool


class RegressionOutput(ToolOutput):
    target: str
    features: list[str]
    grain: str
    n_obs: int
    r_squared: float
    adj_r_squared: float
    f_p_value: float | None
    coefficients: list[Coefficient]
    causal_warning: str
