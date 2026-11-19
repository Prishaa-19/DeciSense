"""Tool handlers and the default registry.

Most handlers are thin: they pass the validated arguments to a function in
`decisense.analytics`. The three that are not (`inspect_dataset`,
`profile_data`, `run_sql`) live here because they are about the dataset itself
rather than a calculation on it.
"""

from __future__ import annotations

import math
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any

from decisense.analytics.anomalies import detect_anomalies
from decisense.analytics.decomposition import decompose_change
from decisense.analytics.elasticity import calculate_elasticity
from decisense.analytics.errors import missing_column
from decisense.analytics.forecasting import forecast_metric
from decisense.analytics.kpi import calculate_kpi, compare_periods
from decisense.analytics.performance import analyze_dimension_performance
from decisense.analytics.regression import run_regression
from decisense.analytics.segmentation import segment_customers
from decisense.analytics.trend import analyze_trend
from decisense.contracts import tools as t
from decisense.contracts.analysis import AgentName
from decisense.contracts.dataset import ColumnRole
from decisense.contracts.evidence import EvidenceType
from decisense.tools.registry import ToolEnv, ToolRegistry, ToolSpec
from decisense.tools.sql_guard import SqlRejectedError, validate_select

MAX_EXAMPLE_VALUES = 8
MAX_CELL_CHARS = 200

DATA = AgentName.DATA_ANALYST
ML = AgentName.ML_ANALYST


def inspect_dataset(env: ToolEnv, _args: t.InspectDatasetInput) -> t.InspectDatasetOutput:
    profile = env.meta.profile
    columns = [
        t.ColumnSummary(
            name=c.name,
            kind=c.kind.value,
            role=c.role.value,
            unique_count=c.unique_count,
            missing_pct=c.missing_pct,
            # Category labels only. Identifier and free-text values are never listed.
            example_values=(
                [v.value for v in c.top_values[:MAX_EXAMPLE_VALUES]]
                if c.role is ColumnRole.DIMENSION
                else []
            ),
        )
        for c in profile.columns
    ]
    return t.InspectDatasetOutput(
        dataset_id=env.meta.id,
        name=env.meta.name,
        row_count=profile.row_count,
        columns=columns,
        primary_date_column=profile.primary_date_column,
        date_range=profile.date_range,
        measures=profile.measures,
        dimensions=profile.dimensions,
        identifiers=profile.identifiers,
        metrics=profile.metrics,
        notes=list(profile.warnings),
    )


def profile_data(env: ToolEnv, args: t.ProfileDataInput) -> t.ProfileDataOutput:
    profile = env.meta.profile
    columns = profile.columns
    if args.columns is not None:
        for name in args.columns:
            if profile.column(name) is None:
                raise missing_column(name, profile.column_names)
        wanted = set(args.columns)
        columns = [c for c in columns if c.name in wanted]
    return t.ProfileDataOutput(
        row_count=profile.row_count,
        duplicate_row_count=profile.duplicate_row_count,
        columns=columns,
        warnings=list(profile.warnings),
    )


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | str):
        if isinstance(value, str) and len(value) > MAX_CELL_CHARS:
            return value[:MAX_CELL_CHARS] + "..."
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime | date | time):
        return value.isoformat()
    return str(value)[:MAX_CELL_CHARS]


def run_sql(env: ToolEnv, args: t.RunSqlInput) -> t.RunSqlOutput:
    query = validate_select(
        args.sql, allowed_columns=set(env.meta.profile.column_names), max_rows=args.max_rows
    )
    rows = env.ctx.con.fetchdicts(query.sql)
    truncated = len(rows) > args.max_rows
    rows = rows[: args.max_rows]
    columns = list(rows[0]) if rows else []
    notes = []
    if truncated:
        notes.append(f"Only the first {args.max_rows} rows are returned.")
    return t.RunSqlOutput(
        columns=columns,
        rows=[{k: _jsonable(v) for k, v in row.items()} for row in rows],
        row_count=len(rows),
        truncated=truncated,
        executed_sql=query.sql,
        notes=notes,
    )


def precheck_sql(args: t.RunSqlInput, columns: list[str]) -> str | None:
    """Screen a query with the SQL guard before it is ever planned."""
    try:
        validate_select(args.sql, allowed_columns=set(columns), max_rows=args.max_rows)
    except SqlRejectedError as exc:
        return exc.reason
    return None


def default_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ToolSpec(
                name="inspect_dataset",
                version="1.0.0",
                description=(
                    "Describe a dataset: columns with their type and analytical role, date "
                    "coverage, and the catalog of metrics that can be calculated. Call this "
                    "first; other tools only accept metric and column names listed here."
                ),
                input_model=t.InspectDatasetInput,
                output_model=t.InspectDatasetOutput,
                agents=(DATA,),
                handler=inspect_dataset,
                evidence_type=EvidenceType.DATASET_PROFILE,
                needs_connection=False,
            ),
            ToolSpec(
                name="profile_data",
                version="1.0.0",
                description=(
                    "Column-level statistics and data-quality warnings: missing values, "
                    "distinct counts, numeric distribution, most frequent categories, duplicates."
                ),
                input_model=t.ProfileDataInput,
                output_model=t.ProfileDataOutput,
                agents=(DATA,),
                handler=profile_data,
                evidence_type=EvidenceType.DATASET_PROFILE,
                needs_connection=False,
            ),
            ToolSpec(
                name="run_sql",
                version="1.0.0",
                description=(
                    "Run one read-only SELECT over the table `dataset` for questions the other "
                    "tools do not cover. The query is validated (single statement, known columns, "
                    "no file or system access) and limited in rows and time."
                ),
                input_model=t.RunSqlInput,
                output_model=t.RunSqlOutput,
                agents=(DATA,),
                handler=run_sql,
                evidence_type=EvidenceType.TABLE,
                precheck=precheck_sql,
            ),
            ToolSpec(
                name="calculate_kpi",
                version="1.0.0",
                description=(
                    "Calculate one metric from the catalog, optionally for a period, filtered, "
                    "and broken down by a dimension (with each group's share of the total)."
                ),
                input_model=t.CalculateKpiInput,
                output_model=t.CalculateKpiOutput,
                agents=(DATA,),
                handler=lambda env, args: calculate_kpi(env.ctx, args),
                evidence_type=EvidenceType.METRIC,
            ),
            ToolSpec(
                name="compare_periods",
                version="1.0.0",
                description=(
                    "Compare a metric between two periods: both values, the absolute change and "
                    "the percentage change. Use for month-over-month, quarter-over-quarter, "
                    "year-over-year or custom ranges."
                ),
                input_model=t.ComparePeriodsInput,
                output_model=t.ComparePeriodsOutput,
                agents=(DATA,),
                handler=lambda env, args: compare_periods(env.ctx, args),
                evidence_type=EvidenceType.METRIC,
            ),
            ToolSpec(
                name="analyze_trend",
                version="1.0.0",
                description=(
                    "A metric as a time series at day/week/month/quarter/year grain, with total "
                    "and average growth, a fitted linear trend and its significance, peak and trough."
                ),
                input_model=t.AnalyzeTrendInput,
                output_model=t.AnalyzeTrendOutput,
                agents=(DATA,),
                handler=lambda env, args: analyze_trend(env.ctx, args),
                evidence_type=EvidenceType.STATISTICAL_RESULT,
            ),
            ToolSpec(
                name="analyze_revenue_decomposition",
                version="1.0.0",
                description=(
                    "Explain the change in an additive metric between two periods: how much each "
                    "member of each dimension (product, region, channel, ...) contributed, and for "
                    "revenue an exact price / volume / mix bridge."
                ),
                input_model=t.DecompositionInput,
                output_model=t.DecompositionOutput,
                agents=(DATA,),
                handler=lambda env, args: decompose_change(env.ctx, args),
                evidence_type=EvidenceType.TABLE,
            ),
            ToolSpec(
                name="detect_anomalies",
                version="1.0.0",
                description=(
                    "Find unusual periods in a metric's time series using z-score, IQR, a rolling "
                    "median or seasonal residuals. Anomalies are observations to investigate, "
                    "not explanations."
                ),
                input_model=t.DetectAnomaliesInput,
                output_model=t.DetectAnomaliesOutput,
                agents=(DATA,),
                handler=lambda env, args: detect_anomalies(env.ctx, args),
                evidence_type=EvidenceType.STATISTICAL_RESULT,
            ),
            ToolSpec(
                name="analyze_dimension_performance",
                version="1.0.0",
                description=(
                    "Rank the members of a dimension (products, categories, regions, ...) by "
                    "size, growth, margin and stability, with a transparent weighted score."
                ),
                input_model=t.DimensionPerformanceInput,
                output_model=t.DimensionPerformanceOutput,
                agents=(DATA,),
                handler=lambda env, args: analyze_dimension_performance(env.ctx, args),
                evidence_type=EvidenceType.TABLE,
            ),
            ToolSpec(
                name="segment_customers",
                version="1.0.0",
                description=(
                    "Segment customers by recency, frequency and monetary value (RFM) and measure "
                    "how concentrated the metric is among top customers. Needs a customer "
                    "identifier column."
                ),
                input_model=t.SegmentCustomersInput,
                output_model=t.SegmentCustomersOutput,
                agents=(DATA,),
                handler=lambda env, args: segment_customers(env.ctx, args),
                evidence_type=EvidenceType.TABLE,
            ),
            ToolSpec(
                name="forecast",
                version="1.0.0",
                description=(
                    "Forecast a metric. Candidate models are backtested on the same rolling folds, "
                    "the simplest model within 5% of the best error is selected, and the forecast "
                    "is returned with prediction intervals and the full backtest table."
                ),
                input_model=t.ForecastInput,
                output_model=t.ForecastOutput,
                agents=(ML,),
                handler=lambda env, args: forecast_metric(env.ctx, args),
                evidence_type=EvidenceType.FORECAST,
            ),
            ToolSpec(
                name="calculate_elasticity",
                version="1.0.0",
                description=(
                    "Estimate the price elasticity of demand with a log-log regression using "
                    "product and period fixed effects. Returns the estimate, its confidence "
                    "interval and per-product estimates. The result is an association, not a "
                    "causal effect."
                ),
                input_model=t.ElasticityInput,
                output_model=t.ElasticityOutput,
                agents=(ML,),
                handler=lambda env, args: calculate_elasticity(env.ctx, args),
                evidence_type=EvidenceType.MODEL_RESULT,
            ),
            ToolSpec(
                name="run_regression",
                version="1.0.0",
                description=(
                    "Ordinary least squares regression of a numeric column on chosen features, "
                    "with robust standard errors. Coefficients describe associations, not causes."
                ),
                input_model=t.RegressionInput,
                output_model=t.RegressionOutput,
                agents=(ML,),
                handler=lambda env, args: run_regression(env.ctx, args),
                evidence_type=EvidenceType.MODEL_RESULT,
            ),
        ]
    )
