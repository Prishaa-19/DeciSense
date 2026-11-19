"""The rule-based planner: one template of analytical steps per kind of question.

This is the deterministic baseline (ADR-0003). It understands a limited
vocabulary; what it produces is always a sensible, auditable investigation.
The critic also uses these templates to repair a plan that is missing a step.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from decisense.agents.plan_validation import RawTask
from decisense.agents.question import ParsedQuestion
from decisense.common.periods import (
    latest_complete_period,
    parse_period,
    previous_period,
    same_period_last_year,
)
from decisense.contracts.analysis import Intent, IntentCategory
from decisense.contracts.dataset import DatasetProfile
from decisense.evidence.formatting import column_text, period_text

INSUFFICIENT = "The available data is insufficient to answer this reliably."
TIME_BASED = {
    IntentCategory.COMPARISON, IntentCategory.TREND, IntentCategory.ANOMALY, IntentCategory.FORECAST,
    IntentCategory.ROOT_CAUSE, IntentCategory.RECOMMENDATION,
}  # fmt: skip
NO_RECOMMENDATION = {
    IntentCategory.KPI, IntentCategory.COMPARISON, IntentCategory.TREND, IntentCategory.PROFILE,
    IntentCategory.UNSUPPORTED,
}  # fmt: skip


# --------------------------------------------------------------------------- choices


def default_metric(profile: DatasetProfile, *, additive: bool = False) -> str | None:
    names = [
        m.name for m in profile.metrics if (m.additive or not additive) and m.name != "row_count"
    ]
    if "revenue" in names:
        return "revenue"
    return names[0] if names else ("row_count" if profile.metric("row_count") else None)


def primary_metric(
    parsed: ParsedQuestion, profile: DatasetProfile, *, additive: bool = False
) -> str | None:
    for name in parsed.metrics:
        metric = profile.metric(name)
        if metric is not None and (metric.additive or not additive):
            return name
    return default_metric(profile, additive=additive)


MAX_ATTRIBUTION_DIMENSIONS = 5
MAX_ATTRIBUTION_MEMBERS = 200


def attribution_dimensions(profile: DatasetProfile) -> list[str]:
    """Dimensions worth attributing a change to: business-meaningful first, low cardinality."""
    usable = [
        c.name
        for c in profile.columns
        if c.name in profile.dimensions and 2 <= c.unique_count <= MAX_ATTRIBUTION_MEMBERS
    ]
    preferred = [
        profile.semantic[m]
        for m in ("category", "product", "region", "channel", "promotion")
        if profile.semantic.get(m) in usable
    ]
    return list(dict.fromkeys([*preferred, *usable]))[:MAX_ATTRIBUTION_DIMENSIONS]


def ranking_dimension(parsed: ParsedQuestion, profile: DatasetProfile) -> str | None:
    if parsed.dimensions:
        return parsed.dimensions[0]
    for meaning in ("product", "category", "region", "channel"):
        if meaning in profile.semantic:
            return profile.semantic[meaning]
    return profile.dimensions[0] if profile.dimensions else None


def choose_periods(
    parsed: ParsedQuestion, coverage: tuple[date, date]
) -> tuple[str | None, str | None]:
    """(current, comparison). Explicit periods win; otherwise the latest complete quarter or month."""
    start, end = coverage
    year_over_year = parsed.comparison_basis == "year_over_year"
    if len(parsed.periods) >= 2:
        earlier, later = sorted(parsed.periods[:2], key=lambda label: parse_period(label).start)
        return later, earlier
    if parsed.periods:
        current = parsed.periods[0]
    else:
        current = latest_complete_period("quarter", end)
        if parse_period(previous_period(current)).start < start:
            current = latest_complete_period("month", end)
        if parse_period(current).start < start:
            return None, None
    comparison = same_period_last_year(current) if year_over_year else previous_period(current)
    return current, comparison


def default_grain(parsed: ParsedQuestion, profile: DatasetProfile, *, anomaly: bool = False) -> str:
    if parsed.grain:
        return parsed.grain
    coverage = profile.date_coverage()
    span = (coverage[1] - coverage[0]).days if coverage else 0
    inferred = profile.date_range.inferred_grain if profile.date_range else "irregular"
    if inferred in ("month", "quarter", "year"):
        return inferred
    if anomaly:
        return "week" if span >= 120 else "day"
    return "month" if span >= 180 else "week" if span >= 28 else "day"


# --------------------------------------------------------------------------- the planner


def rule_plan(parsed: ParsedQuestion, profile: DatasetProfile) -> tuple[Intent, list[RawTask]]:
    """Intent and proposed steps for a question. Steps are validated by the caller."""
    category = parsed.category
    if category is IntentCategory.KPI and len(parsed.periods) >= 2:
        category = IntentCategory.COMPARISON
    if category is None and (parsed.metrics or parsed.dimensions or parsed.filters):
        category = IntentCategory.KPI

    intent = Intent(
        category=category or IntentCategory.UNSUPPORTED,
        metrics=list(parsed.metrics),
        dimensions=list(parsed.dimensions),
        horizon=parsed.horizon,
        is_causal_question=parsed.is_causal,
        missing_concepts=list(parsed.missing_concepts),
    )
    intent.wants_recommendation = intent.category not in NO_RECOMMENDATION or (
        parsed.wants_action and intent.category is not IntentCategory.UNSUPPORTED
    )

    reason = _unsupported_reason(parsed, profile, category)
    if reason:
        intent.category = IntentCategory.UNSUPPORTED
        intent.unsupported_reason = reason
        intent.wants_recommendation = False
        return intent, []
    assert category is not None

    builder = _TEMPLATES[category]
    tasks = builder(parsed, profile, intent)
    if not intent.metrics:
        metric = primary_metric(parsed, profile)
        intent.metrics = [metric] if metric else []
    return intent, tasks


def _unsupported_reason(
    parsed: ParsedQuestion, profile: DatasetProfile, category: IntentCategory | None
) -> str | None:
    available = ", ".join(m.label for m in profile.metrics if m.name != "row_count") or "row counts"
    missing = " and ".join(parsed.missing_concepts)
    if category is None:
        if missing:
            return f"{INSUFFICIENT} The dataset contains no information about {missing}."
        return (
            "This question does not appear to be about the uploaded dataset. "
            f"Questions can be asked about: {available}."
        )
    if category in TIME_BASED and profile.primary_date_column is None:
        return f"{INSUFFICIENT} The dataset has no date column, so changes over time cannot be analysed."
    if category is IntentCategory.ELASTICITY:
        semantic = profile.semantic
        if "units" not in semantic or not ("price" in semantic or "revenue" in semantic):
            return (
                f"{INSUFFICIENT} Estimating how price relates to demand needs a units column and "
                "a price (or revenue) column; this dataset does not have them."
            )
    if category is IntentCategory.SEGMENTATION and "customer" not in profile.semantic:
        return (
            f"{INSUFFICIENT} Customers cannot be segmented: the dataset has no customer identifier."
        )
    if category is IntentCategory.RANKING and ranking_dimension(parsed, profile) is None:
        return f"{INSUFFICIENT} There is no category-like column to rank."
    # The thing being asked about is not in the data, and nothing else in the question is.
    if parsed.missing_concepts and not parsed.metrics and category in (
        IntentCategory.KPI, IntentCategory.COMPARISON, IntentCategory.TREND, IntentCategory.FORECAST,
        IntentCategory.ANOMALY, IntentCategory.ROOT_CAUSE,
    ):  # fmt: skip
        return (
            f"The dataset does not contain sufficient information to calculate {missing}. "
            f"It can support: {available}."
        )
    if default_metric(profile) is None:
        return f"{INSUFFICIENT} The dataset has no numeric column to measure."
    return None


def _filters(parsed: ParsedQuestion) -> list[dict[str, Any]]:
    return [f.model_dump(mode="json") for f in parsed.filters]


def _with_filters(parsed: ParsedQuestion, **arguments: Any) -> dict[str, Any]:
    filters = _filters(parsed)
    return {**arguments, "filters": filters} if filters else arguments


def _label(profile: DatasetProfile, metric: str) -> str:
    found = profile.metric(metric)
    return found.label.lower() if found else metric


# --------------------------------------------------------------------------- templates


def _kpi(parsed: ParsedQuestion, profile: DatasetProfile, intent: Intent) -> list[RawTask]:
    metrics = parsed.metrics[:3] or [m for m in [default_metric(profile)] if m]
    period = parsed.periods[0] if parsed.periods else None
    group_by = parsed.dimensions[0] if parsed.dimensions else None
    intent.current_period = period
    tasks = []
    for metric in metrics:
        arguments: dict[str, Any] = {"metric": metric}
        if period:
            arguments["period"] = period
        if group_by:
            arguments["group_by"] = group_by
        title = f"Calculate {_label(profile, metric)}"
        if period:
            title += f" for {period_text(period)}"
        if group_by:
            title += f" by {column_text(group_by)}"
        tasks.append(
            RawTask("calculate_kpi", _with_filters(parsed, **arguments), title,
                    "The question asks for the value of a metric.", purpose="kpi")
        )  # fmt: skip
    return tasks


def _comparison(parsed: ParsedQuestion, profile: DatasetProfile, intent: Intent) -> list[RawTask]:
    coverage = profile.date_coverage()
    assert coverage is not None
    current, comparison = choose_periods(parsed, coverage)
    if current is None or comparison is None:
        return []
    intent.current_period, intent.comparison_period = current, comparison
    metrics = parsed.metrics[:2] or [m for m in [default_metric(profile)] if m]
    tasks = [
        RawTask(
            "compare_periods",
            _with_filters(
                parsed, metric=metric, current_period=current, comparison_period=comparison
            ),
            f"Compare {_label(profile, metric)}: {period_text(current)} vs {period_text(comparison)}",
            "The question asks how a metric changed between two periods.",
            purpose="primary_comparison",
        )
        for metric in metrics
    ]
    additive = primary_metric(parsed, profile, additive=True)
    if parsed.dimensions and additive and additive in metrics:
        tasks.append(
            RawTask(
                "analyze_revenue_decomposition",
                _with_filters(parsed, metric=additive, current_period=current,
                              comparison_period=comparison, dimensions=parsed.dimensions[:3]),
                f"Break the change down by {' and '.join(column_text(d) for d in parsed.dimensions[:3])}",
                "The question asks for the change by a specific dimension.",
                purpose="contribution", required=False,
            )
        )  # fmt: skip
    return tasks


def _trend(parsed: ParsedQuestion, profile: DatasetProfile, intent: Intent) -> list[RawTask]:
    grain = default_grain(parsed, profile)
    period = parsed.periods[0] if len(parsed.periods) == 1 else None
    intent.current_period = period
    tasks = []
    for metric in parsed.metrics[:2] or [m for m in [default_metric(profile)] if m]:
        arguments: dict[str, Any] = {"metric": metric, "grain": grain}
        if period:
            arguments["period"] = period
        tasks.append(
            RawTask("analyze_trend", _with_filters(parsed, **arguments),
                    f"Trace {_label(profile, metric)} by {grain}",
                    "The question asks how a metric has moved over time.", purpose="trend")
        )  # fmt: skip
    return tasks


def _anomaly(parsed: ParsedQuestion, profile: DatasetProfile, intent: Intent) -> list[RawTask]:
    metric = primary_metric(parsed, profile)
    grain = default_grain(parsed, profile, anomaly=True)
    return [
        RawTask(
            "detect_anomalies",
            _with_filters(parsed, metric=metric, grain=grain, method="rolling"),
            f"Scan {grain}ly {_label(profile, metric or '')} for unusual values",
            "The question asks whether any periods are out of the ordinary.",
            purpose="anomaly",
        )
    ]


def _root_cause(parsed: ParsedQuestion, profile: DatasetProfile, intent: Intent) -> list[RawTask]:
    coverage = profile.date_coverage()
    assert coverage is not None
    current, comparison = choose_periods(parsed, coverage)
    if current is None or comparison is None:
        return []
    intent.current_period, intent.comparison_period = current, comparison
    metric = primary_metric(parsed, profile) or ""
    label = _label(profile, metric)
    definition = profile.metric(metric)
    tasks = [
        RawTask(
            "compare_periods",
            _with_filters(
                parsed, metric=metric, current_period=current, comparison_period=comparison
            ),
            f"Measure the change in {label}: {period_text(current)} vs {period_text(comparison)}",
            "Establish the size and direction of the change before explaining it.",
            purpose="primary_comparison",
        )
    ]
    year_ago = same_period_last_year(current)
    if year_ago != comparison and parse_period(year_ago).start >= coverage[0]:
        tasks.append(
            RawTask(
                "compare_periods",
                _with_filters(parsed, metric=metric, current_period=current, comparison_period=year_ago),
                f"Check {label} against {period_text(year_ago)}",
                "A change against the previous period can be seasonal; the same period a year "
                "earlier shows whether it is.",
                purpose="yoy_check", required=False,
            )
        )  # fmt: skip
    if definition is not None and definition.additive:
        arguments: dict[str, Any] = {
            "metric": metric, "current_period": current, "comparison_period": comparison,
        }  # fmt: skip
        if parsed.dimensions:
            # The dimension the question names comes first; the usual ones follow, so that a
            # concentration elsewhere (e.g. all the falling products are in one category) is seen.
            arguments["dimensions"] = list(
                dict.fromkeys([*parsed.dimensions, *attribution_dimensions(profile)])
            )[:MAX_ATTRIBUTION_DIMENSIONS]
        tasks.append(
            RawTask(
                "analyze_revenue_decomposition", _with_filters(parsed, **arguments),
                f"Attribute the change in {label} to products, regions and other dimensions",
                "Find where the change is concentrated, and whether it comes from price, volume or mix.",
                purpose="contribution",
            )
        )  # fmt: skip
    else:
        for component in ("revenue", "cost"):
            if profile.metric(component) is not None and component != metric:
                tasks.append(
                    RawTask(
                        "compare_periods",
                        _with_filters(parsed, metric=component, current_period=current,
                                      comparison_period=comparison),
                        f"Measure the change in {component}",
                        f"{label.capitalize()} is a ratio, so it is explained through its components.",
                        purpose="component", required=False,
                    )
                )  # fmt: skip
    tasks.append(
        RawTask(
            "detect_anomalies",
            _with_filters(parsed, metric=metric, grain=default_grain(parsed, profile, anomaly=True),
                          method="rolling"),
            f"Scan {label} for unusual periods",
            "A single abnormal period can distort a comparison; check whether one falls inside it.",
            purpose="anomaly_scan", required=False,
        )
    )  # fmt: skip
    return tasks


def _forecast(parsed: ParsedQuestion, profile: DatasetProfile, intent: Intent) -> list[RawTask]:
    metric = primary_metric(parsed, profile) or ""
    horizon = parsed.horizon or 3
    grain = parsed.forecast_grain or "month"
    inferred = profile.date_range.inferred_grain if profile.date_range else "irregular"
    if inferred in ("quarter", "year"):
        grain, horizon = "quarter", max(1, round(horizon / 3))
    intent.horizon = horizon
    return [
        RawTask(
            "forecast", _with_filters(parsed, metric=metric, horizon=horizon, grain=grain),
            f"Forecast {_label(profile, metric)} for the next {horizon} {grain}(s)",
            "Backtest candidate models, select one, and forecast with prediction intervals.",
            purpose="forecast",
        ),
        RawTask(
            "analyze_trend", _with_filters(parsed, metric=metric, grain=grain),
            f"Trace historical {_label(profile, metric)} by {grain}",
            "Put the forecast in the context of the history it is based on.",
            purpose="trend_context", required=False,
        ),
    ]  # fmt: skip


def _elasticity(parsed: ParsedQuestion, profile: DatasetProfile, intent: Intent) -> list[RawTask]:
    intent.metrics = [m for m in ("units", "average_price") if profile.metric(m) is not None]
    tasks = [
        RawTask(
            "calculate_elasticity",
            _with_filters(parsed),
            "Estimate how units sold moved with price",
            "A log-log regression with product and period effects measures the association "
            "between price and demand.",
            purpose="elasticity",
        )
    ]
    if profile.metric("average_price") is not None and profile.primary_date_column:
        tasks.append(
            RawTask(
                "analyze_trend", _with_filters(parsed, metric="average_price", grain="month"),
                "Trace the average selling price by month",
                "Show whether and when prices actually changed.",
                purpose="price_history", required=False,
            )
        )  # fmt: skip
    return tasks


def _ranking(parsed: ParsedQuestion, profile: DatasetProfile, intent: Intent) -> list[RawTask]:
    dimension = ranking_dimension(parsed, profile) or ""
    metric = primary_metric(parsed, profile, additive=True) or ""
    intent.dimensions = [dimension]
    intent.metrics = [metric]
    tasks = [
        RawTask(
            "analyze_dimension_performance",
            _with_filters(parsed, dimension=dimension, metric=metric, top_n=50),
            f"Rank {column_text(dimension)} values by size, growth, margin and stability",
            "Prioritising needs more than size: growth, margin and volatility are scored together.",
            purpose="ranking",
        )
    ]
    if parsed.horizon and profile.primary_date_column:
        tasks.append(
            RawTask(
                "forecast", _with_filters(parsed, metric=metric, horizon=parsed.horizon,
                                          grain=parsed.forecast_grain or "month"),
                f"Forecast {_label(profile, metric)} for the period in question",
                "The question is about a future period; the overall outlook gives the ranking context.",
                purpose="outlook", required=False,
            )
        )  # fmt: skip
    return tasks


def _segmentation(parsed: ParsedQuestion, profile: DatasetProfile, intent: Intent) -> list[RawTask]:
    metric = primary_metric(parsed, profile, additive=True) or ""
    intent.metrics = [metric]
    arguments: dict[str, Any] = {"metric": metric}
    if len(parsed.periods) == 1:
        arguments["period"] = parsed.periods[0]
    return [
        RawTask(
            "segment_customers",
            _with_filters(parsed, **arguments),
            "Segment customers by recency, frequency and spend",
            "RFM scoring separates the customers who matter most from those drifting away.",
            purpose="segments",
        )
    ]


def _recommendation(
    parsed: ParsedQuestion, profile: DatasetProfile, intent: Intent
) -> list[RawTask]:
    tasks = _root_cause(parsed, profile, intent)
    metric = primary_metric(parsed, profile, additive=True) or ""
    dimension = ranking_dimension(parsed, profile)
    if dimension:
        tasks.append(
            RawTask(
                "analyze_dimension_performance",
                _with_filters(parsed, dimension=dimension, metric=metric, top_n=50),
                f"Rank {column_text(dimension)} values by size, growth, margin and stability",
                "Shows where to concentrate effort.", purpose="ranking", required=False,
            )
        )  # fmt: skip
    tasks.append(
        RawTask(
            "forecast", _with_filters(parsed, metric=metric, horizon=3, grain="month"),
            f"Forecast {_label(profile, metric)} for the next 3 months",
            "Shows what happens if nothing changes.", purpose="outlook", required=False,
        )
    )  # fmt: skip
    semantic = profile.semantic
    if "units" in semantic and ("price" in semantic or "revenue" in semantic):
        tasks.append(
            RawTask(
                "calculate_elasticity", _with_filters(parsed),
                "Estimate how units sold moved with price",
                "Indicates whether pricing is a lever worth testing.",
                purpose="elasticity", required=False,
            )
        )  # fmt: skip
    if "customer" in semantic:
        tasks.append(
            RawTask(
                "segment_customers", _with_filters(parsed, metric=metric),
                "Segment customers by recency, frequency and spend",
                "Identifies customers worth protecting or winning back.",
                purpose="segments", required=False,
            )
        )  # fmt: skip
    return tasks


def _profile(parsed: ParsedQuestion, profile: DatasetProfile, intent: Intent) -> list[RawTask]:
    return [
        RawTask("inspect_dataset", {}, "Describe the dataset's structure and metrics",
                "The question is about the data itself.", purpose="dataset"),
        RawTask("profile_data", {}, "Check data quality",
                "Missing values and duplicates affect every later analysis.", purpose="data_quality",
                required=False),
    ]  # fmt: skip


_TEMPLATES = {
    IntentCategory.KPI: _kpi,
    IntentCategory.COMPARISON: _comparison,
    IntentCategory.TREND: _trend,
    IntentCategory.ANOMALY: _anomaly,
    IntentCategory.ROOT_CAUSE: _root_cause,
    IntentCategory.FORECAST: _forecast,
    IntentCategory.ELASTICITY: _elasticity,
    IntentCategory.RANKING: _ranking,
    IntentCategory.SEGMENTATION: _segmentation,
    IntentCategory.RECOMMENDATION: _recommendation,
    IntentCategory.PROFILE: _profile,
}

# Tools without whose evidence a question of this kind cannot be considered answered.
REQUIRED_TOOLS: dict[IntentCategory, tuple[str, ...]] = {
    IntentCategory.KPI: ("calculate_kpi",),
    IntentCategory.COMPARISON: ("compare_periods",),
    IntentCategory.TREND: ("analyze_trend",),
    IntentCategory.ANOMALY: ("detect_anomalies",),
    IntentCategory.ROOT_CAUSE: ("compare_periods", "analyze_revenue_decomposition"),
    IntentCategory.FORECAST: ("forecast",),
    IntentCategory.ELASTICITY: ("calculate_elasticity",),
    IntentCategory.RANKING: ("analyze_dimension_performance",),
    IntentCategory.SEGMENTATION: ("segment_customers",),
    IntentCategory.RECOMMENDATION: ("compare_periods",),
    IntentCategory.PROFILE: ("inspect_dataset",),
}
