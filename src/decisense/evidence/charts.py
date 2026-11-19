"""Chart specifications built from evidence.

A chart is a view of one evidence object: every number in `ChartSpec.data` is
copied from `Evidence.data`. There is no other source, so a chart cannot show a
value that was not calculated. The front end renders these specs; it never
decides what the numbers are.
"""

from __future__ import annotations

from typing import Any

from decisense.contracts.analysis import ChartSeries, ChartSpec
from decisense.contracts.evidence import Evidence
from decisense.evidence.formatting import GRAIN_ADJECTIVE, column_text, filters_text, period_text

MAX_BARS = 12
MAX_CONTRIBUTION_CHARTS = 2


def _spec(ev: Evidence, index: int, **fields: Any) -> ChartSpec:
    return ChartSpec(id=f"ch_{ev.id}_{index}", evidence_id=ev.id, **fields)


def _compare(ev: Evidence) -> list[ChartSpec]:
    d = ev.data
    if d["current_value"] is None or d["comparison_value"] is None:
        return []
    return [
        _spec(
            ev, 1, type="bar", title=ev.title, x_key="period", unit=d["unit"],
            series=[ChartSeries(key="value", label=d["label"])],
            data=[
                {"period": period_text(d["comparison_period"]["label"]), "value": d["comparison_value"]},
                {"period": period_text(d["current_period"]["label"]), "value": d["current_value"]},
            ],
        )
    ]  # fmt: skip


def _kpi(ev: Evidence) -> list[ChartSpec]:
    d = ev.data
    groups = [g for g in d.get("groups") or [] if g["value"] is not None]
    if len(groups) < 2:
        return []
    return [
        _spec(
            ev, 1, type="bar", title=ev.title, x_key="group", unit=d["unit"],
            series=[ChartSeries(key="value", label=d["label"])],
            data=[{"group": g["group"], "value": g["value"]} for g in groups[:MAX_BARS]],
        )
    ]  # fmt: skip


def _trend(ev: Evidence) -> list[ChartSpec]:
    d = ev.data
    points = [p for p in d["points"] if p["value"] is not None]
    if len(points) < 2:
        return []
    return [
        _spec(
            ev, 1, type="line", title=ev.title, x_key="period", unit=d["unit"],
            subtitle="The last period is incomplete." if d["last_period_partial"] else None,
            series=[ChartSeries(key="value", label=d["label"])],
            data=[{"period": p["label"], "value": p["value"]} for p in points],
        )
    ]  # fmt: skip


def _decomposition(ev: Evidence) -> list[ChartSpec]:
    d = ev.data
    charts: list[ChartSpec] = []
    now = period_text(d["current_period"]["label"])
    before = period_text(d["comparison_period"]["label"])
    scope = filters_text((ev.provenance.input if ev.provenance else {}).get("filters"))

    # Most informative dimensions first: where the top member is most over-represented.
    def over_index(dimension: dict[str, Any]) -> float:
        top = dimension["contributors"][0] if dimension["contributors"] else {}
        contribution, share = top.get("contribution_pct"), top.get("comparison_share_pct")
        return (contribution - share) if contribution is not None and share is not None else -1e9

    ranked = sorted(
        (x for x in d["by_dimension"] if x["member_count"] >= 2 and x["contributors"]),
        key=lambda x: -over_index(x),
    )
    for dimension in ranked[:MAX_CONTRIBUTION_CHARTS]:
        charts.append(
            _spec(
                ev, len(charts) + 1, type="contribution",
                title=f"Change in {d['label'].lower()} by {column_text(dimension['dimension'])}",
                subtitle=f"{now} vs {before}{scope}", x_key="member", unit=d["unit"],
                series=[ChartSeries(key="change", label=f"Change in {d['label'].lower()}")],
                data=[
                    {
                        "member": c["member"],
                        "change": c["absolute_change"],
                        "contribution_pct": c["contribution_pct"],
                    }
                    for c in dimension["contributors"][:MAX_BARS]
                ],
            )
        )  # fmt: skip
    bridge = d.get("price_volume")
    if bridge:
        charts.append(
            _spec(
                ev, len(charts) + 1, type="waterfall", title="Price / volume / mix bridge",
                subtitle=f"{before} to {now}{scope}", x_key="step", unit=d["unit"],
                series=[ChartSeries(key="value", label="Revenue")],
                data=[
                    {"step": before, "value": d["comparison_value"], "kind": "total"},
                    {"step": "Volume", "value": bridge["volume_effect"], "kind": "delta"},
                    {"step": "Mix", "value": bridge["mix_effect"], "kind": "delta"},
                    {"step": "Price", "value": bridge["price_effect"], "kind": "delta"},
                    {"step": now, "value": d["current_value"], "kind": "total"},
                ],
            )
        )  # fmt: skip
    return charts


def _anomalies(ev: Evidence) -> list[ChartSpec]:
    d = ev.data
    flagged = {a["label"]: a for a in d["anomalies"]}
    return [
        _spec(
            ev, 1, type="line", title=ev.title, x_key="period", unit="number",
            subtitle=f"{d['anomaly_count']} unusual {d['grain']}(s) highlighted",
            series=[
                ChartSeries(key="value", label=d["label"]),
                ChartSeries(key="anomaly", label="Unusual", role="highlight"),
            ],
            data=[
                {
                    "period": p["label"],
                    "value": p["value"],
                    "anomaly": p["value"] if p["label"] in flagged else None,
                    "expected": flagged[p["label"]]["expected"] if p["label"] in flagged else None,
                }
                for p in d["series"]
            ],
        )
    ]  # fmt: skip


def _performance(ev: Evidence) -> list[ChartSpec]:
    d = ev.data
    if len(d["members"]) < 2:
        return []
    return [
        _spec(
            ev, 1, type="bar", title=ev.title, x_key="member", unit="number",
            subtitle=(
                f"Composite score, {period_text(d['current_period']['label'])} "
                f"vs {period_text(d['comparison_period']['label'])}"
            ),
            series=[ChartSeries(key="score", label="Score (0-100)")],
            data=[
                {"member": m["member"], "score": m["score"], "value": m["value"], "growth_pct": m["growth_pct"]}
                for m in d["members"][:MAX_BARS]
            ],
        )
    ]  # fmt: skip


def _segments(ev: Evidence) -> list[ChartSpec]:
    d = ev.data
    return [
        _spec(
            ev, 1, type="bar", title="Customer segments: share of customers and of value",
            x_key="segment", unit="share",
            series=[
                ChartSeries(key="customer_share", label="Share of customers"),
                ChartSeries(key="value_share", label=f"Share of {d['metric']}", role="comparison"),
            ],
            data=[
                {"segment": s["segment"], "customer_share": s["customer_share"], "value_share": s["value_share"]}
                for s in d["segments"]
            ],
        )
    ]  # fmt: skip


def _forecast(ev: Evidence) -> list[ChartSpec]:
    d = ev.data
    history = [{"period": p["label"], "actual": p["value"]} for p in d["history"]]
    future = [
        {
            "period": p["label"],
            "forecast": p["value"],
            "lower_80": p["lower_80"],
            "upper_80": p["upper_80"],
            "lower_95": p["lower_95"],
            "upper_95": p["upper_95"],
        }
        for p in d["forecast"]
    ]
    return [
        _spec(
            ev, 1, type="forecast", title=ev.title, x_key="period", unit=d["unit"],
            subtitle=f"{GRAIN_ADJECTIVE[d['grain']].capitalize()} history and forecast; model: {d['selected_model']}",
            series=[
                ChartSeries(key="actual", label="Actual"),
                ChartSeries(key="forecast", label="Forecast", role="forecast"),
                ChartSeries(key="lower_80", label="80% interval, lower", role="lower"),
                ChartSeries(key="upper_80", label="80% interval, upper", role="upper"),
                ChartSeries(key="lower_95", label="95% interval, lower", role="lower"),
                ChartSeries(key="upper_95", label="95% interval, upper", role="upper"),
            ],
            data=history + future,
        )
    ]  # fmt: skip


def _elasticity(ev: Evidence) -> list[ChartSpec]:
    d = ev.data
    if len(d["by_entity"]) < 2:
        return []
    return [
        _spec(
            ev, 1, type="bar",
            title=f"Estimated price elasticity by {column_text(d['entity_column'] or 'series')}",
            subtitle="More negative means more price-sensitive. Estimates are associations, not causal effects.",
            x_key="entity", unit="number",
            series=[ChartSeries(key="elasticity", label="Elasticity")],
            data=[
                {"entity": e["entity"], "elasticity": e["elasticity"], "p_value": e["p_value"]}
                for e in d["by_entity"][:MAX_BARS]
            ],
        )
    ]  # fmt: skip


_BUILDERS = {
    "compare_periods": _compare,
    "calculate_kpi": _kpi,
    "analyze_trend": _trend,
    "analyze_revenue_decomposition": _decomposition,
    "detect_anomalies": _anomalies,
    "analyze_dimension_performance": _performance,
    "segment_customers": _segments,
    "forecast": _forecast,
    "calculate_elasticity": _elasticity,
}


def charts_from_evidence(evidence: Evidence) -> list[ChartSpec]:
    if evidence.provenance is None:
        return []
    builder = _BUILDERS.get(evidence.provenance.tool)
    return builder(evidence) if builder else []
