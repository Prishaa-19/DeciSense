"""Findings: sentences rendered by code from one piece of evidence.

No language model is involved. Every number in a statement is formatted from a
value in the evidence it cites, which is why these statements pass the
grounding checks by construction. Each finding also carries `facts`: the same
values in structured form, so the decision rules never have to parse prose.

Claim types
    FACT       an observed or calculated value
    INFERENCE  a statistical estimate, or a conclusion drawn from several facts
    FORECAST   a model prediction
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from decisense.contracts.evidence import ClaimType, Evidence, Finding
from decisense.evidence.formatting import (
    GRAIN_ADJECTIVE,
    coefficient,
    column_text,
    count_noun,
    filters_text,
    join_names,
    member_text,
    p_value_text,
    pct,
    period_text,
    share_pct,
    signed,
    value_text,
)

ANOMALY_CAVEAT = "An anomaly marks an unusual value; it does not explain what caused it."
FORECAST_CAVEAT = "A forecast assumes that past patterns continue; it is an estimate, not a fact."
MOMENTUM_CAVEAT = "The forecast may not reflect the recent change in level."
MOMENTUM_GAP_POINTS = 5.0  # forecast vs recent year-over-year change, in percentage points
OVER_INDEX_POINTS = 15.0  # contribution exceeds prior share by this many points => concentrated
CONCENTRATION_MIN_CONTRIBUTION = 40.0
_METHOD_TEXT = {
    "zscore": "z-score",
    "iqr": "interquartile range",
    "rolling": "rolling median",
    "seasonal_residual": "seasonal decomposition",
}


class FindingIds:
    """Sequential ids (f_1, f_2, ...) unique within one analysis."""

    def __init__(self, start: int = 0) -> None:
        self._count = start

    def next(self) -> str:
        self._count += 1
        return f"f_{self._count}"


Builder = Callable[[Evidence, str, FindingIds], list[Finding]]


def _arguments(ev: Evidence) -> dict[str, Any]:
    return ev.provenance.input if ev.provenance else {}


def _scope(ev: Evidence) -> str:
    return filters_text(_arguments(ev).get("filters"))


def _finding(
    ids: FindingIds,
    ev: Evidence,
    kind: ClaimType,
    topic: str,
    statement: str,
    *,
    importance: float,
    facts: dict[str, Any] | None = None,
    caveats: list[str] | None = None,
    derived_from: list[str] | None = None,
) -> Finding:
    return Finding(
        id=ids.next(),
        type=kind,
        statement=statement,
        evidence_ids=[ev.id],
        derived_from=derived_from or [],
        importance=importance,
        topic=topic,
        facts=facts or {},
        caveats=caveats or [],
    )


# --------------------------------------------------------------------------- comparison / KPI


def _compare_periods(ev: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    d = ev.data
    unit, label = d["unit"], d["label"]
    current_label, comparison_label = d["current_period"]["label"], d["comparison_period"]["label"]
    now, before = period_text(current_label), period_text(comparison_label)
    current, previous = d["current_value"], d["comparison_value"]
    change, change_pct = d["absolute_change"], d["percentage_change"]
    subject = f"{label}{_scope(ev)}"

    if current is None or previous is None or change is None:
        statement = f"{subject} could not be compared: it has no value in {now if current is None else before}."
    elif change == 0:
        statement = f"{subject} was {value_text(current, unit)} in {now}, unchanged from {before}."
    else:
        word = "up" if change > 0 else "down"
        if unit == "percent":
            move = f"{word} {abs(change):.1f} percentage points"
        elif change_pct is None:
            move = f"{word} {value_text(abs(change), unit)}"
        else:
            move = f"{word} {pct(abs(change_pct))} ({signed(change, unit)})"
        statement = (
            f"{subject} was {value_text(current, unit)} in {now}, {move} "
            f"from {value_text(previous, unit)} in {before}."
        )
    return [
        _finding(
            ids,
            ev,
            ClaimType.FACT,
            "period_change",
            statement,
            importance=0.7 if purpose == "yoy_check" else 0.95,
            facts={
                "purpose": purpose or "primary_comparison",
                "metric": d["metric"],
                "label": label,
                "unit": unit,
                "current_period": current_label,
                "comparison_period": comparison_label,
                "current_value": current,
                "comparison_value": previous,
                "absolute_change": change,
                "percentage_change": change_pct,
                "direction": d["direction"],
                "filters": _arguments(ev).get("filters") or [],
            },
            caveats=list(d.get("notes", [])),
        )
    ]


def _calculate_kpi(ev: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    d = ev.data
    unit, label = d["unit"], d["label"]
    period = d.get("period")
    when = (
        f" in {period_text(period['label'])}"
        if period
        else " over the whole period covered by the data"
    )
    facts = {
        "purpose": purpose,
        "metric": d["metric"],
        "label": label,
        "unit": unit,
        "value": d["value"],
        "period": period["label"] if period else None,
        "group_by": d.get("group_by"),
    }
    findings = [
        _finding(
            ids,
            ev,
            ClaimType.FACT,
            "kpi",
            f"{label}{_scope(ev)}{when} was {value_text(d['value'], unit)}.",
            importance=0.9,
            facts=facts,
            caveats=[n for n in d.get("notes", []) if "Showing the top" not in n],
        )
    ]
    groups = d.get("groups") or []
    if groups:
        shown = [
            f"{g['group']} {value_text(g['value'], unit)}"
            + (f" ({share_pct(g['share'])})" if g.get("share") is not None else "")
            for g in groups[:5]
        ]
        more = " (largest five shown)" if len(groups) > 5 or d.get("groups_truncated") else ""
        findings.append(
            _finding(
                ids,
                ev,
                ClaimType.FACT,
                "kpi_breakdown",
                f"{label}{_scope(ev)}{when} by {column_text(d['group_by'])}{more}: "
                + "; ".join(shown)
                + ".",
                importance=0.8,
                facts={**facts, "groups": groups[:10]},
            )
        )
    return findings


# --------------------------------------------------------------------------- trend


def _analyze_trend(ev: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    d = ev.data
    unit, label, grain = d["unit"], d["label"], d["grain"]
    subject = f"{GRAIN_ADJECTIVE[grain].capitalize()} {label.lower()}{_scope(ev)}"
    n = d["n_periods"]
    facts = {
        "purpose": purpose,
        "metric": d["metric"],
        "label": label,
        "unit": unit,
        "grain": grain,
        "n_periods": n,
        "trend_direction": d["trend_direction"],
        "total_change_pct": d["total_change_pct"],
        "slope_p_value": d["slope_p_value"],
        "first_value": d["first_value"],
        "last_value": d["last_value"],
    }
    if n < 2 or d["first_value"] is None or d["last_value"] is None:
        return [
            _finding(
                ids, ev, ClaimType.FACT, "trend",
                f"{subject} has too few complete {grain}s ({n}) to describe a trend.",
                importance=0.4, facts=facts, caveats=list(d.get("notes", [])),
            )
        ]  # fmt: skip

    def when(point_label: str) -> str:
        return period_text(point_label)

    sentence = (
        f"{subject} went from {value_text(d['first_value'], unit)} in {when(d['first_label'])} "
        f"to {value_text(d['last_value'], unit)} in {when(d['last_label'])}"
    )
    details = []
    if d["total_change_pct"] is not None:
        details.append(f"{pct(d['total_change_pct'], with_sign=True)} overall")
    if d["average_period_growth_pct"] is not None:
        details.append(
            f"{pct(d['average_period_growth_pct'], with_sign=True)} per {grain} on average"
        )
    if details:
        sentence += " (" + ", ".join(details) + ")"
    sentence += f" over {n} complete {grain}s."

    direction = d["trend_direction"]
    if direction in ("increasing", "decreasing"):
        word = "upward" if direction == "increasing" else "downward"
        sentence += (
            f" The {word} trend is statistically significant ({p_value_text(d['slope_p_value'])})."
        )
    elif direction == "flat":
        sentence += " There is no statistically significant upward or downward trend" + (
            f" ({p_value_text(d['slope_p_value'])})." if d["slope_p_value"] is not None else "."
        )
    peak, trough = d.get("peak"), d.get("trough")
    if peak and trough and peak["label"] != trough["label"]:
        sentence += (
            f" The highest {grain} was {when(peak['label'])} ({value_text(peak['value'], unit)}) "
            f"and the lowest was {when(trough['label'])} ({value_text(trough['value'], unit)})."
        )
    return [
        _finding(
            ids, ev, ClaimType.FACT, "trend", sentence,
            importance=0.6 if purpose == "trend_context" else 0.9,
            facts=facts, caveats=list(d.get("notes", [])),
        )
    ]  # fmt: skip


# --------------------------------------------------------------------------- decomposition


def _decomposition(ev: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    d = ev.data
    unit, label = d["unit"], d["label"]
    total = d["total_change"]
    current_label, comparison_label = d["current_period"]["label"], d["comparison_period"]["label"]
    before = period_text(comparison_label)
    filters = _arguments(ev).get("filters") or []
    scope = _scope(ev)
    lead = scope.strip()
    prefix = f"{lead[0].upper()}{lead[1:]}, by " if lead else "By "
    verb = "decline" if total < 0 else "increase"
    moved = "fell" if total < 0 else "rose"
    findings: list[Finding] = []
    if total == 0:
        return findings

    for dimension in d["by_dimension"]:
        contributors = dimension["contributors"]
        if dimension["member_count"] < 2 or not contributors:
            continue
        top = contributors[0]
        contribution = top.get("contribution_pct")
        if contribution is None or contribution <= 0:
            continue
        name = column_text(dimension["dimension"])
        top_name = member_text(dimension["dimension"], top["member"])
        prior_share = top.get("comparison_share_pct")
        over_index = contribution - prior_share if prior_share is not None else None
        concentrated = (
            over_index is not None
            and over_index >= OVER_INDEX_POINTS
            and contribution >= CONCENTRATION_MIN_CONTRIBUTION
        )
        if dimension["member_count"] > 6:
            leaders = [
                f"{member_text(dimension['dimension'], c['member'])} ({pct(c['contribution_pct'])})"
                for c in contributors[:3]
                if c.get("contribution_pct") and c["contribution_pct"] > 0
            ]
            statement = (
                f"{prefix}{name}, the largest shares of the {verb} in {label.lower()} belong to "
                f"{join_names(leaders)}."
            )
        elif contribution > 100:
            statement = (
                f"{prefix}{name}, {top_name} {moved} by "
                f"{value_text(abs(top['absolute_change']), unit)}, more than the total {verb} of "
                f"{value_text(abs(total), unit)}; other {name} values moved the other way."
            )
        elif concentrated:
            statement = (
                f"{prefix}{name}, {top_name} accounts for {pct(contribution)} of the {verb} in "
                f"{label.lower()} ({signed(top['absolute_change'], unit)}), although it made up only "
                f"{pct(prior_share)} of {label.lower()} in {before}."
            )
        else:
            statement = (
                f"{prefix}{name}, the {verb} is spread roughly in line with size: {top_name} "
                f"accounts for {pct(contribution)} of it"
                + (
                    f" and made up {pct(prior_share)} of {label.lower()} in {before}."
                    if prior_share is not None
                    else "."
                )
            )
        findings.append(
            _finding(
                ids,
                ev,
                ClaimType.FACT,
                "contribution",
                statement,
                importance=(0.88 if concentrated else 0.5) - (0.03 if filters else 0.0),
                facts={
                    "purpose": purpose,
                    "metric": d["metric"],
                    "label": label,
                    "unit": unit,
                    "dimension": dimension["dimension"],
                    "member_count": dimension["member_count"],
                    "top_member": top["member"],
                    "top_contribution_pct": contribution,
                    "top_absolute_change": top["absolute_change"],
                    "top_percentage_change": top.get("percentage_change"),
                    "top_comparison_share_pct": prior_share,
                    "over_index_points": over_index,
                    "concentrated": concentrated,
                    "top_members": [
                        {k: c.get(k) for k in ("member", "absolute_change", "contribution_pct")}
                        for c in contributors[:5]
                    ],
                    "total_change": total,
                    "current_period": current_label,
                    "comparison_period": comparison_label,
                    "filters": filters,
                    "is_drill_down": bool(filters),
                },
            )
        )

    bridge = d.get("price_volume")
    if bridge:
        fact = _finding(
            ids,
            ev,
            ClaimType.FACT,
            "price_volume_mix",
            f"Price/volume/mix bridge{scope}: of the {signed(bridge['total_change'], unit)} change in "
            f"revenue, volume accounts for {signed(bridge['volume_effect'], unit)}"
            f"{_share(bridge['volume_share_pct'])}, mix for {signed(bridge['mix_effect'], unit)}"
            f"{_share(bridge['mix_share_pct'])} and price for {signed(bridge['price_effect'], unit)}"
            f"{_share(bridge['price_share_pct'])}. The average selling price was "
            f"{value_text(bridge['current_avg_price'], unit)} against "
            f"{value_text(bridge['comparison_avg_price'], unit)}.",
            importance=0.75,
            facts={"purpose": purpose, **{k: bridge[k] for k in bridge if k != "price_definition"}},
        )
        price_share = abs(bridge["price_share_pct"] or 0.0)
        if price_share < 20:
            driver = "volume_mix"
            text = (
                "The change comes mainly from the number of units sold and the mix of what was "
                "sold, not from price changes."
            )
        elif price_share >= 60:
            driver = "price"
            text = "The change comes mainly from prices rather than from the number of units sold."
        else:
            driver = "both"
            text = "Both prices and the number and mix of units sold contributed materially to the change."
        findings.append(fact)
        # Inside a drill-down the overall reading has already been stated once.
        findings += [] if purpose == "drill_down" else [
            _finding(
                ids, ev, ClaimType.INFERENCE, "price_volume_driver", text,
                importance=0.7, facts={"driver": driver, "price_share_pct": bridge["price_share_pct"]},
                derived_from=[fact.id],
            ),
        ]  # fmt: skip
    return findings


def _share(value: float | None) -> str:
    return f" ({pct(value)})" if value is not None else ""


# --------------------------------------------------------------------------- anomalies


def _detect_anomalies(ev: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    d = ev.data
    grain, label = d["grain"], d["label"]
    method = _METHOD_TEXT.get(d["method"], d["method"])
    anomalies = d["anomalies"]
    facts = {
        "purpose": purpose,
        "metric": d["metric"],
        "grain": grain,
        "method": d["method"],
        "count": d["anomaly_count"],
        "anomalies": [
            {k: a.get(k) for k in ("label", "period_start", "direction", "deviation_pct", "score")}
            for a in anomalies
        ],
    }
    subject = f"{GRAIN_ADJECTIVE[grain]} {label.lower()}{_scope(ev)}"
    if not anomalies:
        return [
            _finding(
                ids, ev, ClaimType.FACT, "anomaly",
                f"No unusual {grain}s were found in {subject} across {d['n_periods']} {grain}s "
                f"({method} method).",
                importance=0.35, facts=facts,
            )
        ]  # fmt: skip
    described = []
    for a in anomalies[:3]:
        side = "above" if a["direction"] == "high" else "below"
        size = (
            f"{pct(abs(a['deviation_pct']))} {side} its expected level"
            if a.get("deviation_pct") is not None
            else f"{side} its expected level"
        )
        described.append(
            f"{period_text(a['label'])} was {size} "
            f"({value_text(a['value'], 'number')} against {value_text(a['expected'], 'number')})"
        )
    count = d["anomaly_count"]
    more = f" The {len(described)} largest are listed." if count > len(described) else ""
    return [
        _finding(
            ids, ev, ClaimType.FACT, "anomaly",
            f"{count} unusual {grain}{'s' if count != 1 else ''} found in {subject} "
            f"({method} method): " + "; ".join(described) + "." + more,
            importance=0.8 if purpose != "anomaly_scan" else 0.55,
            facts=facts, caveats=[ANOMALY_CAVEAT],
        )
    ]  # fmt: skip


# --------------------------------------------------------------------------- ranking / segments


def _dimension_performance(ev: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    d = ev.data
    label = d["label"]
    name = column_text(d["dimension"])
    members = d["members"]
    now = period_text(d["current_period"]["label"])
    before = period_text(d["comparison_period"]["label"])
    weights = d["score_weights"]
    parts = join_names([f"{k} ({share_pct(v)})" for k, v in weights.items()])

    def describe(m: dict[str, Any]) -> str:
        text = f"{m['member']} (score {m['score']:.1f}; {label.lower()} {value_text(m['value'], 'number')}"
        if m.get("growth_pct") is not None:
            text += f", {pct(m['growth_pct'], with_sign=True)}"
        if m.get("margin_pct") is not None:
            text += f", margin {pct(m['margin_pct'])}"
        return text + ")"

    def slim(m: dict[str, Any]) -> dict[str, Any]:
        return {
            k: m.get(k)
            for k in (
                "member",
                "rank",
                "score",
                "value",
                "share",
                "growth_pct",
                "margin_pct",
                "volatility",
            )
        }

    facts = {
        "purpose": purpose,
        "dimension": d["dimension"],
        "metric": d["metric"],
        "label": label,
        "current_period": d["current_period"]["label"],
        "comparison_period": d["comparison_period"]["label"],
        "member_count": d["member_count"],
        "score_weights": weights,
        "top": [slim(m) for m in members[:5]],
        "bottom": [slim(m) for m in members[-3:]] if len(members) > 5 else [],
    }
    findings = [
        _finding(
            ids, ev, ClaimType.FACT, "ranking",
            f"Ranking {d['member_count']} {name} values{_scope(ev)} for {now} against {before} on a "
            f"score that weights {parts}: the highest are "
            + join_names([describe(m) for m in members[:3]]) + ".",
            importance=0.9, facts=facts, caveats=list(d.get("notes", [])),
        )
    ]  # fmt: skip
    if len(members) > 5 and len(members) == d["member_count"]:
        findings.append(
            _finding(
                ids, ev, ClaimType.FACT, "ranking_bottom",
                f"The lowest-scoring {name} values are "
                + join_names([describe(m) for m in reversed(members[-3:])]) + ".",
                importance=0.7, facts=facts,
            )
        )  # fmt: skip
    return findings


def _segment_customers(ev: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    d = ev.data
    segments = d["segments"]
    metric = d["metric"]
    ordered = sorted(segments, key=lambda s: (-s["value_share"], s["segment"]))
    listed = [
        f"{s['segment']}: {s['customer_count']:,} customers ({share_pct(s['customer_share'])}) "
        f"with {share_pct(s['value_share'])} of {metric}"
        for s in ordered[:4]
    ]
    facts = {
        "purpose": purpose,
        "metric": metric,
        "customer_count": d["customer_count"],
        "segments": {s["segment"]: s for s in segments},
        "top_decile_value_share": d["top_decile_value_share"],
        "top_10_customers_value_share": d["top_10_customers_value_share"],
        "repeat_customer_rate": d["repeat_customer_rate"],
    }
    return [
        _finding(
            ids, ev, ClaimType.FACT, "segments",
            f"{d['customer_count']:,} customers{_scope(ev)} were scored on recency, frequency and "
            f"spend as of {d['as_of_date']}. " + "; ".join(listed) + ".",
            importance=0.9, facts=facts, caveats=list(d.get("notes", [])),
        ),
        _finding(
            ids, ev, ClaimType.FACT, "customer_concentration",
            f"The top 10% of customers generate {share_pct(d['top_decile_value_share'])} of {metric}, "
            f"and the 10 largest customers generate {share_pct(d['top_10_customers_value_share'])}. "
            f"{share_pct(d['repeat_customer_rate'])} of customers bought on more than one day.",
            importance=0.75, facts=facts,
        ),
    ]  # fmt: skip


# --------------------------------------------------------------------------- forecast


def _forecast(ev: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    d = ev.data
    unit, label, grain, horizon = d["unit"], d["label"], d["grain"], d["horizon"]
    points = d["forecast"]
    first, last = points[0], points[-1]
    additive_total = "on average" if d.get("total_is_average") else "in total"
    span = (
        period_text(first["label"])
        if horizon == 1
        else f"{period_text(first['label'])} to {period_text(last['label'])}"
    )
    statement = f"{label}{_scope(ev)} is forecast at {value_text(d['forecast_total'], unit)} {additive_total} for {span}"
    if 1 < horizon <= 6:
        statement += (
            " ("
            + "; ".join(
                f"{period_text(p['label'])}: {value_text(p['value'], unit)}" for p in points
            )
            + ")"
        )
    statement += (
        f". The 80% prediction interval for {period_text(first['label'])} is "
        f"{value_text(first['lower_80'], unit)} to {value_text(first['upper_80'], unit)}."
    )
    table = {row["model"]: row for row in d["backtests"]}
    selected, naive = table[d["selected_model"]], table.get("naive")
    evaluated = sum(1 for row in d["backtests"] if row["status"] == "ok")
    facts = {
        "purpose": purpose,
        "metric": d["metric"],
        "label": label,
        "unit": unit,
        "grain": grain,
        "horizon": horizon,
        "selected_model": d["selected_model"],
        "forecast_total": d["forecast_total"],
        "first_period": first,
        "last_period": last,
        "prior_equivalent_total": d["prior_equivalent_total"],
        "change_vs_prior_pct": d["change_vs_prior_pct"],
        "year_ago_equivalent_total": d["year_ago_equivalent_total"],
        "change_vs_year_ago_pct": d["change_vs_year_ago_pct"],
        "skill_vs_naive_pct": d["skill_vs_naive_pct"],
        "selected_smape": selected.get("smape"),
        "n_history": d["n_history"],
    }
    caveats = [FORECAST_CAVEAT, *d.get("notes", [])]
    findings = [
        _finding(
            ids,
            ev,
            ClaimType.FORECAST,
            "forecast",
            statement,
            importance=0.95,
            facts=facts,
            caveats=caveats,
        )
    ]

    comparisons = []
    if d["change_vs_prior_pct"] is not None and d["prior_equivalent_total"] is not None:
        comparisons.append(
            f"{pct(d['change_vs_prior_pct'], with_sign=True)} against the previous "
            f"{count_noun(horizon, grain)} ({value_text(d['prior_equivalent_total'], unit)})"
        )
    repeats_last_year = d["selected_model"] == "seasonal_naive"
    if (
        d["change_vs_year_ago_pct"] is not None
        and d["year_ago_equivalent_total"] is not None
        and not repeats_last_year
    ):
        comparisons.append(
            f"{pct(d['change_vs_year_ago_pct'], with_sign=True)} against the same period a year "
            f"earlier ({value_text(d['year_ago_equivalent_total'], unit)})"
        )
    if comparisons:
        findings.append(
            _finding(
                ids, ev, ClaimType.FORECAST, "forecast_comparison",
                "The forecast is " + " and ".join(comparisons) + "."
                + (
                    " The selected model repeats the values of the same period a year earlier."
                    if repeats_last_year
                    else ""
                ),
                importance=0.8, facts=facts, caveats=[FORECAST_CAVEAT],
            )
        )  # fmt: skip

    recent, ahead = d.get("recent_change_vs_year_ago_pct"), d["change_vs_year_ago_pct"]
    if recent is not None and ahead is not None and abs(ahead - recent) >= MOMENTUM_GAP_POINTS:
        side = "below" if recent < 0 else "above"
        lean = "optimistic" if ahead > recent else "pessimistic"
        findings.append(
            _finding(
                ids, ev, ClaimType.INFERENCE, "forecast_momentum",
                f"Over the last {count_noun(horizon, grain)}, {label.lower()} was {pct(abs(recent))} "
                f"{side} the same period a year earlier, a change in level the forecast does not "
                f"fully reflect. The forecast may therefore be {lean}.",
                importance=0.85,
                facts={"recent_change_vs_year_ago_pct": recent, "forecast_change_vs_year_ago_pct": ahead, "lean": lean},
                caveats=[MOMENTUM_CAVEAT],
            )
        )  # fmt: skip

    selection = (
        f"{evaluated} forecasting models were backtested on {selected['n_folds']} rolling folds and "
        f"'{d['selected_model']}' was selected (mean absolute error "
        f"{value_text(selected['mae'], unit)}"
    )
    skill = d["skill_vs_naive_pct"]
    if (
        naive
        and naive.get("mae") is not None
        and d["selected_model"] != "naive"
        and skill is not None
    ):
        selection += f" against {value_text(naive['mae'], unit)} for the naive baseline, "
        selection += f"{pct(abs(skill))} {'lower' if skill >= 0 else 'higher'}"
    selection += ")."
    findings.append(
        _finding(
            ids, ev, ClaimType.FACT, "model_selection", selection,
            importance=0.6, facts=facts, caveats=[d["interval_method"]],
        )
    )  # fmt: skip
    return findings


# --------------------------------------------------------------------------- models


def _elasticity(ev: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    d = ev.data
    estimate, kind = d["elasticity"], d["interpretation"]
    entity = column_text(d["entity_column"]) if d.get("entity_column") else "series"
    facts = {
        "purpose": purpose,
        "elasticity": estimate,
        "ci_low": d["ci_low"],
        "ci_high": d["ci_high"],
        "p_value": d["p_value"],
        "interpretation": kind,
        "n_obs": d["n_obs"],
        "n_entities": d["n_entities"],
        "price_variation_pct": d["price_variation_pct"],
        "by_entity": d["by_entity"],
        "entity_column": d.get("entity_column"),
    }
    caveats = [d["causal_warning"], *d.get("notes", [])]
    direction = "fewer" if estimate < 0 else "more"
    main = _finding(
        ids, ev, ClaimType.INFERENCE, "elasticity",
        f"The estimated price elasticity of demand{_scope(ev)} is {estimate:.2f} (95% confidence "
        f"interval {d['ci_low']:.2f} to {d['ci_high']:.2f}; {p_value_text(d['p_value'])}), from "
        f"{d['n_obs']:,} {d['grain']}ly observations across {count_noun(d['n_entities'], entity + ' value')}: "
        f"a 1% higher price is associated with about {abs(estimate):.2f}% {direction} units sold.",
        importance=0.95, facts=facts, caveats=caveats,
    )  # fmt: skip
    meaning = {
        "elastic": (
            "Demand looks price-elastic: units moved more than proportionally with price, so "
            "revenue tended to be higher when prices were lower."
        ),
        "inelastic": (
            "Demand looks price-inelastic: units moved less than proportionally with price, so "
            "revenue tended to be higher when prices were higher."
        ),
        "unit_elastic": (
            "Demand looks close to unit-elastic: units moved roughly in proportion to price, so "
            "revenue was largely insensitive to moderate price changes."
        ),
        "not_significant": (
            "No statistically reliable relationship between price and units sold was found; this "
            "data cannot tell whether price changes went with changes in demand."
        ),
        "positive_unexpected": (
            "Units sold were higher when prices were higher. That pattern usually reflects "
            "something else moving both, such as seasonal demand, not a preference for higher prices."
        ),
    }[kind]
    findings = [
        main,
        _finding(
            ids, ev, ClaimType.INFERENCE, "elasticity_interpretation", meaning,
            importance=0.85, facts=facts, caveats=caveats[:1], derived_from=[main.id],
        ),
    ]  # fmt: skip
    reliable = [e for e in d["by_entity"] if e["p_value"] < 0.05 and e["elasticity"] < 0]
    if len(reliable) >= 2:
        most = join_names([f"{e['entity']} ({e['elasticity']:.2f})" for e in reliable[:3]])
        least = join_names([f"{e['entity']} ({e['elasticity']:.2f})" for e in reliable[-2:]])
        findings.append(
            _finding(
                ids, ev, ClaimType.INFERENCE, "elasticity_by_entity",
                f"Among {entity} values with a statistically reliable estimate, the most "
                f"price-sensitive are {most}; the least are {least}.",
                importance=0.7,
                facts={"most_sensitive": reliable[:3], "least_sensitive": reliable[-2:]},
                caveats=["Estimates for individual values rest on fewer observations and are less precise."],
                derived_from=[main.id],
            )
        )  # fmt: skip
    return findings


def _regression(ev: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    d = ev.data
    terms = [c for c in d["coefficients"] if c["term"] != "intercept"]
    shown = [
        f"{c['term']} {coefficient(c['estimate'])} ({p_value_text(c['p_value'])}"
        + ("" if c["significant"] else ", not statistically significant")
        + ")"
        for c in terms[:4]
    ]
    return [
        _finding(
            ids, ev, ClaimType.INFERENCE, "regression",
            f"In a regression of {column_text(d['target'])} on {join_names([column_text(f) for f in d['features']])}"
            f"{_scope(ev)} ({d['n_obs']:,} observations, R-squared {d['r_squared']:.2f}), the estimated "
            "coefficients are: " + "; ".join(shown) + ".",
            importance=0.85,
            facts={"purpose": purpose, "target": d["target"], "r_squared": d["r_squared"], "coefficients": terms},
            caveats=[d["causal_warning"], *d.get("notes", [])],
        )
    ]  # fmt: skip


# --------------------------------------------------------------------------- dataset / SQL


def _inspect_dataset(ev: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    d = ev.data
    coverage = d.get("date_range")
    covering = f", covering {coverage['start'][:10]} to {coverage['end'][:10]}" if coverage else ""
    metrics = join_names([m["label"] for m in d["metrics"][:8]])
    return [
        _finding(
            ids, ev, ClaimType.FACT, "dataset",
            f"The dataset '{d['name']}' has {d['row_count']:,} rows and {len(d['columns'])} columns"
            f"{covering}. Metrics that can be calculated from it include {metrics}.",
            importance=0.6,
            facts={"purpose": purpose, "row_count": d["row_count"], "metrics": [m["name"] for m in d["metrics"]]},
            caveats=list(d.get("notes", [])),
        )
    ]  # fmt: skip


def _profile_data(ev: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    d = ev.data
    incomplete = [c for c in d["columns"] if c["missing_count"] > 0]
    quality = (
        "No column has missing values."
        if not incomplete
        else "Columns with missing values: "
        + join_names([f"{c['name']} ({pct(c['missing_pct'])})" for c in incomplete[:5]])
        + "."
    )
    return [
        _finding(
            ids, ev, ClaimType.FACT, "data_quality",
            f"The data has {d['row_count']:,} rows, of which {d['duplicate_row_count']:,} are exact "
            f"duplicates of another row. {quality}",
            importance=0.6, facts={"purpose": purpose, "warnings": d.get("warnings", [])},
            caveats=list(d.get("warnings", [])),
        )
    ]  # fmt: skip


def _run_sql(ev: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    d = ev.data
    return [
        _finding(
            ids, ev, ClaimType.FACT, "query",
            f"A custom query returned {d['row_count']:,} row(s)"
            + (" (more rows exist than are shown)." if d["truncated"] else "."),
            importance=0.6, facts={"purpose": purpose, "columns": d["columns"], "rows": d["rows"][:20]},
        )
    ]  # fmt: skip


_BUILDERS: dict[str, Builder] = {
    "compare_periods": _compare_periods,
    "calculate_kpi": _calculate_kpi,
    "analyze_trend": _analyze_trend,
    "analyze_revenue_decomposition": _decomposition,
    "detect_anomalies": _detect_anomalies,
    "analyze_dimension_performance": _dimension_performance,
    "segment_customers": _segment_customers,
    "forecast": _forecast,
    "calculate_elasticity": _elasticity,
    "run_regression": _regression,
    "inspect_dataset": _inspect_dataset,
    "profile_data": _profile_data,
    "run_sql": _run_sql,
}


def findings_from_evidence(evidence: Evidence, purpose: str, ids: FindingIds) -> list[Finding]:
    """Render the findings one piece of evidence supports."""
    if evidence.provenance is None:
        return []
    builder = _BUILDERS.get(evidence.provenance.tool)
    return builder(evidence, purpose, ids) if builder else []
