"""Decision rules: validated findings in, recommendation candidates out.

Each rule looks at the structured `facts` of findings (never their prose) and,
if its condition holds, produces one candidate that names the findings it rests
on. Any number in a candidate is either an evidence value or the result of
scenario arithmetic recorded in an `ImpactEstimate` with its formula and inputs.

Rules do not create findings or evidence, and a rule that has nothing to stand
on produces nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from decisense.common.periods import InvalidPeriodError, period_kind
from decisense.contracts.analysis import ImpactEstimate, Recommendation
from decisense.contracts.evidence import Evidence, Finding
from decisense.evidence.formatting import (
    column_text,
    compact,
    join_names,
    pct,
    period_text,
    share_pct,
    value_text,
)
from decisense.evidence.grounding import evidence_values

PRICE_TEST_PCT = 5.0
RECOVERY_SHARE = 0.5
MAX_RECOMMENDATIONS = 5


@dataclass
class Candidate:
    rule: str
    action: str
    reason: str
    findings: list[Finding]
    expected_impact: str
    risk: str
    impact: ImpactEstimate | None = None
    assumptions: list[str] = field(default_factory=list)
    monitor: list[str] = field(default_factory=list)
    confidence_factor: float = 0.85

    def to_recommendation(self, index: int, overall_confidence: float) -> Recommendation:
        evidence_ids: list[str] = []
        for finding in self.findings:
            evidence_ids += [e for e in finding.evidence_ids if e not in evidence_ids]
        return Recommendation(
            id=f"rec_{index}",
            priority=index,
            action=self.action,
            reason=self.reason,
            finding_ids=[f.id for f in self.findings],
            evidence_ids=evidence_ids,
            expected_impact=self.expected_impact,
            impact=self.impact,
            assumptions=self.assumptions,
            risk=self.risk,
            monitor=self.monitor,
            confidence=round(min(1.0, overall_confidence * self.confidence_factor), 2),
            rule=self.rule,
        )


def recommendation_values(
    recommendation: Recommendation, evidence: list[Evidence]
) -> dict[str, float]:
    """Every number a recommendation's text may state: cited evidence plus its impact arithmetic."""
    cited = [e for e in evidence if e.id in recommendation.evidence_ids]
    values = evidence_values(cited)
    if recommendation.impact is not None:
        values["impact:value"] = recommendation.impact.value
        for name, number in recommendation.impact.inputs.items():
            values[f"impact:{name}"] = number
    return values


def _one(findings: list[Finding], topic: str, **facts: Any) -> Finding | None:
    for finding in findings:
        if finding.topic == topic and all(finding.facts.get(k) == v for k, v in facts.items()):
            return finding
    return None


def _primary(findings: list[Finding]) -> Finding | None:
    return next(
        (
            f
            for f in findings
            if f.topic == "period_change" and f.facts.get("purpose") != "yoy_check"
        ),
        None,
    )


def _span(label: str) -> str:
    try:
        kind = period_kind(label)
    except InvalidPeriodError:
        return "period"
    return kind if kind in ("quarter", "month", "year") else "period"


# --------------------------------------------------------------------------- rules


def _concentrated_change(findings: list[Finding]) -> list[Candidate]:
    primary, concentration = _primary(findings), _one(findings, "concentration")
    if primary is None or concentration is None or not primary.facts.get("absolute_change"):
        return []
    falling = float(primary.facts["absolute_change"]) < 0
    label = str(primary.facts.get("label", "the metric")).lower()
    before = period_text(str(primary.facts["comparison_period"]))
    now = period_text(str(primary.facts["current_period"]))
    change_word = "decline" if falling else "increase"

    contributions = [
        f for f in findings if f.topic == "contribution" and not f.facts.get("is_drill_down")
    ]
    concentrated = [f for f in contributions if f.facts.get("concentrated")]
    if not concentrated:
        dimensions = join_names([column_text(str(f.facts["dimension"])) for f in contributions[:3]])
        return [
            Candidate(
                rule="broad_based_change",
                action=(
                    f"Treat the {change_word} in {label} as broad-based: look at factors common to the "
                    f"whole business (overall demand, pricing, availability) rather than a single {dimensions}."
                ),
                reason=concentration.statement,
                findings=[primary, concentration, *contributions[:2]],
                expected_impact="Effort goes to the level where the change actually is, instead of to one product or region.",
                risk="A broad-based change can still have a specific origin that these dimensions do not capture.",
                monitor=[
                    f"{label.capitalize()} by week",
                    "Whether any single segment starts to diverge",
                ],
                confidence_factor=0.75,
            )
        ]

    target = max(concentrated, key=lambda f: (float(f.facts.get("over_index_points") or 0), f.id))
    member, dimension = str(target.facts["top_member"]), column_text(str(target.facts["dimension"]))
    drill = next(
        (
            f
            for f in findings
            if f.topic == "contribution"
            and f.facts.get("is_drill_down")
            and f.facts.get("concentrated")
        ),
        None,
    )
    driver = _one(findings, "price_volume_driver")
    supporting = [primary, target, concentration]

    action = f"Investigate the {change_word} in {member} ({dimension}) first"
    detail = (
        f"It accounts for {pct(float(target.facts['top_contribution_pct']))} of the {change_word} in "
        f"{label} between {before} and {now}"
    )
    monitor = [f"{label.capitalize()} for {member}, by week", f"{member}'s share of total {label}"]
    if drill is not None:
        inner = str(drill.facts["top_member"])
        inner_dimension = column_text(str(drill.facts["dimension"]))
        action += f", starting with {inner} ({inner_dimension})"
        detail += f"; within {member}, {inner} accounts for {pct(float(drill.facts['top_contribution_pct']))}"
        monitor.append(f"{label.capitalize()} for {member} in {inner}")
        supporting.append(drill)
    reason = (
        f"{member} made up {pct(float(target.facts['top_comparison_share_pct']))} of {label} in {before} "
        f"but accounts for {pct(float(target.facts['top_contribution_pct']))} of the {change_word}."
    )
    if driver is not None:
        supporting.append(driver)
        if driver.facts.get("driver") == "volume_mix":
            reason += " The change is in units sold and product mix, not in prices."
        elif driver.facts.get("driver") == "price":
            reason += " The change comes mainly from prices."

    if not falling:
        return [
            Candidate(
                rule="understand_concentrated_growth",
                action=f"Find out what is behind the growth in {member} ({dimension}) and whether it can be repeated elsewhere. {detail}.",
                reason=reason,
                findings=supporting,
                expected_impact="Knowing why one area is growing shows whether the growth is repeatable or a one-off.",
                risk="Growth concentrated in one area can reverse quickly; the data shows where it is, not why.",
                monitor=monitor,
                confidence_factor=0.8,
            )
        ]

    shortfall = abs(float(target.facts["top_absolute_change"]))
    recovered = RECOVERY_SHARE * shortfall
    impact = ImpactEstimate(
        scenario=f"Half of the {member} shortfall is recovered",
        value=round(recovered, 2),
        unit=str(target.facts.get("unit", "number")),
        formula=f"{RECOVERY_SHARE} x |change in {label} for {member}|",
        inputs={
            "member_change": float(target.facts["top_absolute_change"]),
            "recovery_share": RECOVERY_SHARE,
        },
        evidence_ids=list(target.evidence_ids),
    )
    return [
        Candidate(
            rule="address_concentrated_decline",
            action=f"{action}. {detail}.",
            reason=reason,
            findings=supporting,
            expected_impact=(
                f"Recovering half of the shortfall in {member} would restore about {compact(recovered)} "
                f"of {label} per {_span(str(primary.facts['current_period']))}. "
                "This is scenario arithmetic, not a prediction."
            ),
            impact=impact,
            risk=(
                "The data shows where the decline is, not why it happened. Acting before that is understood could direct effort at the wrong problem."
            ),
            assumptions=[f"The lower level in {member} persists unless something changes."],
            monitor=monitor,
            confidence_factor=0.9,
        )
    ]


def _seasonality(findings: list[Finding]) -> list[Candidate]:
    check = _one(findings, "seasonality_check")
    primary = _primary(findings)
    yoy = _one(findings, "period_change", purpose="yoy_check")
    if (
        check is None
        or primary is None
        or yoy is None
        or check.facts.get("consistent") is not False
    ):
        return []
    now = period_text(str(primary.facts["current_period"]))
    year_ago = period_text(str(yoy.facts["comparison_period"]))
    before = period_text(str(primary.facts["comparison_period"]))
    return [
        Candidate(
            rule="check_seasonality",
            action=f"Judge {now} against {year_ago} before reacting to the change from {before}.",
            reason=check.statement,
            findings=[primary, yoy, check],
            expected_impact="Avoids treating a recurring seasonal pattern as a new problem.",
            risk="If the business has changed since last year, the year-ago comparison is itself a weak benchmark.",
            monitor=["The same comparison for the following period"],
            confidence_factor=0.8,
        )
    ]


def _forecast(findings: list[Finding]) -> list[Candidate]:
    forecast = _one(findings, "forecast")
    if forecast is None:
        return []
    facts = forecast.facts
    unit, label, grain = str(facts["unit"]), str(facts["label"]).lower(), str(facts["grain"])
    first, last = facts["first_period"], facts["last_period"]
    span = (
        period_text(first["label"])
        if facts["horizon"] == 1
        else f"{period_text(first['label'])} to {period_text(last['label'])}"
    )
    supporting = [forecast]
    selection = _one(findings, "model_selection")
    comparison = _one(findings, "forecast_comparison")
    skill = facts.get("skill_vs_naive_pct")
    if skill is not None and skill > 0:
        reason = (
            f"The '{facts['selected_model']}' model was selected by backtest, with {pct(float(skill))} "
            "lower error than the naive baseline."
        )
    else:
        reason = (
            f"The '{facts['selected_model']}' model did not clearly beat the naive baseline in "
            "backtests, so the range matters more than the central figure."
        )
    if selection is not None:
        supporting.append(selection)
    momentum = _one(findings, "forecast_momentum")
    if momentum is not None:
        supporting.append(momentum)
        reason += " " + momentum.statement
    elif comparison is not None and facts.get("change_vs_year_ago_pct"):
        supporting.append(comparison)
        reason += (
            f" The forecast is {pct(float(facts['change_vs_year_ago_pct']), with_sign=True)} against "
            "the same period a year earlier."
        )
    return [
        Candidate(
            rule="plan_with_forecast",
            action=(
                f"Plan {span} around {value_text(float(facts['forecast_total']), unit)} of {label}, and "
                f"investigate if {period_text(first['label'])} comes in below "
                f"{value_text(float(first['lower_80']), unit)}, the lower end of the 80% interval."
            ),
            reason=reason,
            findings=supporting,
            expected_impact=f"A shortfall is noticed within one {grain} instead of at the end of the period.",
            risk=(
                "The forecast assumes past patterns continue. A change in pricing, assortment or "
                "market conditions is not reflected in it."
            ),
            assumptions=["Seasonal patterns and the recent level of the series continue."],
            monitor=[
                f"Actual {label} against the forecast, each {grain}",
                "Forecast error as new periods arrive",
            ],
            confidence_factor=0.9 if skill is not None and skill >= 10 else 0.6,
        )
    ]


def _pricing(findings: list[Finding]) -> list[Candidate]:
    estimate = _one(findings, "elasticity")
    if estimate is None:
        return []
    facts = estimate.facts
    kind, elasticity = str(facts["interpretation"]), float(facts["elasticity"])
    supporting = [estimate]
    meaning = _one(findings, "elasticity_interpretation")
    by_entity = _one(findings, "elasticity_by_entity")
    if meaning is not None:
        supporting.append(meaning)
    reason = (
        f"The estimated price elasticity is {elasticity:.2f} (95% confidence interval "
        f"{float(facts['ci_low']):.2f} to {float(facts['ci_high']):.2f})."
    )
    risk = (
        "The estimate is an association in historical data. Past price changes were not random, so "
        "the real response may differ; a small controlled test limits the exposure."
    )
    monitor = [
        "Units and revenue for the test products against a comparable control group",
        "Margin per unit",
    ]

    if kind in ("not_significant", "positive_unexpected"):
        return [
            Candidate(
                rule="no_reliable_price_signal",
                action="Do not base pricing decisions on this data. If pricing matters, run a controlled price test to get a usable signal.",
                reason=reason + " " + (meaning.statement if meaning else ""),
                findings=supporting,
                expected_impact="A controlled test produces an estimate that historical data could not.",
                risk="A test costs time and some revenue on the tested products.",
                monitor=monitor,
                confidence_factor=0.7,
            )
        ]

    names = ""
    if by_entity is not None:
        supporting.append(by_entity)
        key = "least_sensitive" if kind == "inelastic" else "most_sensitive"
        listed = [str(e["entity"]) for e in by_entity.facts.get(key, [])[:2]]
        names = f" ({join_names(listed)})" if listed else ""
    if kind == "unit_elastic":
        return [
            Candidate(
                rule="pricing_not_a_revenue_lever",
                action=f"Do not expect revenue gains from across-the-board price changes; if pricing is revisited, test it product by product{names}.",
                reason=reason
                + " Units moved roughly in proportion to price, so revenue was largely insensitive to it.",
                findings=supporting,
                expected_impact="Attention goes to levers other than list price.",
                risk=risk,
                monitor=monitor,
                confidence_factor=0.7,
            )
        ]

    change = -PRICE_TEST_PCT if kind == "elastic" else PRICE_TEST_PCT
    units_change = elasticity * change
    revenue_change = ((1 + change / 100.0) * (1 + units_change / 100.0) - 1) * 100.0
    direction = "reduction" if change < 0 else "increase"
    target = (
        "the most price-sensitive products"
        if kind == "elastic"
        else "the least price-sensitive products"
    )
    impact = ImpactEstimate(
        scenario=f"A {PRICE_TEST_PCT:.0f}% price {direction}, if the estimated relationship held",
        value=round(revenue_change, 2),
        unit="percent",
        formula="(1 + price change) x (1 + elasticity x price change) - 1",
        inputs={
            "elasticity": elasticity,
            "price_change_pct": change,
            "implied_units_change_pct": round(units_change, 2),
        },
        evidence_ids=list(estimate.evidence_ids),
    )
    return [
        Candidate(
            rule="controlled_price_test",
            action=f"Run a controlled test of a {PRICE_TEST_PCT:.0f}% price {direction} on {target}{names} before any wider change.",
            reason=reason
            + (
                " Units moved more than proportionally with price."
                if kind == "elastic"
                else " Units moved less than proportionally with price."
            ),
            findings=supporting,
            expected_impact=(
                f"If the estimated relationship held, a {PRICE_TEST_PCT:.0f}% price {direction} would change "
                f"units by about {pct(units_change, with_sign=True)} and revenue by about "
                f"{pct(revenue_change, with_sign=True)}. This is scenario arithmetic, not a prediction."
            ),
            impact=impact,
            risk=risk,
            assumptions=[
                "Customers respond to a deliberate price change as they did to past price variation.",
                "Cost per unit stays the same.",
            ],
            monitor=monitor,
            confidence_factor=0.7,
        )
    ]


def _ranking(findings: list[Finding]) -> list[Candidate]:
    ranking = _one(findings, "ranking")
    if ranking is None or len(ranking.facts.get("top", [])) < 2:
        return []
    facts = ranking.facts
    label, dimension = str(facts["label"]).lower(), column_text(str(facts["dimension"]))
    now = period_text(str(facts["current_period"]))
    leaders = facts["top"][:3]
    names = [str(m["member"]) for m in leaders]
    combined = 100.0 * sum(float(m["share"]) for m in leaders)
    components = join_names(list(facts["score_weights"]))
    risk = "The score weights are a judgement, and growth is measured against a single comparison period."
    candidates = [
        Candidate(
            rule="prioritise_leaders",
            action=f"Prioritise {join_names(names)}: they rank highest on the combined score of {components}.",
            reason="Scores: "
            + "; ".join(f"{m['member']} {float(m['score']):.1f}" for m in leaders)
            + ".",
            findings=[ranking],
            expected_impact=f"Together they account for {pct(combined)} of {label} in {now}.",
            impact=ImpactEstimate(
                scenario=f"Combined share of {label} held by the {len(leaders)} highest-ranked {dimension} values",
                value=round(combined, 2),
                unit="percent",
                formula="sum of the members' shares",
                inputs={f"share_{i + 1}": float(m["share"]) for i, m in enumerate(leaders)},
                evidence_ids=list(ranking.evidence_ids),
            ),
            risk=risk,
            monitor=[
                f"{label.capitalize()} and margin for the prioritised {dimension} values",
                "Rank changes each period",
            ],
        )
    ]
    bottom_finding = _one(findings, "ranking_bottom")
    laggards = facts.get("bottom", [])
    if bottom_finding is not None and laggards:
        ordered = list(reversed(laggards))
        candidates.append(
            Candidate(
                rule="review_laggards",
                action=f"Review {join_names([str(m['member']) for m in ordered])}: they score lowest and need a decision to fix, reprice or de-emphasise.",
                reason="Scores: "
                + "; ".join(f"{m['member']} {float(m['score']):.1f}" for m in ordered)
                + ".",
                findings=[ranking, bottom_finding],
                expected_impact="Frees attention and budget from the weakest performers.",
                risk=risk + " A low score can reflect a small base rather than poor performance.",
                monitor=[f"{label.capitalize()} trend for each reviewed {dimension} value"],
                confidence_factor=0.75,
            )
        )
    return candidates


def _customers(findings: list[Finding]) -> list[Candidate]:
    segments = _one(findings, "segments")
    if segments is None:
        return []
    facts = segments.facts
    metric = str(facts["metric"])
    candidates = []
    at_risk = facts["segments"].get("At risk")
    relative = "Segments are relative to this dataset: 'At risk' means less recent than other customers, not confirmed churn."
    if at_risk and at_risk["customer_count"] > 0:
        candidates.append(
            Candidate(
                rule="win_back_at_risk",
                action=f"Start a win-back effort for the {at_risk['customer_count']:,} 'At risk' customers, who used to buy often but have not bought recently.",
                reason=(
                    f"They are {share_pct(at_risk['customer_share'])} of customers and generated "
                    f"{share_pct(at_risk['value_share'])} of {metric}."
                ),
                findings=[segments],
                expected_impact=f"At stake is the {value_text(at_risk['value'])} of {metric} these customers generated.",
                risk=relative,
                monitor=[
                    "Share of 'At risk' customers who buy again within two months",
                    "Size of the 'At risk' segment each month",
                ],
                confidence_factor=0.8,
            )
        )
    concentration = _one(findings, "customer_concentration")
    if concentration is not None and float(facts["top_decile_value_share"]) >= 0.4:
        candidates.append(
            Candidate(
                rule="protect_top_customers",
                action=f"Protect the top 10% of customers, who generate {share_pct(facts['top_decile_value_share'])} of {metric}: give them named owners and track them individually.",
                reason=concentration.statement,
                findings=[segments, concentration],
                expected_impact="Losses among a small group of customers would be noticed early.",
                risk="Concentration cuts both ways: effort focused on the top group can neglect the growth of smaller customers.",
                monitor=[
                    f"{metric.capitalize()} from the top 10% of customers each month",
                    "Number of top customers with no purchase in two months",
                ],
                confidence_factor=0.8,
            )
        )
    return candidates


def _anomalies(findings: list[Finding]) -> list[Candidate]:
    anomaly = _one(findings, "anomaly")
    if (
        anomaly is None
        or not anomaly.facts.get("anomalies")
        or anomaly.facts.get("purpose") == "anomaly_scan"
    ):
        return []
    listed = []
    for item in anomaly.facts["anomalies"][:2]:
        side = "above" if item["direction"] == "high" else "below"
        size = (
            f"{pct(abs(float(item['deviation_pct'])))} "
            if item.get("deviation_pct") is not None
            else ""
        )
        listed.append(f"{period_text(str(item['label']))} ({size}{side} its expected level)")
    grain = str(anomaly.facts["grain"])
    return [
        Candidate(
            rule="investigate_anomalies",
            action=f"Find out what happened in {join_names(listed)}.",
            reason=anomaly.statement,
            findings=[anomaly],
            expected_impact=(
                f"Knowing whether an unusual {grain} was a data error, a one-off event or the start of a "
                "change decides whether to correct the data, ignore it or act on it."
            ),
            risk="An unusual value is a prompt to look, not an explanation. Check operational records before drawing conclusions.",
            monitor=[f"The same metric by {grain}, with an alert at the same threshold"],
            confidence_factor=0.8,
        )
    ]


RULES = [_concentrated_change, _seasonality, _pricing, _ranking, _customers, _forecast, _anomalies]


def candidates_from(findings: list[Finding]) -> list[Candidate]:
    candidates: list[Candidate] = []
    for rule in RULES:
        candidates += rule(findings)
    return candidates[:MAX_RECOMMENDATIONS]
