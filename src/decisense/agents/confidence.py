"""Confidence as a calculation, not a feeling.

The score is a weighted average of factors that can each be inspected. A
language model's opinion of its own answer is not one of them. Factors that do
not apply to an analysis are left out and the remaining weights renormalised.
"""

from __future__ import annotations

from typing import Literal

from decisense.contracts.analysis import (
    AnalysisPlan,
    ConfidenceAssessment,
    ConfidenceFactor,
    Critique,
    IntentCategory,
    TaskOutcome,
    TaskStatus,
)
from decisense.contracts.dataset import DatasetProfile
from decisense.contracts.evidence import Finding

WEIGHTS = {
    "evidence_coverage": 0.25,
    "statistical_strength": 0.20,
    "data_completeness": 0.15,
    "model_performance": 0.15,
    "consistency": 0.10,
    "critic_review": 0.10,
    "assumptions": 0.05,
}
LABELS = {
    "evidence_coverage": "Evidence coverage",
    "statistical_strength": "Statistical strength",
    "data_completeness": "Data completeness",
    "model_performance": "Forecast model performance",
    "consistency": "Consistency of evidence",
    "critic_review": "Critic review",
    "assumptions": "Assumptions required",
}


def _first(findings: list[Finding], topic: str) -> Finding | None:
    return next((f for f in findings if f.topic == topic), None)


def _statistical_strength(plan: AnalysisPlan, findings: list[Finding]) -> tuple[float, str] | None:
    category = plan.intent.category
    if category is IntentCategory.ELASTICITY:
        found = _first(findings, "elasticity")
        if found is None:
            return None
        p = float(found.facts.get("p_value") or 1.0)
        width = abs(float(found.facts.get("ci_high") or 0) - float(found.facts.get("ci_low") or 0))
        score = 0.9 if p < 0.01 else 0.7 if p < 0.05 else 0.3
        if width > 1.0:
            score -= 0.1
        return score, (
            f"The price coefficient has p = {p:.3f} and a confidence interval {width:.2f} wide, "
            f"from {int(found.facts.get('n_obs') or 0):,} observations."
        )
    if category is IntentCategory.FORECAST:
        found = _first(findings, "forecast")
        if found is None:
            return None
        n = int(found.facts.get("n_history") or 0)
        score = 0.9 if n >= 36 else 0.75 if n >= 24 else 0.55 if n >= 12 else 0.35
        return score, f"The forecast rests on {n} historical periods."
    if category is IntentCategory.TREND:
        found = _first(findings, "trend")
        if found is None:
            return None
        n = int(found.facts.get("n_periods") or 0)
        return (0.8 if n >= 12 else 0.6 if n >= 6 else 0.4), f"The trend is fitted on {n} periods."
    if category is IntentCategory.SEGMENTATION:
        found = _first(findings, "segments")
        if found is None:
            return None
        n = int(found.facts.get("customer_count") or 0)
        return (0.9 if n >= 200 else 0.7 if n >= 50 else 0.5), f"{n:,} customers were segmented."
    if category is IntentCategory.ANOMALY:
        found = _first(findings, "anomaly")
        if found is None:
            return None
        return 0.75, "Anomalies are judged against the series' own typical variation."
    if category is IntentCategory.RANKING:
        found = _first(findings, "ranking")
        if found is None:
            return None
        n = int(found.facts.get("member_count") or 0)
        return (0.8 if n >= 5 else 0.6), f"{n} members were ranked on up to four measures."
    return None  # exact arithmetic on observed rows: no statistical uncertainty to rate


def assess_confidence(
    *,
    plan: AnalysisPlan,
    outcomes: list[TaskOutcome],
    findings: list[Finding],
    critique: Critique | None,
    assumptions: list[str],
    profile: DatasetProfile,
) -> ConfidenceAssessment:
    factors: list[ConfidenceFactor] = []
    issues = critique.issues if critique is not None else []

    def add(name: str, score: float, explanation: str) -> None:
        factors.append(
            ConfidenceFactor(
                name=LABELS[name],
                score=round(min(1.0, max(0.0, score)), 2),
                weight=WEIGHTS[name],
                explanation=explanation,
            )
        )

    # Evidence coverage: did the analyses the answer depends on actually produce evidence?
    required = {t.id for t in plan.tasks if t.required} or {t.id for t in plan.tasks}
    done = {o.task_id for o in outcomes if o.status is TaskStatus.COMPLETED}
    if required:
        add(
            "evidence_coverage",
            len(required & done) / len(required),
            f"{len(required & done)} of {len(required)} required analyses produced evidence.",
        )

    strength = _statistical_strength(plan, findings)
    if strength is not None:
        add("statistical_strength", *strength)

    # Data completeness: missing values in the columns the metrics are built from.
    columns: set[str] = set()
    for name in plan.intent.metrics:
        metric = profile.metric(name)
        if metric is not None:
            columns.update(metric.columns)
    if profile.primary_date_column:
        columns.add(profile.primary_date_column)
    used = [c for c in profile.columns if c.name in columns]
    if used:
        missing = sum(c.missing_pct for c in used) / len(used)
        partial = any(i.code == "data_sufficiency" for i in issues)
        add(
            "data_completeness",
            1.0 - missing / 100.0 - (0.15 if partial else 0.0),
            f"The columns used are {100.0 - missing:.1f}% complete"
            + ("; at least one period or sample is incomplete." if partial else "."),
        )

    forecast = _first(findings, "forecast")
    if forecast is not None and forecast.facts.get("skill_vs_naive_pct") is not None:
        skill = float(forecast.facts["skill_vs_naive_pct"])
        score = 0.9 if skill >= 30 else 0.7 if skill >= 10 else 0.5 if skill >= 0 else 0.25
        add(
            "model_performance",
            score,
            f"In backtests the selected model's error was {abs(skill):.1f}% "
            f"{'lower' if skill >= 0 else 'higher'} than the naive baseline's.",
        )

    conflicts = any(i.code == "conflicting_evidence" for i in issues)
    add(
        "consistency",
        0.55 if conflicts else 1.0,
        "Two comparisons point in different directions."
        if conflicts
        else "No conflicting evidence was found.",
    )
    if critique is not None:
        blockers = sum(1 for i in critique.issues if i.severity.value == "blocker")
        warnings = sum(1 for i in critique.issues if i.severity.value == "warning")
        add(
            "critic_review",
            critique.score,
            f"The critic raised {blockers} blocking issue(s) and {warnings} warning(s).",
        )
    add(
        "assumptions",
        max(0.2, 1.0 - 0.2 * len(assumptions)),
        f"{len(assumptions)} assumption(s) had to be made."
        if assumptions
        else "No assumptions were needed.",
    )

    weight = sum(f.weight for f in factors)
    score = round(sum(f.score * f.weight for f in factors) / weight, 2) if weight else 0.0
    level: Literal["low", "moderate", "high"] = (
        "high" if score > 0.75 else "moderate" if score >= 0.5 else "low"
    )
    strongest = max(factors, key=lambda f: (f.score, f.weight))
    weakest = min(factors, key=lambda f: (f.score, -f.weight))
    summary = f"{level.capitalize()} confidence ({score:.2f})."
    if weakest.score < strongest.score:
        summary += f" Weakest factor: {weakest.name.lower()}. Strongest: {strongest.name.lower()}."
    return ConfidenceAssessment(score=score, level=level, factors=factors, summary=summary)
