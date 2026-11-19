"""Inferences that combine several findings.

Each one names the findings it is derived from. They are worded as readings of
the evidence, with hedges where the evidence only suggests, and they contain no
numbers of their own: any number quoted is taken from a parent finding's facts
and therefore from evidence.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from decisense.common.periods import parse_period
from decisense.contracts.evidence import ClaimType, Finding
from decisense.contracts.tools import ResolvedPeriod
from decisense.evidence.findings import FindingIds
from decisense.evidence.formatting import column_text, join_names, pct, period_text

SYNTHESIS_TOPICS = {"seasonality_check", "concentration", "anomaly_overlap"}


def _primary(findings: list[Finding]) -> Finding | None:
    return next(
        (
            f
            for f in findings
            if f.topic == "period_change" and f.facts.get("purpose") != "yoy_check"
        ),
        None,
    )


def synthesize(findings: list[Finding], ids: FindingIds) -> list[Finding]:
    """New cross-evidence inferences. Idempotent: topics already present are not repeated."""
    existing = {f.topic for f in findings}
    created: list[Finding] = []
    primary = _primary(findings)

    def add(
        topic: str, statement: str, parents: list[Finding], facts: dict[str, Any], importance: float
    ) -> None:
        if topic in existing:
            return
        evidence_ids: list[str] = []
        for parent in parents:
            evidence_ids += [e for e in parent.evidence_ids if e not in evidence_ids]
        created.append(
            Finding(
                id=ids.next(),
                type=ClaimType.INFERENCE,
                statement=statement,
                evidence_ids=evidence_ids,
                derived_from=[p.id for p in parents],
                importance=importance,
                topic=topic,
                facts=facts,
            )
        )

    # 1. Does the year-over-year view agree with the period-over-period view?
    yoy = next(
        (
            f
            for f in findings
            if f.topic == "period_change" and f.facts.get("purpose") == "yoy_check"
        ),
        None,
    )
    if primary and yoy:
        short, long = primary.facts.get("percentage_change"), yoy.facts.get("percentage_change")
        if short and long is not None:
            label = str(primary.facts.get("label", "The metric")).lower()
            year_ago = period_text(str(yoy.facts["comparison_period"]))
            consistent = (short > 0) == (long > 0) and long != 0
            if consistent:
                statement = (
                    f"Against {year_ago}, {label} is also {'up' if long > 0 else 'down'} "
                    f"({pct(abs(long))}), so the change is not explained by the usual seasonal "
                    "pattern alone."
                )
            else:
                statement = (
                    f"Against {year_ago}, {label} is {'up' if long > 0 else 'flat' if long == 0 else 'down'}"
                    + (f" ({pct(abs(long))})" if long != 0 else "")
                    + ", which points the other way: part of the change may be seasonal."
                )
            add("seasonality_check", statement, [primary, yoy], {"consistent": consistent}, 0.75)

    # 2. Is the change concentrated in particular members, or broad-based?
    contributions = [
        f for f in findings if f.topic == "contribution" and not f.facts.get("is_drill_down")
    ]
    if contributions:
        concentrated = [f for f in contributions if f.facts.get("concentrated")]
        verb = (
            "decline" if float(contributions[0].facts.get("total_change") or 0) < 0 else "increase"
        )
        if concentrated:
            where = join_names(
                [
                    f"{f.facts['top_member']} ({column_text(str(f.facts['dimension']))})"
                    for f in concentrated[:3]
                ]
            )
            statement = (
                f"The {verb} is concentrated rather than broad-based: {where} "
                f"{'each account' if len(concentrated) > 1 else 'accounts'} for a much larger share "
                f"of it than of the business as a whole."
            )
            add(
                "concentration",
                statement,
                concentrated[:3],
                {
                    "concentrated": True,
                    "members": [
                        {"dimension": f.facts["dimension"], "member": f.facts["top_member"]}
                        for f in concentrated[:3]
                    ],
                },
                0.9,
            )
        else:
            dimensions = join_names(
                [column_text(str(f.facts["dimension"])) for f in contributions[:4]]
            )
            add(
                "concentration",
                f"The {verb} is broad-based: across {dimensions}, no single value contributes "
                "much more than its share of the business.",
                contributions[:4],
                {"concentrated": False, "members": []},
                0.8,
            )

    # 3. Do any unusual periods fall inside the two periods being compared?
    scan = next((f for f in findings if f.topic == "anomaly"), None)
    if primary and scan:
        current: ResolvedPeriod | None = None
        comparison: ResolvedPeriod | None = None
        try:
            current = parse_period(str(primary.facts["current_period"]))
            comparison = parse_period(str(primary.facts["comparison_period"]))
        except (KeyError, ValueError):
            current = comparison = None
        if current and comparison:
            inside = []
            for anomaly in scan.facts.get("anomalies", []):
                day = date.fromisoformat(str(anomaly["period_start"])[:10])
                for period in (current, comparison):
                    if period.start <= day <= period.end:
                        inside.append((str(anomaly["label"]), period_text(period.label)))
            grain = str(scan.facts.get("grain", "period"))
            if inside:
                listed = join_names([f"{label} (in {period})" for label, period in inside[:3]])
                statement = (
                    f"Unusual {grain}s fall inside the periods being compared: {listed}. "
                    "They may distort the comparison and should be looked at separately."
                )
            else:
                statement = (
                    f"No unusual {grain} falls inside the two periods being compared, so the change "
                    f"reflects a sustained shift rather than a single abnormal {grain}."
                )
            add(
                "anomaly_overlap",
                statement,
                [primary, scan],
                {"anomalies_inside": [label for label, _ in inside]},
                0.6,
            )
    return created
