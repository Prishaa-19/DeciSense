"""Render an evaluation report and write it where the docs can show it."""

from __future__ import annotations

from pathlib import Path

from decisense.evaluation.harness import EvaluationReport

START, END = "<!-- results:start -->", "<!-- results:end -->"
_PERCENT = {
    "numerical_accuracy": "Numerical accuracy",
    "tool_selection_accuracy": "Tool selection accuracy",
    "intent_accuracy": "Intent accuracy",
    "evidence_coverage": "Evidence coverage",
    "recommendation_grounding": "Recommendation grounding",
    "refusal_accuracy": "Refusal accuracy",
    "critic_pass_rate": "Critic pass rate",
    "end_to_end_success_rate": "End-to-end success rate",
}


def render_markdown(report: EvaluationReport) -> str:
    m = report.metrics
    mode = (
        f"LLM-assisted agents ({report.llm_model})"
        if report.mode == "llm"
        else "rule-based agents (no LLM; deterministic)"
    )
    lines = [
        f"Run: {report.generated_at:%Y-%m-%d %H:%M} UTC · DeciSense {report.app_version} · {mode} · "
        f"{report.question_count} golden questions.",
        "",
        "| Metric | Result |",
        "|---|---|",
    ]
    lines += [f"| {label} | {100 * m[key]:.1f}% |" for key, label in _PERCENT.items()]
    lines += [
        f"| Unsupported claim rate | {100 * m['unsupported_claim_rate']:.2f}% "
        f"of {int(m['numbers_checked']):,} numbers shown to the user |",
        f"| Analyses that needed a critic loop | {int(m['analyses_needing_a_critic_loop'])} |",
        f"| Average latency | {m['average_latency_ms'] / 1000:.2f} s (p95 {m['p95_latency_ms'] / 1000:.2f} s) |",
    ]
    if report.forecast is not None:
        f = report.forecast
        lines += [
            "",
            f"**Forecast accuracy on {f.horizon} held-out months** (never shown to the system), "
            f"model selected: `{f.model}`.",
            "",
            "| | MAE | RMSE |",
            "|---|---|---|",
            f"| Selected model | {f.mae:,.0f} | {f.rmse:,.0f} |",
            f"| Naive baseline | {f.naive_mae:,.0f} | {f.naive_rmse:,.0f} |",
            "",
            f"The selected model's error is {f.improvement_over_naive_pct:.1f}% lower than the naive "
            f"baseline's; {f.actuals_inside_95_interval} of {f.horizon} actual values fall inside the "
            "95% prediction interval.",
        ]
    lines += ["", "| Category | Passed |", "|---|---|"]
    lines += [
        f"| {name} | {c['passed']} / {c['total']} |"
        for name, c in sorted(report.by_category.items())
    ]
    failed = [r for r in report.results if not r.passed]
    if failed:
        lines += ["", "**Questions that did not meet every expectation**", ""]
        lines += [f"- `{r.id}` — {'; '.join(r.failures)}" for r in failed]
    else:
        lines += ["", "Every question met every expectation in its entry."]
    return "\n".join(lines)


def write_report(report: EvaluationReport, root: Path) -> list[Path]:
    """Write reports/evaluation.json and refresh the results section of docs/EVALUATION.md."""
    written = []
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    suffix = "" if report.mode == "rules" else "_llm"
    target = reports / f"evaluation{suffix}.json"
    target.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    written.append(target)

    doc = root / "docs" / "EVALUATION.md"
    if report.mode == "rules" and doc.is_file():
        text = doc.read_text(encoding="utf-8")
        if START in text and END in text:
            head, rest = text.split(START, 1)
            tail = rest.split(END, 1)[1]
            doc.write_text(
                f"{head}{START}\n{render_markdown(report)}\n{END}{tail}",
                encoding="utf-8",
                newline="\n",
            )
            written.append(doc)
    return written
