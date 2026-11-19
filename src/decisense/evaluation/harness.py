"""The evaluation harness: run the golden questions and measure what came back.

Numbers are compared with independent pandas oracles. Grounding is measured by
re-running the grounding checks on everything shown to the user. Forecast
accuracy is measured on months the system never saw. No language model judges
anything.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from decisense import __version__
from decisense.agents.decision_rules import recommendation_values
from decisense.common.clock import utcnow
from decisense.common.config import Settings
from decisense.common.ids import new_id
from decisense.contracts.analysis import AnalysisRecord, AnalysisStatus, TaskStatus
from decisense.contracts.evidence import Evidence
from decisense.evaluation import oracles
from decisense.evaluation.synthetic import generate_minimal, generate_retail
from decisense.evidence.grounding import (
    causal_claims,
    evidence_names,
    evidence_values,
    extract_numbers,
    matching_keys,
)
from decisense.ingestion.service import IngestionService
from decisense.llm.base import LLMProvider
from decisense.orchestration.runner import AnalysisRunner
from decisense.storage.database import Database
from decisense.storage.object_store import LocalObjectStore
from decisense.storage.repositories import (
    AnalysisRepository,
    DatasetRepository,
    SessionRepository,
    ToolCallRepository,
)
from decisense.tools.executor import ToolExecutor
from decisense.tools.handlers import default_registry

DEFAULT_QUESTIONS = Path(__file__).resolve().parents[3] / "data" / "golden" / "questions.json"
REFUSALS = {"insufficient_data", "unsupported"}


class NumericResult(BaseModel):
    oracle: str
    expected: float
    actual: float | None
    passed: bool


class QuestionResult(BaseModel):
    id: str
    category: str
    dataset: str
    question: str
    status: str
    outcome: str | None
    intent: str | None
    planner: str | None
    tools_completed: list[str]
    checks: dict[str, bool]
    numeric: list[NumericResult] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    passed: bool
    latency_ms: float
    critic_reviews: int
    critic_passed: bool | None
    findings: int
    findings_with_evidence: int
    recommendations: int
    recommendations_grounded: int
    numbers_stated: int
    numbers_ungrounded: int


class ForecastScore(BaseModel):
    model: str
    horizon: int
    mae: float
    rmse: float
    naive_mae: float
    naive_rmse: float
    improvement_over_naive_pct: float
    actuals_inside_95_interval: int


class EvaluationReport(BaseModel):
    generated_at: datetime
    app_version: str
    mode: Literal["rules", "llm"]
    llm_model: str | None
    question_count: int
    metrics: dict[str, float]
    forecast: ForecastScore | None
    by_category: dict[str, dict[str, int]]
    results: list[QuestionResult]


@dataclass
class _Dataset:
    dataset_id: str
    session_id: str
    frame: pd.DataFrame
    oracles: dict[str, oracles.Oracle]


class _Environment:
    """A throwaway installation: its own metadata database and object store."""

    def __init__(self, directory: Path, llm: LLMProvider | None) -> None:
        self.settings = Settings(
            _env_file=None,
            app_env="evaluation",
            database_url=f"sqlite:///{(directory / 'meta.db').as_posix()}",
            storage_root=directory / "objects",
            log_level="WARNING",
        )
        self.db = Database(self.settings.database_url)
        self.db.create_all()
        store = LocalObjectStore(self.settings.storage_root)
        self.datasets = DatasetRepository(self.db)
        self.sessions = SessionRepository(self.db)
        self.analyses = AnalysisRepository(self.db)
        self.ingestion = IngestionService(self.settings, store, self.datasets)
        self.executor = ToolExecutor(
            default_registry(), self.datasets, store,
            timeout_seconds=self.settings.tool_timeout_seconds, audit=ToolCallRepository(self.db),
        )  # fmt: skip
        self.runner = AnalysisRunner(
            settings=self.settings, executor=self.executor, datasets=self.datasets,
            analyses=self.analyses, llm=llm,
        )  # fmt: skip

    def add(self, name: str, frame: pd.DataFrame, table: dict[str, oracles.Oracle]) -> _Dataset:
        export = frame.copy()
        for column in export.columns:
            if pd.api.types.is_datetime64_any_dtype(export[column]):
                export[column] = export[column].dt.strftime("%Y-%m-%d")
        meta = self.ingestion.ingest(
            filename=f"{name}.csv", data=export.to_csv(index=False).encode(), owner="anonymous",
            name=name, is_synthetic=True,
        )  # fmt: skip
        session = self.sessions.create(owner="anonymous", dataset_id=meta.id, title="evaluation")
        return _Dataset(meta.id, session, frame, table)

    def ask(self, dataset: _Dataset, question: str) -> tuple[AnalysisRecord, list[Evidence]]:
        record = AnalysisRecord(
            id=new_id("an"), session_id=dataset.session_id, dataset_id=dataset.dataset_id,
            question=question, status=AnalysisStatus.QUEUED, created_at=utcnow(),
        )  # fmt: skip
        self.analyses.create(record, owner="anonymous")
        done = asyncio.run(self.runner.run(record.id))
        assert done is not None
        return done, self.analyses.list_evidence(done.id)

    def close(self) -> None:
        self.executor.close()
        self.db.dispose()


def _visible_texts(
    record: AnalysisRecord, evidence: list[Evidence]
) -> list[tuple[str, dict[str, float]]]:
    """Every piece of text shown to the user, with the values it is allowed to quote."""
    result = record.result
    if result is None:
        return []
    by_id = {e.id: e for e in evidence}
    texts: list[tuple[str, dict[str, float]]] = []
    everything = evidence_values(evidence)
    for rec in result.recommendations:
        values = recommendation_values(rec, evidence)
        everything.update(
            {f"{rec.id}:{k}": v for k, v in values.items() if k.startswith("impact:")}
        )
        for text in (rec.action, rec.reason, rec.expected_impact, rec.risk, *rec.monitor):
            texts.append((text, values))
    for finding in result.findings:
        cited = [by_id[e] for e in finding.evidence_ids if e in by_id]
        texts.append((finding.statement, evidence_values(cited)))
    texts.append((result.executive_answer, everything))
    return texts


def _score_question(
    entry: dict[str, Any], record: AnalysisRecord, evidence: list[Evidence], dataset: _Dataset,
    planted: dict[str, float],
) -> QuestionResult:  # fmt: skip
    result = record.result
    plan = record.plan
    completed = [o.tool for o in record.task_outcomes if o.status is TaskStatus.COMPLETED]
    outcome = result.outcome.value if result else None
    intent = plan.intent.category.value if plan else None
    names = evidence_names(evidence)
    checks: dict[str, bool] = {}
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks[name] = ok
        if not ok:
            failures.append(f"{name}: {detail}" if detail else name)

    check(
        "completed", record.status is AnalysisStatus.COMPLETED, record.error or record.status.value
    )
    check(
        "outcome",
        outcome == entry["expected_outcome"],
        f"expected {entry['expected_outcome']}, got {outcome}",
    )
    check(
        "intent",
        intent == entry["expected_intent"],
        f"expected {entry['expected_intent']}, got {intent}",
    )
    missing_tools = [t for t in entry.get("expected_tools", []) if t not in completed]
    check("tools", not missing_tools, f"missing {missing_tools}")
    if entry.get("expect_no_evidence"):
        check("no_evidence", not evidence, f"{len(evidence)} evidence object(s) were produced")

    numeric: list[NumericResult] = []
    for spec in entry.get("numeric_checks", []):
        expected = float(dataset.oracles[spec["oracle"]](dataset.frame))
        candidates = [e for e in evidence if e.provenance and e.provenance.tool == spec["tool"]]
        actual = next(
            (e.values[spec["value_key"]] for e in candidates if spec["value_key"] in e.values), None
        )
        ok = actual is not None and abs(actual - expected) <= float(spec["tolerance"]) + 1e-9
        numeric.append(
            NumericResult(oracle=spec["oracle"], expected=expected, actual=actual, passed=ok)
        )
    for spec in entry.get("interval_checks", []):
        expected = planted[spec["oracle"]]
        source = next(
            (e for e in evidence if e.provenance and e.provenance.tool == spec["tool"]), None
        )
        low = source.values.get(spec["low_key"]) if source else None
        high = source.values.get(spec["high_key"]) if source else None
        ok = low is not None and high is not None and low <= expected <= high
        numeric.append(
            NumericResult(oracle=spec["oracle"], expected=expected, actual=low, passed=ok)
        )
    if numeric:
        check(
            "numbers",
            all(n.passed for n in numeric),
            ", ".join(n.oracle for n in numeric if not n.passed),
        )

    shown = _visible_texts(record, evidence)
    whole = " ".join(text for text, _ in shown).lower()
    absent = [m for m in entry.get("must_mention", []) if m.lower() not in whole]
    if entry.get("must_mention"):
        check("mentions", not absent, f"missing {absent}")
    if entry.get("must_not_claim_causation"):
        claims = [c for text, _ in shown for c in causal_claims(text)]
        check("no_causal_claim", not claims, f"found {claims}")
    recommendations = result.recommendations if result else []
    if entry.get("requires_recommendation"):
        check("recommendation", bool(recommendations), "no recommendation was produced")
    if entry["expected_outcome"] in REFUSALS:
        check("no_recommendation_on_refusal", not recommendations)

    stated = ungrounded = 0
    for text, values in shown:
        for mention in extract_numbers(text, names):
            stated += 1
            ungrounded += not matching_keys(mention, values)
    check("grounded", ungrounded == 0, f"{ungrounded} number(s) match no calculated value")

    findings = result.findings if result else []
    evidence_ids = {e.id for e in evidence}
    finding_ids = {f.id for f in findings}
    with_evidence = sum(
        1 for f in findings if f.evidence_ids and set(f.evidence_ids) <= evidence_ids
    )
    grounded_recs = sum(
        1
        for r in recommendations
        if r.finding_ids
        and set(r.finding_ids) <= finding_ids
        and set(r.evidence_ids) <= evidence_ids
    )
    check("references", with_evidence == len(findings) and grounded_recs == len(recommendations))

    return QuestionResult(
        id=entry["id"], category=entry["category"], dataset=entry["dataset"], question=entry["question"],
        status=record.status.value, outcome=outcome, intent=intent, planner=plan.planner if plan else None,
        tools_completed=completed, checks=checks, numeric=numeric, failures=failures,
        passed=all(checks.values()), latency_ms=record.duration_ms or 0.0,
        critic_reviews=len(record.critiques),
        critic_passed=record.critiques[-1].passed if record.critiques else None,
        findings=len(findings), findings_with_evidence=with_evidence,
        recommendations=len(recommendations), recommendations_grounded=grounded_recs,
        numbers_stated=stated, numbers_ungrounded=ungrounded,
    )  # fmt: skip


def _score_forecast(evidence: list[Evidence], holdout: pd.DataFrame) -> ForecastScore | None:
    source = next((e for e in evidence if e.provenance and e.provenance.tool == "forecast"), None)
    if source is None:
        return None
    points = source.data["forecast"]
    actual = holdout["revenue"].to_numpy(dtype=float)[: len(points)]
    predicted = np.array([p["value"] for p in points], dtype=float)[: len(actual)]
    naive = np.full(len(actual), float(source.data["history"][-1]["value"]))
    mae, naive_mae = float(np.abs(predicted - actual).mean()), float(np.abs(naive - actual).mean())
    inside = sum(
        1 for p, a in zip(points, actual, strict=False) if p["lower_95"] <= a <= p["upper_95"]
    )
    return ForecastScore(
        model=str(source.data["selected_model"]),
        horizon=len(actual),
        mae=round(mae, 2),
        rmse=round(float(np.sqrt(((predicted - actual) ** 2).mean())), 2),
        naive_mae=round(naive_mae, 2),
        naive_rmse=round(float(np.sqrt(((naive - actual) ** 2).mean())), 2),
        improvement_over_naive_pct=round(100.0 * (1 - mae / naive_mae), 1) if naive_mae else 0.0,
        actuals_inside_95_interval=inside,
    )


def _ratio(numerator: float, denominator: float) -> float:
    return round(numerator / denominator, 4) if denominator else 1.0


def run_evaluation(
    llm: LLMProvider | None = None,
    *,
    questions_path: Path = DEFAULT_QUESTIONS,
    only: list[str] | None = None,
) -> EvaluationReport:
    entries = json.loads(questions_path.read_text(encoding="utf-8"))
    if only:
        entries = [e for e in entries if e["id"] in only]
    retail = generate_retail()
    planted = oracles.planted(retail.truth)
    results: list[QuestionResult] = []
    forecast: ForecastScore | None = None

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        env = _Environment(Path(tmp), llm)
        try:
            datasets = {
                "retail": env.add("Retail (synthetic)", retail.transactions, oracles.RETAIL),
                "minimal": env.add("Store sales (synthetic)", generate_minimal(), oracles.MINIMAL),
            }
            for entry in entries:
                dataset = datasets[entry["dataset"]]
                record, evidence = env.ask(dataset, entry["question"])
                results.append(_score_question(entry, record, evidence, dataset, planted))
                if entry.get("score_forecast"):
                    forecast = _score_forecast(evidence, retail.holdout_monthly)
        finally:
            env.close()

    numeric = [n for r in results for n in r.numeric]
    with_tools = [r for r in results if "tools" in r.checks]
    refusals = [
        r
        for r in results
        if r.id in {e["id"] for e in entries if e["expected_outcome"] in REFUSALS}
    ]
    reviewed = [r for r in results if r.critic_passed is not None]
    latencies = sorted(r.latency_ms for r in results) or [0.0]
    metrics = {
        "numerical_accuracy": _ratio(sum(n.passed for n in numeric), len(numeric)),
        "tool_selection_accuracy": _ratio(
            sum(r.checks["tools"] for r in with_tools), len(with_tools)
        ),
        "intent_accuracy": _ratio(sum(r.checks["intent"] for r in results), len(results)),
        "evidence_coverage": _ratio(
            sum(r.findings_with_evidence for r in results), sum(r.findings for r in results)
        ),
        "unsupported_claim_rate": round(
            sum(r.numbers_ungrounded for r in results)
            / max(1, sum(r.numbers_stated for r in results)),
            4,
        ),
        "recommendation_grounding": _ratio(
            sum(r.recommendations_grounded for r in results),
            sum(r.recommendations for r in results),
        ),
        "refusal_accuracy": _ratio(sum(r.passed for r in refusals), len(refusals)),
        "critic_pass_rate": _ratio(sum(bool(r.critic_passed) for r in reviewed), len(reviewed)),
        "analyses_needing_a_critic_loop": float(sum(r.critic_reviews > 1 for r in results)),
        "end_to_end_success_rate": _ratio(sum(r.passed for r in results), len(results)),
        "average_latency_ms": round(statistics.fmean(latencies), 1),
        "p95_latency_ms": round(latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 1),
        "numbers_checked": float(sum(r.numbers_stated for r in results)),
    }
    by_category: dict[str, dict[str, int]] = {}
    for r in results:
        bucket = by_category.setdefault(r.category, {"total": 0, "passed": 0})
        bucket["total"] += 1
        bucket["passed"] += int(r.passed)
    return EvaluationReport(
        generated_at=utcnow(),
        app_version=__version__,
        mode="llm" if llm is not None else "rules",
        llm_model=llm.model if llm is not None else None,
        question_count=len(results),
        metrics=metrics,
        forecast=forecast,
        by_category=by_category,
        results=results,
    )
