"""End to end over HTTP: upload -> session -> question -> evidence -> recommendation -> why."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from decisense.api.context import AppContext, build_context
from decisense.api.main import create_app
from decisense.common.clock import utcnow
from decisense.common.ids import new_id
from decisense.contracts.analysis import AnalysisRecord, AnalysisStatus
from tests.conftest import REPO_ROOT, make_settings
from tests.helpers import small_retail

API = "/api/v1"


@pytest.fixture(scope="module")
def app_ctx(tmp_path_factory: pytest.TempPathFactory) -> Iterator[AppContext]:
    settings = make_settings(
        tmp_path_factory.mktemp("e2e"), sample_data_dir=REPO_ROOT / "data" / "sample"
    )
    context = build_context(settings, inline_jobs=True)
    yield context
    context.close()


@pytest.fixture(scope="module")
def client(app_ctx: AppContext) -> TestClient:
    return TestClient(create_app(context=app_ctx))


@pytest.fixture(scope="module")
def session_id(client: TestClient) -> str:
    dataset = client.post(f"{API}/datasets/sample", json={"name": "retail"}).json()["dataset"]
    response = client.post(f"{API}/sessions", json={"dataset_id": dataset["id"]})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["title"] == "Analysis of Retail transactions (synthetic)"
    return str(body["id"])


def ask(client: TestClient, session_id: str, question: str) -> dict[str, Any]:
    accepted = client.post(f"{API}/sessions/{session_id}/questions", json={"question": question})
    assert accepted.status_code == 202, accepted.text
    analysis_id = accepted.json()["analysis_id"]
    analysis: dict[str, Any] = client.get(f"{API}/analyses/{analysis_id}").json()["analysis"]
    return analysis


def test_full_journey_from_question_to_why(client: TestClient, session_id: str) -> None:
    analysis = ask(client, session_id, "Why did revenue decline in Q3?")
    assert analysis["status"] == "completed"
    assert analysis["plan"]["intent"]["category"] == "root_cause"
    assert all(step["status"] == "done" for step in analysis["progress"])
    assert analysis["progress"][0]["label"] == "Plan the analysis"
    assert analysis["progress"][-1]["label"] == "Form the answer"

    result = analysis["result"]
    assert result["outcome"] == "answered"
    assert "Electronics" in result["executive_answer"]
    assert {f["type"] for f in result["findings"]} >= {"fact", "inference"}
    assert result["confidence"]["level"] in {"moderate", "high"}
    assert result["charts"]
    recommendation = result["recommendations"][0]
    assert recommendation["finding_ids"]
    assert recommendation["evidence_ids"]

    # Evidence: every finding and recommendation resolves to stored evidence with provenance.
    evidence = client.get(f"{API}/analyses/{analysis['id']}/evidence").json()
    stored = {e["id"]: e for e in evidence["evidence"]}
    assert set(recommendation["evidence_ids"]) <= set(stored)
    for finding in evidence["findings"]:
        assert set(finding["evidence_ids"]) <= set(stored)
    for item in stored.values():
        assert item["provenance"]["tool_version"] == "1.0.0"
        assert len(item["provenance"]["dataset_version"]) == 64
        assert item["provenance"]["queries"]
    kinds = {n["kind"] for n in evidence["graph"]["nodes"]}
    assert kinds == {"dataset", "tool_call", "evidence", "finding", "recommendation"}

    # Why? Recommendation -> finding -> evidence -> calculation (with SQL) -> dataset.
    why = client.get(f"{API}/analyses/{analysis['id']}/explain/{recommendation['id']}")
    assert why.status_code == 200
    chains = why.json()["chains"]
    assert chains
    for chain in chains:
        assert [step["kind"] for step in chain] == [
            "recommendation", "finding", "evidence", "tool_call", "dataset",
        ]  # fmt: skip
        assert chain[3]["detail"]["queries"]
        assert chain[4]["detail"]["name"] == "Retail transactions (synthetic)"

    # Trace: structured steps in order.
    trace = client.get(f"{API}/analyses/{analysis['id']}/trace").json()
    assert trace["status"] == "completed"
    assert trace["trace"][0]["kind"] == "plan"
    assert trace["trace"][-1]["kind"] == "decision"
    assert {e["agent"] for e in trace["trace"]} == {"planner", "data_analyst", "critic", "decision"}

    # The session remembers the analysis.
    listed = client.get(f"{API}/sessions/{session_id}/analyses").json()["analyses"]
    assert analysis["id"] in [a["id"] for a in listed]
    summary = next(a for a in listed if a["id"] == analysis["id"])
    assert summary["outcome"] == "answered"
    assert summary["confidence"] == result["confidence"]["score"]
    session = client.get(f"{API}/sessions/{session_id}").json()
    assert session["analysis_count"] >= 1
    assert any(s["id"] == session_id for s in client.get(f"{API}/sessions").json()["sessions"])


def test_uploaded_file_answers_match_the_data(client: TestClient) -> None:
    frame = small_retail()
    upload = client.post(
        f"{API}/datasets",
        files={"file": ("my_sales.csv", frame.to_csv(index=False).encode(), "text/csv")},
    )
    assert upload.status_code == 201
    session = client.post(
        f"{API}/sessions", json={"dataset_id": upload.json()["dataset"]["id"], "title": "Mine"}
    )
    analysis = ask(client, session.json()["id"], "What was total revenue in 2025?")
    assert analysis["result"]["outcome"] == "answered"
    assert analysis["result"]["recommendations"] == []  # a lookup gets an answer, not advice

    evidence = client.get(f"{API}/analyses/{analysis['id']}/evidence").json()["evidence"]
    expected = float(frame.loc[frame["date"].dt.year == 2025, "revenue"].sum())
    assert evidence[0]["data"]["value"] == pytest.approx(expected, abs=0.01)
    assert evidence[0]["provenance"]["input"]["period"] == "2025"


@pytest.mark.parametrize(
    ("question", "outcome", "fragment"),
    [
        ("What was our profit in 2023?", "insufficient_data", "There is no data for 2023"),
        (
            "What is our employee headcount?",
            "insufficient_data",
            "sufficient information to calculate employees",
        ),
        (
            "Write me a poem about the sea",
            "unsupported",
            "does not appear to be about the uploaded dataset",
        ),
    ],
)
def test_questions_the_data_cannot_answer_are_declined(
    client: TestClient, session_id: str, question: str, outcome: str, fragment: str
) -> None:
    analysis = ask(client, session_id, question)
    assert analysis["status"] == "completed"
    result = analysis["result"]
    assert result["outcome"] == outcome
    assert fragment in result["executive_answer"]
    assert result["recommendations"] == []
    assert result["confidence"] is None


def test_causal_question_gets_facts_and_an_explicit_limit(
    client: TestClient, session_id: str
) -> None:
    analysis = ask(client, session_id, "Did advertising cause the revenue decline?")
    result = analysis["result"]
    assert result["outcome"] == "partial"  # answered as far as the data goes
    answer = result["executive_answer"]
    assert "no data on advertising or marketing spend" in answer
    assert "cannot establish what caused" in answer
    assert "down 11.4%" in answer  # the decline itself is still reported
    assert any("advertising" in limit for limit in result["limitations"])


def test_requests_are_validated_and_missing_things_are_404(
    client: TestClient, session_id: str
) -> None:
    assert (
        client.post(f"{API}/sessions/{session_id}/questions", json={"question": "a"}).status_code
        == 422
    )
    assert client.post(f"{API}/sessions/{session_id}/questions", json={}).status_code == 422
    assert client.post(f"{API}/sessions", json={"dataset_id": "ds_nope"}).status_code == 404
    assert (
        client.post(
            f"{API}/sessions/se_nope/questions", json={"question": "What was revenue?"}
        ).status_code
        == 404
    )
    assert client.get(f"{API}/analyses/an_nope").status_code == 404
    assert client.get(f"{API}/analyses/an_nope/evidence").status_code == 404
    analysis = ask(client, session_id, "What was total revenue in 2025?")
    missing = client.get(f"{API}/analyses/{analysis['id']}/explain/rec_404")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"


def test_cancelling(client: TestClient, session_id: str, app_ctx: AppContext) -> None:
    finished = ask(client, session_id, "How many customers do we have?")
    conflict = client.post(f"{API}/analyses/{finished['id']}/cancel")
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "conflict"

    # A queued analysis that is cancelled never runs.
    session = app_ctx.sessions.get(session_id, "anonymous")
    assert session is not None
    queued = AnalysisRecord(
        id=new_id("an"), session_id=session_id, dataset_id=session.dataset_id,
        question="Why did revenue decline in Q3?", status=AnalysisStatus.QUEUED, created_at=utcnow(),
    )  # fmt: skip
    app_ctx.analyses.create(queued, owner="anonymous")
    cancelled = client.post(f"{API}/analyses/{queued.id}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["analysis"]["status"] == "cancelled"
    app_ctx.jobs.submit(queued.id)
    after = client.get(f"{API}/analyses/{queued.id}").json()["analysis"]
    assert after["status"] == "cancelled"
    assert after["plan"] is None


def test_analyses_are_private_to_their_owner(
    client: TestClient, session_id: str, app_ctx: AppContext
) -> None:
    analysis = ask(client, session_id, "What was total revenue in 2025?")
    assert app_ctx.analyses.get(analysis["id"], "anonymous") is not None
    assert app_ctx.analyses.get(analysis["id"], "someone_else") is None
    assert app_ctx.sessions.get(session_id, "someone_else") is None
    assert app_ctx.analyses.list_for_session(session_id, "someone_else") == []


def test_background_execution_reports_progress_until_done(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, sample_data_dir=REPO_ROOT / "data" / "sample")
    context = build_context(settings)  # default: thread pool, not inline
    client = TestClient(create_app(context=context))
    dataset = client.post(f"{API}/datasets/sample", json={"name": "retail"}).json()["dataset"]
    session = client.post(f"{API}/sessions", json={"dataset_id": dataset["id"]}).json()
    accepted = client.post(
        f"{API}/sessions/{session['id']}/questions",
        json={"question": "What is likely to happen to revenue over the next three months?"},
    )
    assert accepted.status_code == 202
    assert accepted.json()["status"] == "queued"  # the request returned before the work was done

    seen = set()
    deadline = time.monotonic() + 90
    analysis: dict[str, Any] = {}
    while time.monotonic() < deadline:
        analysis = client.get(f"{API}/analyses/{accepted.json()['analysis_id']}").json()["analysis"]
        seen.add(analysis["status"])
        if analysis["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.05)
    assert analysis["status"] == "completed", analysis.get("error")
    assert seen <= {"queued", "running", "completed"}
    assert analysis["result"]["outcome"] == "answered"
    assert analysis["duration_ms"] > 0
    context.close()


def test_analyses_interrupted_by_a_restart_are_marked_failed(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    context = build_context(settings, inline_jobs=True)
    meta = context.ingestion.ingest(
        filename="s.csv", data=small_retail().to_csv(index=False).encode(), owner="anonymous"
    )
    session = context.sessions.create(owner="anonymous", dataset_id=meta.id, title="t")
    stuck = AnalysisRecord(
        id=new_id("an"), session_id=session, dataset_id=meta.id, question="What was revenue?",
        status=AnalysisStatus.RUNNING, created_at=utcnow(),
    )  # fmt: skip
    context.analyses.create(stuck, owner="anonymous")
    with TestClient(create_app(context=context)) as client:  # runs startup
        analysis = client.get(f"{API}/analyses/{stuck.id}").json()["analysis"]
    assert analysis["status"] == "failed"
    assert "server restarted" in analysis["error"]
