from __future__ import annotations

from fastapi import APIRouter

from decisense.api.deps import AnalysisLimit, Context, Principal
from decisense.common.clock import utcnow
from decisense.common.errors import NotFoundError
from decisense.common.ids import new_id
from decisense.contracts.analysis import AnalysisRecord, AnalysisStatus
from decisense.contracts.api import (
    AnalysisAccepted,
    AnalysisListResponse,
    QuestionCreate,
    SessionCreate,
    SessionListResponse,
    SessionResponse,
)

router = APIRouter(prefix="/sessions", tags=["sessions"])


def _session(ctx: Context, session_id: str, principal: str) -> SessionResponse:
    session = ctx.sessions.get(session_id, principal)
    if session is None:
        raise NotFoundError("Session not found.")
    return session


@router.post("", response_model=SessionResponse, status_code=201)
def create_session(body: SessionCreate, ctx: Context, principal: Principal) -> SessionResponse:
    stored = ctx.datasets.get(body.dataset_id, principal)
    if stored is None:
        raise NotFoundError("Dataset not found.")
    title = (body.title or "").strip() or f"Analysis of {stored.meta.name}"
    session_id = ctx.sessions.create(owner=principal, dataset_id=stored.meta.id, title=title[:200])
    return _session(ctx, session_id, principal)


@router.get("", response_model=SessionListResponse)
def list_sessions(ctx: Context, principal: Principal) -> SessionListResponse:
    return SessionListResponse(sessions=ctx.sessions.list(principal))


@router.get("/{session_id}", response_model=SessionResponse)
def get_session(session_id: str, ctx: Context, principal: Principal) -> SessionResponse:
    return _session(ctx, session_id, principal)


@router.get("/{session_id}/analyses", response_model=AnalysisListResponse)
def list_analyses(session_id: str, ctx: Context, principal: Principal) -> AnalysisListResponse:
    _session(ctx, session_id, principal)
    return AnalysisListResponse(analyses=ctx.analyses.list_for_session(session_id, principal))


@router.post(
    "/{session_id}/questions",
    response_model=AnalysisAccepted,
    status_code=202,
    dependencies=[AnalysisLimit],
)
def ask_question(
    session_id: str, body: QuestionCreate, ctx: Context, principal: Principal
) -> AnalysisAccepted:
    """Queue an analysis. The request returns at once; poll GET /analyses/{id} for progress."""
    session = _session(ctx, session_id, principal)
    record = AnalysisRecord(
        id=new_id("an"),
        session_id=session.id,
        dataset_id=session.dataset_id,
        question=" ".join(body.question.split()),
        status=AnalysisStatus.QUEUED,
        created_at=utcnow(),
    )
    ctx.analyses.create(record, owner=principal)
    ctx.jobs.submit(record.id)
    return AnalysisAccepted(analysis_id=record.id, session_id=session.id, status=record.status)
