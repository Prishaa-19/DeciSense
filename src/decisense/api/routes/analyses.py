from __future__ import annotations

from fastapi import APIRouter

from decisense.api.deps import Context, Principal
from decisense.common.errors import ConflictError, NotFoundError
from decisense.contracts.analysis import AnalysisRecord, AnalysisStatus
from decisense.contracts.api import AnalysisResponse, EvidenceResponse, TraceResponse
from decisense.contracts.evidence import Explanation
from decisense.evidence.graph import build_graph, explain

router = APIRouter(prefix="/analyses", tags=["analyses"])


def _record(ctx: Context, analysis_id: str, principal: str) -> AnalysisRecord:
    record = ctx.analyses.get(analysis_id, principal)
    if record is None:
        raise NotFoundError("Analysis not found.")
    return record


def _dataset_name(ctx: Context, record: AnalysisRecord) -> str:
    stored = ctx.datasets.get(record.dataset_id)
    return stored.meta.name if stored else "(deleted dataset)"


@router.get("/{analysis_id}", response_model=AnalysisResponse)
def get_analysis(analysis_id: str, ctx: Context, principal: Principal) -> AnalysisResponse:
    return AnalysisResponse(analysis=_record(ctx, analysis_id, principal))


@router.get("/{analysis_id}/evidence", response_model=EvidenceResponse)
def get_evidence(analysis_id: str, ctx: Context, principal: Principal) -> EvidenceResponse:
    """Evidence, the findings that cite it, and the graph linking dataset to recommendation."""
    record = _record(ctx, analysis_id, principal)
    evidence = ctx.analyses.list_evidence(record.id)
    findings = record.result.findings if record.result else []
    recommendations = record.result.recommendations if record.result else []
    return EvidenceResponse(
        analysis_id=record.id,
        evidence=evidence,
        findings=findings,
        graph=build_graph(
            dataset_id=record.dataset_id,
            dataset_name=_dataset_name(ctx, record),
            evidence=evidence,
            findings=findings,
            recommendations=recommendations,
        ),
    )


@router.get("/{analysis_id}/trace", response_model=TraceResponse)
def get_trace(analysis_id: str, ctx: Context, principal: Principal) -> TraceResponse:
    record = _record(ctx, analysis_id, principal)
    return TraceResponse(analysis_id=record.id, status=record.status, trace=record.trace)


@router.get("/{analysis_id}/explain/{recommendation_id}", response_model=Explanation)
def explain_recommendation(
    analysis_id: str, recommendation_id: str, ctx: Context, principal: Principal
) -> Explanation:
    """Why this recommendation: recommendation -> finding -> evidence -> calculation -> dataset."""
    record = _record(ctx, analysis_id, principal)
    recommendations = record.result.recommendations if record.result else []
    recommendation = next((r for r in recommendations if r.id == recommendation_id), None)
    if recommendation is None or record.result is None:
        raise NotFoundError("Recommendation not found.")
    return explain(
        recommendation,
        findings=record.result.findings,
        evidence=ctx.analyses.list_evidence(record.id),
        dataset_name=_dataset_name(ctx, record),
    )


@router.post("/{analysis_id}/cancel", response_model=AnalysisResponse)
def cancel_analysis(analysis_id: str, ctx: Context, principal: Principal) -> AnalysisResponse:
    record = _record(ctx, analysis_id, principal)
    if record.status not in (AnalysisStatus.QUEUED, AnalysisStatus.RUNNING):
        raise ConflictError(f"The analysis is already {record.status.value}.")
    # Cooperative: the runner sees the new status at the next graph node and stops.
    ctx.analyses.set_status(record.id, AnalysisStatus.CANCELLED)
    return AnalysisResponse(analysis=_record(ctx, analysis_id, principal))
