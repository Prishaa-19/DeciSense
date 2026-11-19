"""Repositories: the only code that touches ORM rows.

Every read that serves a user takes an `owner` and filters on it. Passing
`owner=None` is reserved for internal callers (the tool executor, the job
runner) that have already been authorized.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import delete, func, select

from decisense.common.clock import ensure_utc, utcnow
from decisense.common.ids import new_id
from decisense.contracts.analysis import AnalysisRecord, AnalysisStatus
from decisense.contracts.api import AnalysisSummary, SessionResponse
from decisense.contracts.dataset import DatasetMeta, DatasetProfile, Transformation
from decisense.contracts.evidence import Evidence
from decisense.contracts.tools import ToolResult
from decisense.storage.database import Database
from decisense.storage.models import AnalysisRow, DatasetRow, EvidenceRow, SessionRow, ToolCallRow


@dataclass(frozen=True)
class StoredDataset:
    meta: DatasetMeta
    raw_key: str
    table_key: str


def _to_stored(row: DatasetRow) -> StoredDataset:
    meta = DatasetMeta(
        id=row.id,
        name=row.name,
        filename=row.filename,
        file_type=row.file_type,
        size_bytes=row.size_bytes,
        content_hash=row.content_hash,
        is_synthetic=row.is_synthetic,
        owner=row.owner,
        created_at=ensure_utc(row.created_at),
        transformations=[Transformation.model_validate(t) for t in row.transformations],
        profile=DatasetProfile.model_validate(row.profile),
    )
    return StoredDataset(meta=meta, raw_key=row.raw_key, table_key=row.table_key)


class DatasetRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    def add(self, meta: DatasetMeta, *, raw_key: str, table_key: str) -> None:
        with self._db.session() as s:
            s.add(
                DatasetRow(
                    id=meta.id,
                    owner=meta.owner,
                    name=meta.name,
                    filename=meta.filename,
                    file_type=meta.file_type,
                    size_bytes=meta.size_bytes,
                    content_hash=meta.content_hash,
                    is_synthetic=meta.is_synthetic,
                    row_count=meta.profile.row_count,
                    column_count=meta.profile.column_count,
                    raw_key=raw_key,
                    table_key=table_key,
                    profile=meta.profile.model_dump(mode="json"),
                    transformations=[t.model_dump(mode="json") for t in meta.transformations],
                    created_at=meta.created_at,
                )
            )

    def get(self, dataset_id: str, owner: str | None = None) -> StoredDataset | None:
        with self._db.session() as s:
            row = s.get(DatasetRow, dataset_id)
            if row is None or (owner is not None and row.owner != owner):
                return None
            return _to_stored(row)

    def list(self, owner: str) -> list[DatasetMeta]:
        with self._db.session() as s:
            rows = s.scalars(
                select(DatasetRow)
                .where(DatasetRow.owner == owner)
                .order_by(DatasetRow.created_at.desc())
            ).all()
            return [_to_stored(r).meta for r in rows]

    def find_by_hash(self, owner: str, content_hash: str) -> StoredDataset | None:
        with self._db.session() as s:
            row = s.scalars(
                select(DatasetRow)
                .where(DatasetRow.owner == owner, DatasetRow.content_hash == content_hash)
                .limit(1)
            ).first()
            return _to_stored(row) if row else None

    def delete(self, dataset_id: str, owner: str) -> bool:
        with self._db.session() as s:
            row = s.get(DatasetRow, dataset_id)
            if row is None or row.owner != owner:
                return False
            session_ids = s.scalars(
                select(SessionRow.id).where(SessionRow.dataset_id == dataset_id)
            ).all()
            if session_ids:
                analysis_ids = s.scalars(
                    select(AnalysisRow.id).where(AnalysisRow.session_id.in_(session_ids))
                ).all()
                if analysis_ids:
                    s.execute(delete(EvidenceRow).where(EvidenceRow.analysis_id.in_(analysis_ids)))
                    s.execute(delete(AnalysisRow).where(AnalysisRow.id.in_(analysis_ids)))
                s.execute(delete(SessionRow).where(SessionRow.id.in_(session_ids)))
            s.delete(row)
            return True


class SessionRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    def create(self, *, owner: str, dataset_id: str, title: str) -> str:
        session_id = new_id("se")
        with self._db.session() as s:
            s.add(
                SessionRow(
                    id=session_id,
                    owner=owner,
                    title=title,
                    dataset_id=dataset_id,
                    created_at=utcnow(),
                )
            )
        return session_id

    def _to_response(self, s: Any, row: SessionRow) -> SessionResponse:
        dataset = s.get(DatasetRow, row.dataset_id)
        count = s.scalar(
            select(func.count()).select_from(AnalysisRow).where(AnalysisRow.session_id == row.id)
        )
        last = s.scalars(
            select(AnalysisRow.question)
            .where(AnalysisRow.session_id == row.id)
            .order_by(AnalysisRow.created_at.desc())
            .limit(1)
        ).first()
        return SessionResponse(
            id=row.id,
            title=row.title,
            dataset_id=row.dataset_id,
            dataset_name=dataset.name if dataset else "(deleted)",
            created_at=ensure_utc(row.created_at),
            analysis_count=int(count or 0),
            last_question=last,
        )

    def get(self, session_id: str, owner: str) -> SessionResponse | None:
        with self._db.session() as s:
            row = s.get(SessionRow, session_id)
            if row is None or row.owner != owner:
                return None
            return self._to_response(s, row)

    def list(self, owner: str) -> list[SessionResponse]:
        with self._db.session() as s:
            rows = s.scalars(
                select(SessionRow)
                .where(SessionRow.owner == owner)
                .order_by(SessionRow.created_at.desc())
            ).all()
            return [self._to_response(s, r) for r in rows]


class AnalysisRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    def create(self, record: AnalysisRecord, *, owner: str) -> None:
        with self._db.session() as s:
            s.add(
                AnalysisRow(
                    id=record.id,
                    session_id=record.session_id,
                    dataset_id=record.dataset_id,
                    owner=owner,
                    question=record.question,
                    status=record.status.value,
                    record=record.model_dump(mode="json"),
                    created_at=record.created_at,
                )
            )

    def save(self, record: AnalysisRecord) -> None:
        with self._db.session() as s:
            row = s.get(AnalysisRow, record.id)
            if row is None:
                raise KeyError(record.id)
            row.status = record.status.value
            row.record = record.model_dump(mode="json")
            row.error = record.error
            row.completed_at = record.completed_at
            row.duration_ms = record.duration_ms
            if record.result is not None:
                row.outcome = record.result.outcome.value
                row.confidence = (
                    record.result.confidence.score if record.result.confidence else None
                )

    def get(self, analysis_id: str, owner: str | None = None) -> AnalysisRecord | None:
        with self._db.session() as s:
            row = s.get(AnalysisRow, analysis_id)
            if row is None or (owner is not None and row.owner != owner):
                return None
            return AnalysisRecord.model_validate(row.record)

    def get_status(self, analysis_id: str) -> AnalysisStatus | None:
        with self._db.session() as s:
            status = s.scalar(select(AnalysisRow.status).where(AnalysisRow.id == analysis_id))
            return AnalysisStatus(status) if status else None

    def set_status(self, analysis_id: str, status: AnalysisStatus) -> None:
        with self._db.session() as s:
            row = s.get(AnalysisRow, analysis_id)
            if row is None:
                raise KeyError(analysis_id)
            row.status = status.value
            row.record = {**row.record, "status": status.value}

    def list_for_session(self, session_id: str, owner: str) -> list[AnalysisSummary]:
        with self._db.session() as s:
            rows = s.scalars(
                select(AnalysisRow)
                .where(AnalysisRow.session_id == session_id, AnalysisRow.owner == owner)
                .order_by(AnalysisRow.created_at.desc())
            ).all()
            return [
                AnalysisSummary(
                    id=r.id,
                    session_id=r.session_id,
                    question=r.question,
                    status=AnalysisStatus(r.status),
                    outcome=r.outcome,
                    confidence=r.confidence,
                    created_at=ensure_utc(r.created_at),
                    duration_ms=r.duration_ms,
                )
                for r in rows
            ]

    def replace_evidence(self, analysis_id: str, evidence: list[Evidence]) -> None:
        with self._db.session() as s:
            s.execute(delete(EvidenceRow).where(EvidenceRow.analysis_id == analysis_id))
            for position, ev in enumerate(evidence):
                s.add(
                    EvidenceRow(
                        id=ev.id,
                        analysis_id=analysis_id,
                        type=ev.type.value,
                        tool=ev.provenance.tool if ev.provenance else None,
                        position=position,
                        payload=ev.model_dump(mode="json"),
                        created_at=ev.created_at,
                    )
                )

    def list_evidence(self, analysis_id: str) -> list[Evidence]:
        with self._db.session() as s:
            rows = s.scalars(
                select(EvidenceRow)
                .where(EvidenceRow.analysis_id == analysis_id)
                .order_by(EvidenceRow.position)
            ).all()
            return [Evidence.model_validate(r.payload) for r in rows]

    def fail_interrupted(self) -> int:
        """Mark analyses left queued/running by a previous process as failed."""
        with self._db.session() as s:
            rows = s.scalars(
                select(AnalysisRow).where(
                    AnalysisRow.status.in_(
                        [AnalysisStatus.QUEUED.value, AnalysisStatus.RUNNING.value]
                    )
                )
            ).all()
            message = "Interrupted: the server restarted before this analysis finished."
            for row in rows:
                row.status = AnalysisStatus.FAILED.value
                row.error = message
                row.record = {
                    **row.record,
                    "status": AnalysisStatus.FAILED.value,
                    "error": message,
                }
            return len(rows)


class ToolCallRepository:
    """Audit log. Stores arguments and SQL, never result rows."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def log(
        self,
        result: ToolResult,
        *,
        dataset_id: str,
        arguments: dict[str, Any],
        tool_version: str,
        duration_ms: float,
        analysis_id: str | None,
    ) -> None:
        with self._db.session() as s:
            s.add(
                ToolCallRow(
                    id=new_id("tc"),
                    analysis_id=analysis_id,
                    dataset_id=dataset_id,
                    tool=result.tool,
                    tool_version=tool_version,
                    arguments=arguments,
                    queries=result.provenance.queries if result.provenance else [],
                    ok=result.ok,
                    error_code=result.error.code.value if result.error else None,
                    error_message=result.error.message if result.error else None,
                    duration_ms=duration_ms,
                    created_at=utcnow(),
                )
            )

    def count(self, *, tool: str | None = None, ok: bool | None = None) -> int:
        with self._db.session() as s:
            stmt = select(func.count()).select_from(ToolCallRow)
            if tool is not None:
                stmt = stmt.where(ToolCallRow.tool == tool)
            if ok is not None:
                stmt = stmt.where(ToolCallRow.ok == ok)
            return int(s.scalar(stmt) or 0)
