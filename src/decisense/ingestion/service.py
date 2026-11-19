"""Ingestion pipeline: bytes in, profiled dataset out."""

from __future__ import annotations

import hashlib
import io
import re
import time
from pathlib import PurePath

from decisense.common.clock import utcnow
from decisense.common.config import Settings
from decisense.common.ids import new_id
from decisense.common.logging import get_logger
from decisense.contracts.dataset import DatasetMeta, Transformation
from decisense.ingestion.normalize import normalize_table
from decisense.ingestion.parser import parse_file
from decisense.ingestion.profiler import profile_table
from decisense.storage.object_store import ObjectStore
from decisense.storage.repositories import DatasetRepository

log = get_logger(__name__)

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._ \-]")


def safe_display_filename(filename: str) -> str:
    """Filename for display only. It is never used to build a storage path."""
    name = PurePath(filename.replace("\\", "/")).name
    name = _UNSAFE_FILENAME.sub("_", name).strip(" .")
    return name[:200] or "upload"


class IngestionService:
    def __init__(self, settings: Settings, store: ObjectStore, datasets: DatasetRepository) -> None:
        self._settings = settings
        self._store = store
        self._datasets = datasets

    def ingest(
        self,
        *,
        filename: str,
        data: bytes,
        owner: str,
        name: str | None = None,
        is_synthetic: bool = False,
    ) -> DatasetMeta:
        started = time.perf_counter()
        display_name = safe_display_filename(filename)
        content_hash = hashlib.sha256(data).hexdigest()

        # Same bytes from the same owner: return the existing dataset instead of a copy.
        existing = self._datasets.find_by_hash(owner, content_hash)
        if existing is not None:
            log.info("dataset_reused", dataset_id=existing.meta.id)
            return existing.meta

        parsed = parse_file(
            display_name,
            data,
            max_bytes=self._settings.max_upload_bytes,
            max_rows=self._settings.max_rows,
            max_columns=self._settings.max_columns,
        )
        parse_ms = (time.perf_counter() - started) * 1000

        t0 = time.perf_counter()
        table = normalize_table(parsed.frame)
        profile = profile_table(table.frame, table.original_names, table.warnings)
        profile_ms = (time.perf_counter() - t0) * 1000

        dataset_id = new_id("ds")
        raw_key = f"datasets/{dataset_id}/raw.{parsed.file_type}"
        table_key = f"datasets/{dataset_id}/table.parquet"
        buffer = io.BytesIO()
        table.frame.to_parquet(buffer, index=False, engine="pyarrow")
        self._store.put(raw_key, data)
        self._store.put(table_key, buffer.getvalue())

        transformations = [
            Transformation(step="file_note", detail=note) for note in parsed.notes
        ] + table.transformations
        meta = DatasetMeta(
            id=dataset_id,
            name=(name or PurePath(display_name).stem)[:200],
            filename=display_name,
            file_type=parsed.file_type,
            size_bytes=len(data),
            content_hash=content_hash,
            is_synthetic=is_synthetic,
            owner=owner,
            created_at=utcnow(),
            transformations=transformations,
            profile=profile,
        )
        try:
            self._datasets.add(meta, raw_key=raw_key, table_key=table_key)
        except Exception:
            self._store.delete_prefix(f"datasets/{dataset_id}")
            raise

        log.info(
            "dataset_ingested",
            dataset_id=dataset_id,
            file_type=parsed.file_type,
            size_bytes=len(data),
            rows=profile.row_count,
            columns=profile.column_count,
            parse_ms=round(parse_ms, 1),
            profile_ms=round(profile_ms, 1),
            total_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        return meta

    def delete(self, dataset_id: str, owner: str) -> bool:
        deleted = self._datasets.delete(dataset_id, owner)
        if deleted:
            self._store.delete_prefix(f"datasets/{dataset_id}")
        return deleted
