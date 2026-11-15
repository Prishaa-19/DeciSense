"""Application context: the object graph built once at startup.

There is no hidden global state. `create_app` builds one `AppContext` and
stores it on `app.state`; request handlers receive it through a dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

from decisense.common.config import Settings
from decisense.ingestion.service import IngestionService
from decisense.storage.database import Database
from decisense.storage.object_store import LocalObjectStore, ObjectStore
from decisense.storage.repositories import (
    AnalysisRepository,
    DatasetRepository,
    SessionRepository,
    ToolCallRepository,
)
from decisense.tools.executor import ToolExecutor
from decisense.tools.handlers import default_registry
from decisense.tools.registry import ToolRegistry


@dataclass
class AppContext:
    settings: Settings
    db: Database
    store: ObjectStore
    datasets: DatasetRepository
    sessions: SessionRepository
    analyses: AnalysisRepository
    tool_calls: ToolCallRepository
    ingestion: IngestionService
    registry: ToolRegistry
    executor: ToolExecutor

    @property
    def tool_count(self) -> int:
        return len(self.registry)

    def close(self) -> None:
        self.executor.close()
        self.db.dispose()


def build_context(settings: Settings) -> AppContext:
    db = Database(settings.database_url)
    db.create_all()
    store = LocalObjectStore(settings.storage_root)
    datasets = DatasetRepository(db)
    tool_calls = ToolCallRepository(db)
    registry = default_registry()
    return AppContext(
        settings=settings,
        db=db,
        store=store,
        datasets=datasets,
        sessions=SessionRepository(db),
        analyses=AnalysisRepository(db),
        tool_calls=tool_calls,
        ingestion=IngestionService(settings, store, datasets),
        registry=registry,
        executor=ToolExecutor(
            registry,
            datasets,
            store,
            timeout_seconds=settings.tool_timeout_seconds,
            audit=tool_calls,
        ),
    )
