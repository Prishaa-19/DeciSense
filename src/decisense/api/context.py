"""Application context: the object graph built once at startup.

There is no hidden global state. `create_app` builds one `AppContext` and
stores it on `app.state`; request handlers receive it through a dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

from decisense.api.ratelimit import RateLimiter
from decisense.common.config import Settings
from decisense.ingestion.service import IngestionService
from decisense.llm.base import LLMProvider
from decisense.llm.factory import build_llm
from decisense.orchestration.jobs import InlineJobRunner, JobRunner, ThreadJobRunner
from decisense.orchestration.runner import AnalysisRunner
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


class _FromSettings:
    """Marker: build the LLM provider from the settings."""


FROM_SETTINGS = _FromSettings()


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
    llm: LLMProvider | None
    runner: AnalysisRunner
    jobs: JobRunner
    rate_limits: dict[str, RateLimiter]

    @property
    def tool_count(self) -> int:
        return len(self.registry)

    def close(self) -> None:
        self.jobs.shutdown()
        self.executor.close()
        self.db.dispose()


def build_context(
    settings: Settings,
    *,
    llm: LLMProvider | _FromSettings | None = FROM_SETTINGS,
    inline_jobs: bool | None = None,
) -> AppContext:
    """Wire everything together.

    `llm` lets a caller inject a provider (tests use a scripted one); by default it is
    built from the settings. `inline_jobs` runs analyses synchronously instead of on the
    thread pool.
    """
    db = Database(settings.database_url)
    db.create_all()
    store = LocalObjectStore(settings.storage_root)
    datasets = DatasetRepository(db)
    analyses = AnalysisRepository(db)
    tool_calls = ToolCallRepository(db)
    registry = default_registry()
    executor = ToolExecutor(
        registry,
        datasets,
        store,
        timeout_seconds=settings.tool_timeout_seconds,
        memory_limit=settings.duckdb_memory_limit,
        audit=tool_calls,
    )
    provider = build_llm(settings) if isinstance(llm, _FromSettings) else llm
    runner = AnalysisRunner(
        settings=settings, executor=executor, datasets=datasets, analyses=analyses, llm=provider
    )
    run_inline = settings.run_analyses_inline if inline_jobs is None else inline_jobs
    jobs: JobRunner = (
        InlineJobRunner(runner)
        if run_inline
        else ThreadJobRunner(runner, max_workers=settings.max_concurrent_analyses)
    )
    return AppContext(
        settings=settings,
        db=db,
        store=store,
        datasets=datasets,
        sessions=SessionRepository(db),
        analyses=analyses,
        tool_calls=tool_calls,
        ingestion=IngestionService(settings, store, datasets),
        registry=registry,
        executor=executor,
        llm=provider,
        runner=runner,
        jobs=jobs,
        rate_limits={
            "analyses": RateLimiter(settings.rate_limit_analyses_per_hour),
            "datasets": RateLimiter(settings.rate_limit_datasets_per_hour),
        },
    )
