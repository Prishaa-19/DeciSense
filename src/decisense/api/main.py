"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from decisense import __version__
from decisense.api.context import AppContext, build_context
from decisense.api.errors import install_error_handlers
from decisense.api.middleware import RequestContextMiddleware
from decisense.api.routes import analyses, datasets, health, sessions, tools
from decisense.common.config import Settings
from decisense.common.logging import configure_logging, get_logger
from decisense.common.telemetry import configure_tracing

log = get_logger(__name__)

API_PREFIX = "/api/v1"


def create_app(settings: Settings | None = None, context: AppContext | None = None) -> FastAPI:
    settings = settings or (context.settings if context else Settings())
    configure_logging(settings.log_level, settings.log_format)
    if settings.otel_endpoint:
        configure_tracing(settings.otel_endpoint)
    ctx = context or build_context(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        interrupted = ctx.analyses.fail_interrupted()
        log.info(
            "startup",
            version=__version__,
            environment=settings.app_env,
            database=settings.database_kind,
            llm_provider=settings.llm_provider,
            interrupted_analyses=interrupted,
        )
        yield
        ctx.close()

    app = FastAPI(
        title="DeciSense API",
        version=__version__,
        description="Evidence-backed decision intelligence.",
        lifespan=lifespan,
    )
    app.state.ctx = ctx
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["content-type", "x-api-key", "x-request-id"],
        expose_headers=["x-request-id"],
    )
    install_error_handlers(app)
    app.include_router(health.router, prefix=API_PREFIX)
    app.include_router(datasets.router, prefix=API_PREFIX)
    app.include_router(tools.router, prefix=API_PREFIX)
    app.include_router(sessions.router, prefix=API_PREFIX)
    app.include_router(analyses.router, prefix=API_PREFIX)
    return app


def run() -> None:
    import uvicorn

    uvicorn.run("decisense.api.main:create_app", factory=True, host="127.0.0.1", port=8000)
