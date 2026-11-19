from __future__ import annotations

from fastapi import APIRouter

from decisense import __version__
from decisense.api.deps import Context
from decisense.contracts.api import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(ctx: Context) -> HealthResponse:
    db_ok = ctx.db.ping()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        version=__version__,
        environment=ctx.settings.app_env,
        database=f"{ctx.settings.database_kind}:{'up' if db_ok else 'down'}",
        llm_provider=ctx.settings.llm_provider,
        tool_transport=ctx.settings.tool_transport,
        tools=ctx.tool_count,
    )
