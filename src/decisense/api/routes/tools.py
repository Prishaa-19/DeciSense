from __future__ import annotations

from fastapi import APIRouter

from decisense.api.deps import Context, Principal
from decisense.contracts.api import ToolListResponse

router = APIRouter(tags=["tools"])


@router.get("/tools", response_model=ToolListResponse)
def list_tools(ctx: Context, _principal: Principal) -> ToolListResponse:
    """The tool catalog: the same names, descriptions and schemas the MCP server serves."""
    return ToolListResponse(tools=ctx.registry.info())
