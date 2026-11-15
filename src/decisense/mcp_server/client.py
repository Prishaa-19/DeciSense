"""MCP-backed `ToolClient` and the factory that picks a transport."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastmcp import Client
from pydantic import ValidationError

from decisense.common.logging import get_logger
from decisense.contracts.tools import ToolError, ToolErrorCode, ToolResult
from decisense.mcp_server.server import build_mcp_server
from decisense.storage.repositories import DatasetRepository
from decisense.tools.client import InProcessToolClient, ToolClient
from decisense.tools.executor import ToolExecutor, ToolScope

log = get_logger(__name__)


class McpToolClient:
    """Calls tools through an open MCP client session."""

    transport = "mcp"

    def __init__(self, client: Client[Any]) -> None:
        self._client = client

    async def call(self, tool: str, arguments: dict[str, Any]) -> ToolResult:
        try:
            response = await self._client.call_tool(tool, arguments, raise_on_error=False)
        except Exception as exc:
            log.warning("mcp_call_failed", tool=tool, error_type=type(exc).__name__)
            return ToolResult(
                ok=False,
                tool=tool,
                error=ToolError(
                    code=ToolErrorCode.EXECUTION_ERROR,
                    message=f"The MCP call failed ({type(exc).__name__}).",
                    retryable=True,
                ),
            )
        if response.structured_content:
            try:
                return ToolResult.model_validate(response.structured_content)
            except ValidationError:
                log.warning("mcp_unexpected_payload", tool=tool)
        # No envelope: the server rejected the call before it reached a tool.
        text = " ".join(str(getattr(block, "text", "")) for block in response.content).strip()
        code = (
            ToolErrorCode.UNKNOWN_TOOL
            if "unknown tool" in text.lower()
            else ToolErrorCode.EXECUTION_ERROR
        )
        return ToolResult(
            ok=False,
            tool=tool,
            error=ToolError(code=code, message=text[:300] or "The MCP server returned no result."),
        )

    async def list_tools(self) -> list[str]:
        return [tool.name for tool in await self._client.list_tools()]


@asynccontextmanager
async def open_tool_client(
    transport: str,
    executor: ToolExecutor,
    scope: ToolScope,
    datasets: DatasetRepository | None = None,
) -> AsyncIterator[ToolClient]:
    """Open a tool client for one analysis.

    `mcp`        a server instance bound to `scope`, reached over FastMCP's in-memory
                 transport: real MCP requests and responses, no subprocess or socket.
    `inprocess`  direct calls to the executor.
    """
    if transport == "inprocess":
        yield InProcessToolClient(executor, scope)
        return
    server = build_mcp_server(executor, scope, datasets)
    async with Client(server) as client:
        yield McpToolClient(client)
