"""`ToolClient`: the only way agents reach analytics.

Agents depend on this protocol and nothing below it. Whether a call travels
over the MCP protocol or goes straight to the executor is decided by whoever
constructs the client (see `decisense.mcp_server.client.open_tool_client`).
"""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

from decisense.contracts.tools import ToolResult
from decisense.tools.executor import ToolExecutor, ToolScope


class ToolClient(Protocol):
    transport: str

    async def call(self, tool: str, arguments: dict[str, Any]) -> ToolResult: ...

    async def list_tools(self) -> list[str]: ...


class InProcessToolClient:
    """Calls the executor directly. Used for debugging and to measure protocol overhead."""

    transport = "inprocess"

    def __init__(self, executor: ToolExecutor, scope: ToolScope) -> None:
        self._executor = executor
        self._scope = scope

    async def call(self, tool: str, arguments: dict[str, Any]) -> ToolResult:
        return await asyncio.to_thread(self._executor.execute, tool, arguments, self._scope)

    async def list_tools(self) -> list[str]:
        return self._executor.registry.names()
