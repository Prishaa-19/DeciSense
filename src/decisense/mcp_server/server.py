"""The Analytics MCP server.

Every tool in the registry is exposed as an MCP tool with the JSON Schema of
its Pydantic input model and of its result envelope. The server adds no logic:
`RegistryTool.run` hands the raw arguments to the `ToolExecutor`, which
validates, executes and audits exactly as it does for an in-process call.

A server instance is bound to one `ToolScope`. Inside the application each
analysis gets its own server instance scoped to that analysis's dataset, so a
tool call cannot reach another session's data. Run standalone (`decisense-mcp`)
the scope is the configured owner's datasets.

Besides tools, the server exposes one resource, `decisense://datasets`, so that
an external client can discover dataset ids.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from fastmcp import FastMCP
from fastmcp.tools import Tool
from fastmcp.tools import ToolResult as McpToolResult
from mcp.types import ToolAnnotations
from pydantic import PrivateAttr

from decisense import __version__
from decisense.common.config import Settings
from decisense.common.logging import configure_logging
from decisense.storage.database import Database
from decisense.storage.object_store import LocalObjectStore
from decisense.storage.repositories import DatasetRepository, ToolCallRepository
from decisense.tools.executor import ToolExecutor, ToolScope
from decisense.tools.handlers import default_registry
from decisense.tools.registry import ToolSpec

SERVER_NAME = "decisense-analytics"
DATASETS_RESOURCE_URI = "decisense://datasets"
INSTRUCTIONS = (
    "Deterministic analytics over uploaded business datasets. Read the resource "
    f"{DATASETS_RESOURCE_URI} to find dataset ids, then call inspect_dataset to learn a dataset's "
    "columns and metric catalog. Tools accept only metric and column names from that catalog. "
    "Periods are written as YYYY, YYYY-Qn, YYYY-MM, YYYY-MM-DD or YYYY-MM-DD..YYYY-MM-DD. "
    "Every result is an envelope {ok, tool, output, error, provenance}; when ok is false, "
    "error.code says why. Numbers in outputs are computed from the data and can be quoted; "
    "elasticity and regression results are associations, not causal effects."
)


class RegistryTool(Tool):
    """An MCP tool backed by a `ToolSpec`."""

    _spec: ToolSpec = PrivateAttr()
    _executor: ToolExecutor = PrivateAttr()
    _scope: ToolScope = PrivateAttr()

    @classmethod
    def build(cls, spec: ToolSpec, executor: ToolExecutor, scope: ToolScope) -> RegistryTool:
        tool = cls(
            name=spec.name,
            version=spec.version,
            description=spec.description,
            parameters=spec.input_model.model_json_schema(),
            output_schema=spec.envelope_model().model_json_schema(),
            annotations=ToolAnnotations(
                read_only_hint=True, idempotent_hint=True, open_world_hint=False
            ),
            meta={"decisense": {"agents": [a.value for a in spec.agents]}},
        )
        tool._spec = spec
        tool._executor = executor
        tool._scope = scope
        return tool

    async def run(self, arguments: dict[str, Any]) -> McpToolResult:
        result = await asyncio.to_thread(
            self._executor.execute, self._spec.name, arguments, self._scope
        )
        return McpToolResult(
            structured_content=result.model_dump(mode="json"), is_error=not result.ok
        )


def build_mcp_server(
    executor: ToolExecutor, scope: ToolScope, datasets: DatasetRepository | None = None
) -> FastMCP:
    server: FastMCP = FastMCP(SERVER_NAME, instructions=INSTRUCTIONS, version=__version__)
    for spec in executor.registry.specs():
        server.add_tool(RegistryTool.build(spec, executor, scope))

    if datasets is not None:

        @server.resource(
            DATASETS_RESOURCE_URI,
            name="datasets",
            description="Datasets available to this session: id, name, size and date coverage.",
            mime_type="application/json",
        )
        def list_datasets() -> str:
            listing = []
            for meta in datasets.list(scope.owner or "anonymous"):
                if scope.dataset_ids is not None and meta.id not in scope.dataset_ids:
                    continue
                coverage = meta.profile.date_range
                listing.append(
                    {
                        "id": meta.id,
                        "name": meta.name,
                        "rows": meta.profile.row_count,
                        "columns": meta.profile.column_count,
                        "is_synthetic": meta.is_synthetic,
                        "date_start": coverage.start.date().isoformat() if coverage else None,
                        "date_end": coverage.end.date().isoformat() if coverage else None,
                    }
                )
            return json.dumps(listing)

    return server


def build_standalone(settings: Settings, owner: str = "anonymous") -> FastMCP:
    """Server for external MCP clients, reading the same storage as the API."""
    db = Database(settings.database_url)
    db.create_all()
    datasets = DatasetRepository(db)
    executor = ToolExecutor(
        default_registry(),
        datasets,
        LocalObjectStore(settings.storage_root),
        timeout_seconds=settings.tool_timeout_seconds,
        memory_limit=settings.duckdb_memory_limit,
        audit=ToolCallRepository(db),
    )
    return build_mcp_server(executor, ToolScope(owner=owner), datasets)


def run() -> None:
    parser = argparse.ArgumentParser(description="DeciSense analytics MCP server")
    parser.add_argument("--http", action="store_true", help="serve over HTTP instead of stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--owner", default="anonymous", help="principal whose datasets are exposed")
    options = parser.parse_args()

    settings = Settings()
    configure_logging(settings.log_level, settings.log_format)  # logs go to stderr, never stdout
    server = build_standalone(settings, options.owner)
    if options.http:
        server.run(transport="http", host=options.host, port=options.port, show_banner=False)
    else:
        server.run(show_banner=False)
