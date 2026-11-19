"""The analytics MCP server, exercised through the MCP protocol (in-memory transport)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

import pytest
from fastmcp import Client

from decisense.api.context import AppContext
from decisense.contracts.tools import ToolErrorCode, ToolResult
from decisense.mcp_server.client import McpToolClient, open_tool_client
from decisense.mcp_server.server import (
    DATASETS_RESOURCE_URI,
    SERVER_NAME,
    build_mcp_server,
    build_standalone,
)
from decisense.tools.client import InProcessToolClient
from decisense.tools.executor import ToolExecutor, ToolScope
from decisense.tools.handlers import default_registry
from tests.conftest import make_settings
from tests.helpers import small_retail
from tests.integration.test_tool_executor import EXAMPLE_CALLS, _probe, _slow_query

T = TypeVar("T")


def run(coroutine: Awaitable[T]) -> T:
    return asyncio.run(coroutine)  # type: ignore[arg-type]


@pytest.fixture
def dataset_id(ctx: AppContext) -> str:
    csv = small_retail().to_csv(index=False).encode()
    return ctx.ingestion.ingest(
        filename="retail.csv", data=csv, owner="anonymous", name="retail"
    ).id


@pytest.fixture
def executor(ctx: AppContext) -> ToolExecutor:
    return ToolExecutor(
        default_registry(), ctx.datasets, ctx.store, timeout_seconds=30, audit=ctx.tool_calls
    )


def with_client(
    executor: ToolExecutor,
    scope: ToolScope,
    body: Callable[[Client[Any]], Awaitable[T]],
    ctx: AppContext | None = None,
) -> T:
    async def main() -> T:
        server = build_mcp_server(executor, scope, ctx.datasets if ctx else None)
        async with Client(server) as client:
            return await body(client)

    return run(main())


# --------------------------------------------------------------------------- discovery


def test_server_lists_every_registry_tool_with_schemas(executor: ToolExecutor) -> None:
    async def body(client: Client[Any]) -> list[Any]:
        return await client.list_tools()

    tools = {tool.name: tool for tool in with_client(executor, ToolScope(), body)}
    assert set(tools) == set(executor.registry.names())
    assert len(tools) == 13

    for name, tool in tools.items():
        spec = executor.registry.get(name)
        assert spec is not None
        assert tool.description == spec.description

        # Input schema is the Pydantic input model's schema: typed, closed, dataset-scoped.
        schema = tool.input_schema
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert "dataset_id" in schema["required"]
        assert set(schema["properties"]) == set(spec.input_model.model_fields)

        # Output schema is the result envelope.
        output = tool.output_schema
        assert output is not None
        assert {"ok", "tool", "output", "error", "provenance"} <= set(output["properties"])
        assert set(output["required"]) == {"ok", "tool"}

        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.meta is not None
        assert tool.meta["decisense"]["agents"] == [a.value for a in spec.agents]
        assert tool.meta["fastmcp"]["version"] == spec.version

    compare = tools["compare_periods"].input_schema
    assert set(compare["required"]) == {
        "dataset_id",
        "metric",
        "current_period",
        "comparison_period",
    }
    assert "YYYY-Qn" in compare["properties"]["current_period"]["description"]


def test_server_identity_and_instructions(executor: ToolExecutor) -> None:
    server = build_mcp_server(executor, ToolScope())
    assert server.name == SERVER_NAME
    assert server.instructions is not None
    assert "inspect_dataset" in server.instructions
    assert DATASETS_RESOURCE_URI in server.instructions


# --------------------------------------------------------------------------- calls


@pytest.mark.parametrize("tool", sorted(EXAMPLE_CALLS))
def test_every_tool_gives_the_same_answer_over_mcp_as_in_process(
    tool: str, executor: ToolExecutor, dataset_id: str
) -> None:
    arguments = {"dataset_id": dataset_id, **EXAMPLE_CALLS[tool]}
    scope = ToolScope(owner="anonymous", dataset_ids=frozenset({dataset_id}))

    async def main() -> tuple[ToolResult, ToolResult]:
        async with open_tool_client("mcp", executor, scope) as mcp_client:
            assert mcp_client.transport == "mcp"
            over_mcp = await mcp_client.call(tool, arguments)
        async with open_tool_client("inprocess", executor, scope) as direct_client:
            assert direct_client.transport == "inprocess"
            direct = await direct_client.call(tool, arguments)
        return over_mcp, direct

    over_mcp, direct = run(main())
    assert over_mcp.ok, over_mcp.error
    assert over_mcp.output == direct.output
    assert over_mcp.provenance is not None
    assert direct.provenance is not None
    assert over_mcp.provenance.queries == direct.provenance.queries
    assert over_mcp.provenance.input == direct.provenance.input
    assert over_mcp.provenance.dataset_version == direct.provenance.dataset_version


def test_raw_protocol_result_carries_the_envelope_as_structured_and_text_content(
    executor: ToolExecutor, dataset_id: str
) -> None:
    async def body(client: Client[Any]) -> Any:
        return await client.call_tool(
            "compare_periods",
            {
                "dataset_id": dataset_id,
                "metric": "revenue",
                "current_period": "2025-Q3",
                "comparison_period": "2025-Q2",
            },
        )

    result = with_client(executor, ToolScope(), body)
    assert result.is_error is False
    envelope = result.structured_content
    assert envelope["ok"] is True
    assert envelope["tool"] == "compare_periods"
    assert envelope["provenance"]["tool_version"] == "1.0.0"

    frame = small_retail()
    quarter = frame["date"].dt.to_period("Q").astype(str)
    q3 = float(frame.loc[quarter == "2025Q3", "revenue"].sum())
    q2 = float(frame.loc[quarter == "2025Q2", "revenue"].sum())
    assert envelope["output"]["current_value"] == pytest.approx(q3, abs=0.01)
    assert envelope["output"]["comparison_value"] == pytest.approx(q2, abs=0.01)
    assert envelope["output"]["percentage_change"] == pytest.approx(100 * (q3 - q2) / q2, abs=1e-3)

    # Clients that ignore structured content still get the same JSON as text.
    assert json.loads(result.content[0].text) == envelope


# --------------------------------------------------------------------------- failures


def test_tool_errors_are_protocol_errors_that_still_carry_the_typed_envelope(
    executor: ToolExecutor, dataset_id: str
) -> None:
    async def body(client: Client[Any]) -> Any:
        return await client.call_tool(
            "calculate_kpi", {"dataset_id": dataset_id, "metric": "profit_per_employee"},
            raise_on_error=False,
        )  # fmt: skip

    result = with_client(executor, ToolScope(), body)
    assert result.is_error is True
    assert result.structured_content["ok"] is False
    assert result.structured_content["output"] is None
    assert result.structured_content["error"]["code"] == "metric_unavailable"
    assert "revenue" in result.structured_content["error"]["details"]["available_metrics"]


@pytest.mark.parametrize(
    ("tool", "arguments", "code"),
    [
        ("calculate_kpi", {}, ToolErrorCode.INVALID_INPUT),
        ("calculate_kpi", {"metric": "revenue", "surprise": True}, ToolErrorCode.INVALID_INPUT),
        ("run_sql", {"sql": "DELETE FROM dataset"}, ToolErrorCode.SQL_REJECTED),
        ("forecast", {"metric": "revenue", "horizon": 500}, ToolErrorCode.INVALID_INPUT),
        ("teleport", {}, ToolErrorCode.UNKNOWN_TOOL),
    ],
)
def test_mcp_client_maps_every_failure_to_a_typed_error(
    executor: ToolExecutor,
    dataset_id: str,
    tool: str,
    arguments: dict[str, Any],
    code: ToolErrorCode,
) -> None:
    async def main() -> ToolResult:
        async with open_tool_client("mcp", executor, ToolScope()) as client:
            return await client.call(tool, {"dataset_id": dataset_id, **arguments})

    result = run(main())
    assert not result.ok
    assert result.output is None
    assert result.error is not None
    assert result.error.code is code


def test_timeout_is_reported_through_mcp(ctx: AppContext, dataset_id: str) -> None:
    registry = default_registry().with_extra(_probe("slow_query", _slow_query))
    slow = ToolExecutor(registry, ctx.datasets, ctx.store, timeout_seconds=0.5)

    async def main() -> ToolResult:
        async with open_tool_client("mcp", slow, ToolScope()) as client:
            return await client.call("slow_query", {"dataset_id": dataset_id})

    result = run(main())
    assert result.error is not None
    assert result.error.code is ToolErrorCode.TIMEOUT
    assert result.error.retryable is True


# --------------------------------------------------------------------------- scope


def test_a_session_scoped_server_cannot_reach_another_dataset(
    ctx: AppContext, executor: ToolExecutor, dataset_id: str
) -> None:
    other_csv = small_retail(seed=11).to_csv(index=False).encode()
    other = ctx.ingestion.ingest(filename="other.csv", data=other_csv, owner="anonymous").id
    scope = ToolScope(owner="anonymous", dataset_ids=frozenset({dataset_id}), analysis_id="an_x")

    async def main() -> tuple[ToolResult, ToolResult, list[dict[str, Any]]]:
        server = build_mcp_server(executor, scope, ctx.datasets)
        async with Client(server) as raw:
            client = McpToolClient(raw)
            mine = await client.call("inspect_dataset", {"dataset_id": dataset_id})
            theirs = await client.call("inspect_dataset", {"dataset_id": other})
            contents = await raw.read_resource(DATASETS_RESOURCE_URI)
            return mine, theirs, json.loads(contents[0].text)

    mine, theirs, listing = run(main())
    assert mine.ok
    assert theirs.error is not None
    assert theirs.error.code is ToolErrorCode.ACCESS_DENIED
    # The resource lists only what this session may use.
    assert [d["id"] for d in listing] == [dataset_id]
    assert listing[0]["rows"] == len(small_retail())
    assert listing[0]["date_start"] == "2024-01-01"


def test_dataset_resource_lists_all_of_an_owners_datasets_when_unscoped(
    ctx: AppContext, executor: ToolExecutor, dataset_id: str
) -> None:
    ctx.ingestion.ingest(
        filename="b.csv", data=small_retail(seed=5).to_csv(index=False).encode(), owner="anonymous"
    )
    ctx.ingestion.ingest(
        filename="c.csv",
        data=small_retail(seed=6).to_csv(index=False).encode(),
        owner="someone_else",
    )

    async def body(client: Client[Any]) -> list[dict[str, Any]]:
        contents = await client.read_resource(DATASETS_RESOURCE_URI)
        listing: list[dict[str, Any]] = json.loads(contents[0].text)
        return listing

    listing = with_client(executor, ToolScope(owner="anonymous"), body, ctx)
    assert len(listing) == 2
    assert dataset_id in {d["id"] for d in listing}


# --------------------------------------------------------------------------- transports


def test_in_process_client_lists_the_same_tools(executor: ToolExecutor) -> None:
    async def main() -> tuple[list[str], list[str]]:
        async with open_tool_client("mcp", executor, ToolScope()) as mcp_client:
            over_mcp = await mcp_client.list_tools()
        direct = await InProcessToolClient(executor, ToolScope()).list_tools()
        return over_mcp, direct

    over_mcp, direct = run(main())
    assert sorted(over_mcp) == sorted(direct)


def test_standalone_server_reads_the_same_storage_as_the_api(tmp_path: Path) -> None:
    from decisense.api.context import build_context

    settings = make_settings(tmp_path)
    context = build_context(settings)
    csv = small_retail().to_csv(index=False).encode()
    dataset = context.ingestion.ingest(filename="retail.csv", data=csv, owner="anonymous").id
    context.close()

    server = build_standalone(settings)

    async def main() -> tuple[int, Any, list[dict[str, Any]]]:
        async with Client(server) as client:
            tools = await client.list_tools()
            result = await client.call_tool(
                "calculate_kpi", {"dataset_id": dataset, "metric": "units"}
            )
            contents = await client.read_resource(DATASETS_RESOURCE_URI)
            return len(tools), result.structured_content, json.loads(contents[0].text)

    count, envelope, listing = run(main())
    assert count == 13
    assert envelope["ok"] is True
    assert envelope["output"]["value"] == float(small_retail()["units"].sum())
    assert [d["id"] for d in listing] == [dataset]
