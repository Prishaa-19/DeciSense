"""The tool executor: envelopes, provenance, scope, errors, timeouts and the audit log."""

from __future__ import annotations

import time
from typing import Any

import pytest
from sqlalchemy import select

from decisense.api.context import AppContext
from decisense.contracts import tools as t
from decisense.contracts.analysis import AgentName
from decisense.contracts.evidence import EvidenceType
from decisense.contracts.tools import ToolErrorCode
from decisense.storage.models import ToolCallRow
from decisense.tools.executor import ToolExecutor, ToolScope
from decisense.tools.handlers import default_registry
from decisense.tools.registry import DuplicateToolError, ToolEnv, ToolRegistry, ToolSpec
from tests.helpers import small_retail

# One realistic call per tool. `dataset_id` is filled in by the tests.
EXAMPLE_CALLS: dict[str, dict[str, Any]] = {
    "inspect_dataset": {},
    "profile_data": {"columns": ["revenue", "region"]},
    "run_sql": {"sql": "SELECT region, SUM(revenue) AS total FROM dataset GROUP BY region ORDER BY region"},
    "calculate_kpi": {"metric": "revenue", "period": "2025", "group_by": "region"},
    "compare_periods": {"metric": "revenue", "current_period": "2025-Q3", "comparison_period": "2025-Q2"},
    "analyze_trend": {"metric": "revenue", "grain": "month"},
    "analyze_revenue_decomposition": {"current_period": "2025-Q3", "comparison_period": "2025-Q2"},
    "detect_anomalies": {"metric": "revenue", "grain": "week"},
    "analyze_dimension_performance": {"dimension": "product"},
    "segment_customers": {},
    "forecast": {"metric": "revenue", "horizon": 3},
    "calculate_elasticity": {},
    "run_regression": {"target": "units", "features": ["price"], "grain": "week"},
}  # fmt: skip


def ingest(ctx: AppContext, owner: str = "anonymous", name: str = "retail") -> str:
    csv = small_retail().to_csv(index=False).encode()
    return ctx.ingestion.ingest(filename=f"{name}.csv", data=csv, owner=owner, name=name).id


@pytest.fixture
def dataset_id(ctx: AppContext) -> str:
    return ingest(ctx)


@pytest.fixture
def executor(ctx: AppContext) -> ToolExecutor:
    return ToolExecutor(
        default_registry(), ctx.datasets, ctx.store, timeout_seconds=30, audit=ctx.tool_calls
    )


def call(executor: ToolExecutor, tool: str, dataset_id: str, **arguments: Any) -> t.ToolResult:
    return executor.execute(tool, {"dataset_id": dataset_id, **arguments})


# --------------------------------------------------------------------------- registry


def test_registry_lists_thirteen_tools_with_schemas_and_owners() -> None:
    registry = default_registry()
    assert set(registry.names()) == set(EXAMPLE_CALLS)
    assert len(registry) == 13
    for spec in registry.specs():
        assert spec.description
        assert len(spec.description) > 40
        assert spec.agents, spec.name
        info = spec.info()
        assert "dataset_id" in info.input_schema["required"]
        assert info.input_schema["additionalProperties"] is False
        assert info.output_schema["type"] == "object"
    ml_tools = {s.name for s in registry.for_agent(AgentName.ML_ANALYST)}
    assert ml_tools == {"forecast", "calculate_elasticity", "run_regression"}
    data_tools = {s.name for s in registry.for_agent(AgentName.DATA_ANALYST)}
    assert not ml_tools & data_tools  # each tool belongs to exactly one agent
    assert registry.get("forecast").evidence_type is EvidenceType.FORECAST  # type: ignore[union-attr]
    with pytest.raises(DuplicateToolError):
        ToolRegistry([registry.specs()[0], registry.specs()[0]])


# --------------------------------------------------------------------------- happy path


@pytest.mark.parametrize("tool", sorted(EXAMPLE_CALLS))
def test_every_tool_returns_a_valid_envelope_with_provenance(
    tool: str, executor: ToolExecutor, dataset_id: str, ctx: AppContext
) -> None:
    result = call(executor, tool, dataset_id, **EXAMPLE_CALLS[tool])
    assert result.ok, result.error
    assert result.tool == tool
    assert result.error is None
    spec = executor.registry.get(tool)
    assert spec is not None
    spec.output_model.model_validate(result.output)  # the output matches its contract

    prov = result.provenance
    assert prov is not None
    stored = ctx.datasets.get(dataset_id)
    assert stored is not None
    assert prov.tool == tool
    assert prov.tool_version == spec.version
    assert prov.dataset_id == dataset_id
    assert prov.dataset_version == stored.meta.content_hash
    assert prov.input["dataset_id"] == dataset_id
    assert prov.duration_ms > 0
    if spec.needs_connection:
        assert prov.queries, "a calculation must record the SQL it ran"
        assert all("dataset" in q for q in prov.queries)
    else:
        assert prov.queries == []


def test_provenance_input_includes_defaults_so_the_call_can_be_replayed(
    executor: ToolExecutor, dataset_id: str
) -> None:
    result = call(executor, "forecast", dataset_id, metric="revenue")
    assert result.provenance is not None
    assert result.provenance.input == {
        "dataset_id": dataset_id,
        "metric": "revenue",
        "horizon": 3,
        "grain": "month",
        "model": "auto",
        "filters": [],
    }
    replay = executor.execute("forecast", result.provenance.input)
    assert replay.output == result.output


@pytest.mark.parametrize("tool", sorted(EXAMPLE_CALLS))
def test_tools_are_deterministic(tool: str, executor: ToolExecutor, dataset_id: str) -> None:
    first = call(executor, tool, dataset_id, **EXAMPLE_CALLS[tool])
    second = call(executor, tool, dataset_id, **EXAMPLE_CALLS[tool])
    assert first.ok
    assert first.output == second.output


def test_run_sql_returns_json_safe_rows_and_flags_truncation(
    executor: ToolExecutor, dataset_id: str
) -> None:
    result = call(
        executor,
        "run_sql",
        dataset_id,
        sql="SELECT date, region, revenue FROM dataset ORDER BY date, region, revenue",
        max_rows=5,
    )
    assert result.ok, result.error
    out = t.RunSqlOutput.model_validate(result.output)
    assert out.row_count == 5
    assert out.truncated is True
    assert out.columns == ["date", "region", "revenue"]
    assert out.executed_sql.endswith("LIMIT 6")
    assert out.rows[0]["date"].startswith("2024-01-01")  # a string, not a datetime object
    revenue = out.rows[0]["revenue"]
    assert isinstance(revenue, int | float)
    assert not isinstance(revenue, bool)
    assert result.provenance is not None
    assert result.provenance.queries == [out.executed_sql]

    small = call(executor, "run_sql", dataset_id, sql="SELECT COUNT(*) AS n FROM dataset")
    assert small.output is not None
    assert small.output["rows"] == [{"n": len(small_retail())}]
    assert small.output["truncated"] is False


def test_inspect_dataset_exposes_category_labels_but_never_identifier_values(
    executor: ToolExecutor, dataset_id: str
) -> None:
    result = call(executor, "inspect_dataset", dataset_id)
    out = t.InspectDatasetOutput.model_validate(result.output)
    by_name = {c.name: c for c in out.columns}
    assert by_name["region"].example_values == ["North", "South"]
    assert by_name["customer_id"].example_values == []
    assert by_name["order_id"].example_values == []
    assert {"revenue", "gross_margin", "customer_count"} <= {m.name for m in out.metrics}


# --------------------------------------------------------------------------- errors


def test_unknown_tool(executor: ToolExecutor, dataset_id: str) -> None:
    result = call(executor, "predict_the_future", dataset_id)
    assert not result.ok
    assert result.output is None
    assert result.error is not None
    assert result.error.code is ToolErrorCode.UNKNOWN_TOOL
    assert "forecast" in result.error.details["available_tools"]


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        ({}, "metric"),  # required argument missing
        ({"metric": "revenue", "made_up": 1}, "made_up"),  # unknown argument
        ({"metric": "revenue", "top_n": "many"}, "top_n"),  # wrong type
        ({"metric": "revenue", "top_n": 0}, "top_n"),  # out of range
        (
            {"metric": "revenue", "filters": [{"column": "region", "op": "like", "value": "N"}]},
            "filters",
        ),
    ],
)
def test_invalid_arguments_are_rejected_before_anything_runs(
    executor: ToolExecutor, dataset_id: str, arguments: dict[str, Any], field: str
) -> None:
    result = call(executor, "calculate_kpi", dataset_id, **arguments)
    assert result.error is not None
    assert result.error.code is ToolErrorCode.INVALID_INPUT
    assert result.error.retryable is False
    assert any(field in issue["field"] for issue in result.error.details["issues"])
    assert result.provenance is None  # nothing was executed


def test_missing_dataset_id_is_invalid_input(executor: ToolExecutor) -> None:
    result = executor.execute("calculate_kpi", {"metric": "revenue"})
    assert result.error is not None
    assert result.error.code is ToolErrorCode.INVALID_INPUT


@pytest.mark.parametrize(
    ("tool", "arguments", "code"),
    [
        ("calculate_kpi", {"metric": "advertising_spend"}, ToolErrorCode.METRIC_UNAVAILABLE),
        ("calculate_kpi", {"metric": "revenue", "group_by": "store"}, ToolErrorCode.MISSING_COLUMN),
        ("calculate_kpi", {"metric": "revenue", "period": "1999"}, ToolErrorCode.INSUFFICIENT_DATA),
        ("calculate_kpi", {"metric": "revenue", "period": "last year"}, ToolErrorCode.INVALID_INPUT),
        ("profile_data", {"columns": ["nope"]}, ToolErrorCode.MISSING_COLUMN),
        ("run_sql", {"sql": "DROP TABLE dataset"}, ToolErrorCode.SQL_REJECTED),
        ("run_sql", {"sql": "SELECT * FROM read_csv('/etc/passwd')"}, ToolErrorCode.SQL_REJECTED),
        ("run_sql", {"sql": "SELECT secret FROM dataset"}, ToolErrorCode.SQL_REJECTED),
        ("run_sql", {"sql": "SELECT CAST(region AS INTEGER) AS x FROM dataset"}, ToolErrorCode.EXECUTION_ERROR),
        ("analyze_revenue_decomposition", {"metric": "gross_margin", "current_period": "2025-Q3", "comparison_period": "2025-Q2"}, ToolErrorCode.INVALID_INPUT),
        ("forecast", {"metric": "revenue", "model": "crystal_ball"}, ToolErrorCode.INVALID_INPUT),
        ("run_regression", {"target": "region", "features": ["price"]}, ToolErrorCode.INVALID_INPUT),
    ],
)  # fmt: skip
def test_failures_are_typed_and_never_return_a_number(
    executor: ToolExecutor,
    dataset_id: str,
    tool: str,
    arguments: dict[str, Any],
    code: ToolErrorCode,
) -> None:
    result = call(executor, tool, dataset_id, **arguments)
    assert not result.ok
    assert result.output is None
    assert result.error is not None
    assert result.error.code is code, result.error
    assert result.error.message
    assert result.error.retryable is False


def test_dataset_not_found(executor: ToolExecutor) -> None:
    result = executor.execute("inspect_dataset", {"dataset_id": "ds_does_not_exist"})
    assert result.error is not None
    assert result.error.code is ToolErrorCode.DATASET_NOT_FOUND


# --------------------------------------------------------------------------- scope


def test_scope_restricts_which_datasets_a_session_can_touch(
    ctx: AppContext, executor: ToolExecutor
) -> None:
    mine = ingest(ctx, name="mine")
    other_csv = small_retail(seed=9).to_csv(index=False).encode()
    other = ctx.ingestion.ingest(filename="other.csv", data=other_csv, owner="anonymous").id
    assert mine != other
    scope = ToolScope(owner="anonymous", dataset_ids=frozenset({mine}), analysis_id="an_1")

    allowed = executor.execute("inspect_dataset", {"dataset_id": mine}, scope)
    assert allowed.ok
    denied = executor.execute("inspect_dataset", {"dataset_id": other}, scope)
    assert denied.error is not None
    assert denied.error.code is ToolErrorCode.ACCESS_DENIED
    # A dataset that does not exist is also "not yours": the two cases are indistinguishable.
    missing = executor.execute("inspect_dataset", {"dataset_id": "ds_unknown"}, scope)
    assert missing.error is not None
    assert missing.error.code is ToolErrorCode.ACCESS_DENIED


def test_owner_scope_hides_other_owners_datasets(ctx: AppContext, executor: ToolExecutor) -> None:
    alice = ingest(ctx, owner="alice")
    as_alice = executor.execute("inspect_dataset", {"dataset_id": alice}, ToolScope(owner="alice"))
    assert as_alice.ok
    as_bob = executor.execute("inspect_dataset", {"dataset_id": alice}, ToolScope(owner="bob"))
    assert as_bob.error is not None
    assert as_bob.error.code is ToolErrorCode.DATASET_NOT_FOUND


# --------------------------------------------------------------------------- timeouts and crashes


def _probe(name: str, handler: Any, needs_connection: bool = True) -> ToolSpec:
    return ToolSpec(
        name=name,
        version="0.0.1",
        description="Test probe",
        input_model=t.InspectDatasetInput,
        output_model=t.RunSqlOutput,
        agents=(AgentName.DATA_ANALYST,),
        handler=handler,
        evidence_type=EvidenceType.TABLE,
        needs_connection=needs_connection,
    )


def _ok_output() -> t.RunSqlOutput:
    return t.RunSqlOutput(columns=[], rows=[], row_count=0, truncated=False, executed_sql="")


def _slow_query(env: ToolEnv, _args: Any) -> t.RunSqlOutput:
    env.ctx.con.fetchall("SELECT COUNT(*) FROM range(100000000000) a, range(1000) b")
    return _ok_output()


def _slow_python(_env: ToolEnv, _args: Any) -> t.RunSqlOutput:
    time.sleep(3)
    return _ok_output()


def _crash(_env: ToolEnv, _args: Any) -> t.RunSqlOutput:
    raise RuntimeError("internal detail that must not leak: /srv/secret/path")


def _wrong_type(_env: ToolEnv, _args: Any) -> Any:
    return {"not": "a model"}


@pytest.fixture
def probe_executor(ctx: AppContext) -> ToolExecutor:
    registry = default_registry().with_extra(
        _probe("slow_query", _slow_query),
        _probe("slow_python", _slow_python, needs_connection=False),
        _probe("crash", _crash),
        _probe("wrong_type", _wrong_type),
    )
    return ToolExecutor(
        registry, ctx.datasets, ctx.store, timeout_seconds=0.5, audit=ctx.tool_calls
    )


@pytest.mark.parametrize("tool", ["slow_query", "slow_python"])
def test_a_tool_that_exceeds_the_time_limit_returns_a_timeout_promptly(
    tool: str, probe_executor: ToolExecutor, dataset_id: str
) -> None:
    started = time.perf_counter()
    result = call(probe_executor, tool, dataset_id)
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0, f"timeout took {elapsed:.2f}s"
    assert not result.ok
    assert result.error is not None
    assert result.error.code is ToolErrorCode.TIMEOUT
    assert result.error.retryable is True
    assert "0.5-second" in result.error.message


def test_executor_still_works_after_a_timeout(
    probe_executor: ToolExecutor, dataset_id: str
) -> None:
    assert not call(probe_executor, "slow_query", dataset_id).ok
    after = call(probe_executor, "calculate_kpi", dataset_id, metric="revenue")
    assert after.ok
    assert after.output is not None
    assert after.output["value"] == pytest.approx(float(small_retail()["revenue"].sum()), abs=0.01)


def test_unexpected_failures_do_not_leak_internals(
    probe_executor: ToolExecutor, dataset_id: str
) -> None:
    result = call(probe_executor, "crash", dataset_id)
    assert result.error is not None
    assert result.error.code is ToolErrorCode.EXECUTION_ERROR
    assert result.error.retryable is True
    assert "secret" not in result.model_dump_json()
    assert result.error.message == "The tool failed unexpectedly (RuntimeError)."

    wrong = call(probe_executor, "wrong_type", dataset_id)
    assert wrong.error is not None
    assert wrong.error.code is ToolErrorCode.EXECUTION_ERROR
    assert "does not match its contract" in wrong.error.message


# --------------------------------------------------------------------------- audit log


def test_every_call_is_audited_including_rejected_sql(
    ctx: AppContext, executor: ToolExecutor, dataset_id: str
) -> None:
    scope = ToolScope(analysis_id="an_audit")
    executor.execute("calculate_kpi", {"dataset_id": dataset_id, "metric": "revenue"}, scope)
    executor.execute("run_sql", {"dataset_id": dataset_id, "sql": "DROP TABLE dataset"}, scope)
    executor.execute("no_such_tool", {"dataset_id": dataset_id}, scope)

    assert ctx.tool_calls.count() == 3
    assert ctx.tool_calls.count(ok=True) == 1
    assert ctx.tool_calls.count(tool="run_sql", ok=False) == 1
    with ctx.db.session() as session:
        rows = {r.tool: r for r in session.scalars(select(ToolCallRow)).all()}
        assert rows["calculate_kpi"].analysis_id == "an_audit"
        assert rows["calculate_kpi"].queries
        assert rows["calculate_kpi"].tool_version == "1.0.0"
        assert rows["run_sql"].error_code == "sql_rejected"
        assert rows["run_sql"].arguments["sql"] == "DROP TABLE dataset"
        assert rows["run_sql"].queries == []  # the rejected statement never ran
        assert rows["no_such_tool"].error_code == "unknown_tool"
        # The audit table has no column that could hold result rows.
        assert not {"output", "rows", "result"} & set(ToolCallRow.__table__.columns.keys())


def test_a_failing_audit_log_does_not_break_the_call(ctx: AppContext, dataset_id: str) -> None:
    class BrokenAudit:
        def log(self, *_: Any, **__: Any) -> None:
            raise RuntimeError("database is down")

    executor = ToolExecutor(
        default_registry(),
        ctx.datasets,
        ctx.store,
        timeout_seconds=30,
        audit=BrokenAudit(),  # type: ignore[arg-type]
    )
    assert call(executor, "calculate_kpi", dataset_id, metric="revenue").ok
