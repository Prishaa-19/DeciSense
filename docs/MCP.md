# DeciSense — Analytics MCP Server and Tool Contracts

## Why MCP

The analytics capabilities sit behind the Model Context Protocol so that agent reasoning and analytical computation are separated by a standard, typed interface. The same server that the DeciSense agents call can be attached to any MCP client (Claude Desktop, an IDE) and will behave identically.

## One registry, two ways in

```text
              ┌───────────── ToolClient (protocol) ─────────────┐
 agents ────► │  McpToolClient            InProcessToolClient   │
              └───────┬──────────────────────────┬──────────────┘
                      │ MCP protocol              │ direct call
                      ▼                           │
              Analytics MCP server                │
              (FastMCP)                           │
                      └──────────► Tool registry ◄┘
                                        │
                                  ToolExecutor: validate → load dataset → run with timeout → provenance
```

- `tools/registry.py` holds one `ToolSpec` per tool: name, version, description, input model, output model, the agents allowed to call it, and the handler.
- `mcp_server/server.py` registers every `ToolSpec` with FastMCP, using the input model's JSON Schema. It adds no logic of its own.
- Agents call tools through `ToolClient`. The default, `TOOL_TRANSPORT=mcp`, uses FastMCP's in-memory client transport: real MCP requests and responses, no subprocess. `TOOL_TRANSPORT=inprocess` bypasses the protocol and exists for debugging and for measuring protocol overhead.
- The standalone server runs with `decisense-mcp` (stdio) or `decisense-mcp --http` for external clients. It reads the same metadata database and object store as the API.

## Scope: one server instance per session

A server instance is constructed with a `ToolScope` (owner, allowed dataset ids, analysis id). Inside the application every analysis gets its own instance, scoped to that analysis's dataset, and its own MCP client session. A tool call that names any other dataset is answered with `access_denied` — including a dataset id that does not exist, so the two cases cannot be told apart. The scope is fixed when the server is built; nothing a client sends can widen it. Run standalone, the scope is all datasets of the configured owner (`--owner`, default `anonymous`).

## Resource

| URI | Content |
|---|---|
| `decisense://datasets` | JSON list of the datasets visible in the current scope: id, name, rows, columns, date coverage, synthetic flag |

This is how an external client finds a `dataset_id`. It is a resource rather than a tool because it is context to read, not a computation.

## What the protocol carries

Each MCP tool is registered with the JSON Schema of its Pydantic input model (`additionalProperties: false`) and, as its output schema, the result envelope with that tool's concrete output type. Tools are annotated read-only and idempotent. The envelope is returned as structured content and, for clients that do not read structured content, as the same JSON in a text block. A failed call sets the protocol's error flag *and* still carries the typed envelope, so a generic client sees an error and a DeciSense agent sees the error code.

## Execution contract

Every call, by either path, goes through `ToolExecutor`:

0. (When a plan is validated, before any call) arguments are validated, catalog names checked, and a tool's optional `precheck` run. For `run_sql` that is the SQL guard, so a rejected query never becomes a task.
1. Look up the tool; unknown name → `unknown_tool`.
2. Check the caller's dataset allowlist (session isolation) → `access_denied`.
3. Validate arguments against the input model (`extra="forbid"`) → `invalid_input`.
4. Load the dataset into an isolated in-memory DuckDB connection with a fixed memory limit (`DUCKDB_MEMORY_LIMIT`).
5. Run the handler under `TOOL_TIMEOUT_SECONDS`; on expiry the DuckDB query is interrupted → `timeout`.
6. Validate the handler's return value against the output model.
7. Return a `ToolResult` envelope and write a `tool_calls` audit row.

```json
{
  "ok": true,
  "tool": "compare_periods",
  "output": { "metric": "revenue", "current_value": 1020000.0, "comparison_value": 1170000.0,
              "absolute_change": -150000.0, "percentage_change": -12.82, "...": "..." },
  "error": null,
  "provenance": {
    "tool": "compare_periods", "tool_version": "1.0.0",
    "dataset_id": "ds_…", "dataset_version": "sha256…",
    "input": { "metric": "revenue", "current_period": "2026-Q3", "comparison_period": "2026-Q2" },
    "queries": ["SELECT SUM(\"revenue\") … WHERE \"date\" >= DATE '2026-07-01' …"],
    "executed_at": "2026-11-13T10:02:11Z", "duration_ms": 14.2
  }
}
```

Failures use the same envelope with `ok: false` and a typed error:

| Code | Meaning | Retryable |
|---|---|---|
| `invalid_input` | arguments fail schema validation | no |
| `unknown_tool` | no such tool | no |
| `dataset_not_found` / `access_denied` | dataset missing or outside the session | no |
| `missing_column` | a named column is not in the dataset | no |
| `metric_unavailable` | the dataset lacks the columns the metric needs | no |
| `insufficient_data` | too few rows, periods or price points for a reliable result | no |
| `sql_rejected` | `run_sql` query failed the safety guard | no |
| `timeout` | exceeded the execution limit | yes |
| `execution_error` | unexpected failure inside the calculation | yes (once) |

Tools never raise across the boundary and never return a partial number in place of an error.

## Tools

Thirteen tools. Input and output models live in `contracts/tools.py`; the JSON Schemas served by MCP and by `GET /api/v1/tools` are generated from them.

| Tool | Purpose | Key inputs | Key outputs |
|---|---|---|---|
| `inspect_dataset` | Schema, column roles, date coverage, metric catalog | — | columns, measures, dimensions, metrics |
| `profile_data` | Full column statistics and data-quality warnings | `columns?` | per-column profile, duplicates |
| `run_sql` | Guarded read-only `SELECT` over `dataset` | `sql`, `max_rows` | rows, `truncated`, executed SQL |
| `calculate_kpi` | A metric, optionally by period, filter and group | `metric`, `period?`, `group_by?`, `filters` | value, groups with share |
| `compare_periods` | Metric in two periods | `metric`, `current_period`, `comparison_period` | values, absolute and percentage change |
| `analyze_trend` | Metric time series with slope and growth | `metric`, `grain` | points, growth, OLS slope and p-value |
| `analyze_revenue_decomposition` | Attribute a change to dimension members and to price / volume / mix | `metric`, two periods, `dimensions` | contributors per dimension, exact PVM bridge |
| `detect_anomalies` | Unusual periods in a metric series | `metric`, `grain`, `method` (zscore, iqr, rolling, seasonal_residual) | anomalies with expected value and score |
| `analyze_dimension_performance` | Rank members by size, growth, margin and stability | `dimension`, `metric`, periods | ranked members, transparent composite score |
| `segment_customers` | RFM segments and revenue concentration | `customer_column?`, `metric` | segments, top-decile share, repeat rate |
| `forecast` | Backtest candidate models, select, forecast with intervals | `metric`, `horizon`, `grain`, `model` | backtest table, selected model, forecast points |
| `calculate_elasticity` | Log-log price elasticity with entity fixed effects | price, quantity, entity columns | elasticity, CI, p-value, per-entity estimates, causal warning |
| `run_regression` | OLS of a numeric target on chosen features | `target`, `features`, `grain` | coefficients, R², causal warning |

Periods are strings — `2026`, `2026-Q3`, `2026-07`, `2026-07-14`, `2026-07-01..2026-08-15` — parsed by one function. Metrics are names from the dataset's metric catalog; tools accept nothing else, so no caller can inject an expression.

## Tools the brief suggested that were not built, and why

| Suggested | Decision |
|---|---|
| `list_columns`, `sample_rows` | Covered by `inspect_dataset`. Returning raw sample rows to a model also works against the privacy rule. |
| `calculate_statistics` | Covered by `profile_data`. |
| `analyze_product_performance` | Built as `analyze_dimension_performance` — the same analysis works for product, category, region or channel. |
| `compare_forecasting_models` | Folded into `forecast`, which always returns the full backtest table; a model is never selected without one. |
| `generate_chart` | Not a tool. Chart specifications are built by code from evidence (`evidence/charts.py`), so chart data cannot be invented. |
| `get_evidence` | Not a tool. Evidence belongs to an analysis and is served by the API. |

## Determinism

Tools use no randomness. Queries carry explicit `ORDER BY` with tie-breakers so that results do not depend on scan order. Floating-point outputs are rounded at the boundary to a fixed number of significant digits. A test runs every tool twice on the same dataset and requires identical output.
