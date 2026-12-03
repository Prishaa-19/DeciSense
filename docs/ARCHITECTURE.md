# DeciSense — Architecture

## 1. Shape of the system

```text
 Web client (Next.js)
        │  HTTP/JSON
        ▼
 FastAPI  /api/v1 ── auth abstraction, validation, typed responses. No analysis logic.
        │
        ├── Ingestion ──► Object store (raw upload + canonical Parquet)
        │        └──────► Metadata DB (dataset row + profile)
        │
        └── Job runner ──► LangGraph orchestrator
                               │
          plan ─► data analyst ─► ML analyst ─► synthesize ─► critic ─► decision
                    │               │                          │ ▲
                    │               │                          └─┘ bounded follow-up loop
                    ▼               ▼
                  ToolClient (MCP protocol, in-memory transport)
                               │
                        Analytics MCP server
                               │
                        Tool registry ── typed input/output, timeout, provenance
                               │
                 Deterministic analytics (DuckDB SQL + NumPy/statsmodels)
                               │
                 Canonical Parquet, loaded into an isolated in-memory DuckDB
```

Every tool result becomes an `Evidence` object. Findings cite evidence; recommendations cite findings. The record of an analysis (plan, tool calls, evidence, critiques, result, versions) is persisted as it progresses, so the UI can show live progress and the result can be reproduced later.

## 2. Layers and dependency rules

One Python distribution (`decisense`) with strictly layered subpackages, plus the Next.js app. See ADR-0001 for why this is not seven separate packages.

| Layer | Package | May import |
|---|---|---|
| Contracts | `contracts` | nothing internal |
| Common | `common` (config, logging, ids, errors, period-label parsing) | `contracts` |
| Storage | `storage` (object store, metadata DB, DuckDB loader) | `contracts`, `common` |
| Ingestion | `ingestion` (parse, validate, profile, metric catalog) | + `storage` |
| Analytics | `analytics` (pure calculations) | `contracts`, `common` |
| Tools | `tools` (registry, executor, SQL guard) | + `analytics`, `storage` |
| MCP | `mcp_server` | + `tools` |
| LLM | `llm` (provider abstraction) | `contracts`, `common` |
| Evidence | `evidence` (builders, grounding, graph, charts) | `contracts`, `common` |
| Agents | `agents` | `contracts`, `common`, `llm`, `evidence`, and tools **only through `ToolClient`** |
| Orchestration | `orchestration` (graph, state, runner) | + `agents` |
| Evaluation | `evaluation` | everything below the API |
| API | `api` | services and contracts; never `analytics` |

`tests/unit/test_architecture.py` parses the import graph and fails the build if a rule is broken (for example `analytics` importing `llm`, or `api` importing `analytics`).

## 3. Data flow for one question

1. `POST /sessions/{id}/questions` creates an `AnalysisRecord` with status `queued` and hands it to the job runner. The request returns immediately with the analysis id.
2. **Planner** classifies the question against the dataset profile and metric catalog and emits an `AnalysisPlan` — a list of `PlanTask`s, each naming a tool, its arguments and the agent responsible. The plan is validated against the tool schemas before anything runs.
3. **Data analyst** and **ML analyst** execute their tasks through the `ToolClient`. Each call returns a `ToolResult` envelope with `Provenance` (tool version, dataset hash, inputs, SQL, duration). Results become `Evidence`; findings are rendered from evidence by code.
4. **Critic** runs deterministic checks (evidence coverage, grounded numbers, claim typing, causal language, data sufficiency). If required evidence is missing and budget remains, it emits follow-up tasks and the graph loops back. The loop is capped by `MAX_CRITIC_LOOPS` and `MAX_TOOL_CALLS`.
5. **Decision** builds a structured decision context from validated findings, generates recommendation candidates from decision rules, optionally lets the LLM rewrite the wording, and verifies the rewrite against the evidence. Confidence is computed from explicit factors.
6. The record is saved with status `completed`. The client has been polling `GET /analyses/{id}` and renders the result.

## 4. Where the LLM is and is not used

| Step | LLM role | Guard |
|---|---|---|
| Planning | Proposes intent and tasks as structured output | Schema validation; unknown tools, columns and metrics are rejected; rule-based planner is the fallback |
| Tool execution | None | — |
| Findings (numbers) | None — rendered from evidence by templates | — |
| Critique | Optional advisory review | Can add issues, cannot override a deterministic failure |
| Executive answer and recommendation wording | Rewrites rule-generated candidates | Every number in the text must match an evidence value; every recommendation must cite existing findings; otherwise the deterministic text is used |

With `LLM_PROVIDER=none` the whole pipeline runs on the rule-based baseline. This is what the test suite and the default evaluation run use, which makes them deterministic and free. See ADR-0003.

## 5. Storage

- **Metadata** — SQLAlchemy 2. `DATABASE_URL` selects PostgreSQL (deployment) or SQLite (local default, tests). Tables: `datasets`, `sessions`, `analyses`, `evidence`, `tool_calls` (`src/decisense/storage/models.py`). See ADR-0002.
- **Files** — `ObjectStore` protocol with a local-filesystem implementation. Keys are opaque strings (`datasets/{id}/raw.csv`, `datasets/{id}/table.parquet`), so an S3, Azure Blob or GCS implementation can be added without touching callers.
- **Analytical execution** — each tool call opens a fresh in-memory DuckDB connection, loads the dataset's Parquet into a table named `dataset`, then disables external access and locks the configuration. A connection can therefore see exactly one dataset and cannot read the filesystem. See ADR-0004.

## 6. SQL safety

`run_sql` is the only path by which free-form SQL reaches DuckDB. The guard (`tools/sql_guard.py`) parses with sqlglot and requires: exactly one statement; a `SELECT` (or CTE ending in one); no DDL/DML/`COPY`/`ATTACH`/`PRAGMA`/`INSTALL`; only the table `dataset`; only known columns; no table functions such as `read_csv`. It then enforces a row limit, runs under a timeout, and logs the query to `tool_calls` whether it ran or was rejected. The DuckDB connection is independently sandboxed (section 5), so the guard is not the only line of defence.

## 7. Asynchronous execution

`JobRunner` is a small protocol (`submit`, `cancel`). The MVP implementation runs analyses on a bounded thread pool inside the API process and persists state after every graph node. Statuses: `queued → running → completed | failed | cancelled`. Cancellation is cooperative (checked between nodes). A Redis/Celery or cloud queue implementation can replace it behind the same protocol. On API start, analyses left `running` by a previous process are marked `failed` so the UI never shows a job that will not finish.

## 8. API surface

```text
GET    /api/v1/health
GET    /api/v1/tools                          tool catalog with schemas

POST   /api/v1/datasets                       multipart upload (CSV/XLSX)
POST   /api/v1/datasets/sample                load a bundled synthetic dataset
GET    /api/v1/datasets
GET    /api/v1/datasets/{id}
DELETE /api/v1/datasets/{id}

POST   /api/v1/sessions
GET    /api/v1/sessions
GET    /api/v1/sessions/{id}
GET    /api/v1/sessions/{id}/analyses
POST   /api/v1/sessions/{id}/questions        returns 202 + analysis id

GET    /api/v1/analyses/{id}
GET    /api/v1/analyses/{id}/evidence         evidence, findings, evidence graph
GET    /api/v1/analyses/{id}/trace
GET    /api/v1/analyses/{id}/explain/{recommendation_id}
POST   /api/v1/analyses/{id}/cancel
```

Request and response bodies are the Pydantic models in `contracts/api.py`. Errors use one envelope: `{"error": {"code", "message", "details", "request_id"}}`.

## 9. Security and privacy

- Uploads: extension and content sniffing, size cap, generated storage keys (the user's filename is never used as a path), parse inside a row/column limit.
- Isolation: every dataset, session and analysis carries an `owner`; all queries filter on the caller's principal. The principal comes from one dependency (`api/deps.py:get_principal`): anonymous by default; with `API_KEY` set, the key is required and the web app names each browser by an anonymous cookie id, so every visitor gets a private workspace. Real authentication replaces a single function.
- Secrets only from environment variables; the settings object redacts them in logs and `repr`.
- The LLM receives the dataset schema, the metric catalog and summarized tool results. It never receives raw rows; dimension example values are capped and identifier columns are excluded.
- Logs carry ids, tool names, durations and error codes — never row data.

Details in `docs/SECURITY.md`.

## 10. Observability

structlog with context variables: `request_id`, `session_id`, `analysis_id`, `agent`, `tool`. Every tool call, LLM call, retry and fallback is also a `TraceEvent` on the analysis record, which is what the UI's trace view shows. Durations are recorded for upload, profiling, each tool, each LLM call and the whole analysis. When `OTEL_ENDPOINT` is set and the `otel` extra is installed, spans are exported over OTLP/HTTP: one per analysis, one per tool call and one per LLM call, in a single trace (`common/telemetry.py`). Span attributes are identifiers, names, counts and statuses, never data.

## 11. Reproducibility

`RunMetadata` on every analysis stores application version, LLM provider/model(s) actually used, prompt versions, tool versions, dataset content hashes and tool transport. Together with the plan and the recorded tool inputs this is enough to re-run the analysis and get the same evidence.

## 12. Deviations from the build brief

| Brief | What was built | Why |
|---|---|---|
| `apps/` + seven `packages/` | One distribution with layered subpackages and an enforced import graph | Same separation of concerns, a fraction of the packaging overhead (ADR-0001) |
| PostgreSQL | SQLAlchemy over PostgreSQL *or* SQLite | Zero-setup local run and tests; Postgres in Docker Compose (ADR-0002) |
| `DUCKDB_PATH` | No persistent DuckDB file; Parquet + ephemeral in-memory DuckDB | Removes file locking and gives per-dataset isolation for free (ADR-0004) |
| Separate `observations`, `metrics`, `anomalies`, `forecasts`, `model_results` state lists | One typed `evidence` list plus `findings` | They need identical provenance and grounding handling |
| `generate_chart`, `get_evidence`, `list_columns`, `sample_rows`, `compare_forecasting_models` tools | Not implemented as tools | Charts are derived from evidence by code; the others duplicate `inspect_dataset` / `forecast` (see `docs/MCP.md`) |
| Prophet / NeuralProphet | Not included. Eight candidates from naive to Holt-Winters are backtested on shared folds | The brief asks for model selection, not for a particular model. Both libraries are heavy installs, and on the held-out quarter of the demo data a seasonal baseline already beats naive by a wide margin. A new model is one `ModelSpec` entry in `analytics/forecasting.py` |
| Research agent | Deferred (Phase 2 in the brief) | Not part of the MVP boundary |
