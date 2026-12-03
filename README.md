# DeciSense

**Turn business data into decisions you can check.**

DeciSense takes a CSV or Excel file and a question in plain language — *"Why did revenue decline in Q3?"* — and investigates it the way an analyst would: it plans the analyses, runs them as deterministic calculations, has a critic check the findings, and answers with labelled facts, charts and recommendations. Every number can be traced back to the query that produced it.

> **AI proposes and orchestrates the analysis. Deterministic systems calculate the facts.**

![Root-cause analysis with the Why? chain expanded](docs/screenshots/root-cause.png)

---

## Contents

1. [The problem](#the-problem) · 2. [What it does](#what-it-does) · 3. [Architecture](#architecture) · 4. [Agents](#agents) · 5. [The MCP tool layer](#the-mcp-tool-layer) · 6. [Evidence](#evidence-how-a-number-reaches-you) · 7. [Analytics and ML](#analytics-and-ml) · 8. [Evaluation](#evaluation) · 9. [Screenshots](#screenshots) · 10. [Run it](#run-it-locally) · 11. [Configuration](#configuration) · 12. [Tests](#tests-and-checks) · 13. [Deployment](#deployment) · 14. [Limitations](#limitations) · 15. [Roadmap](#roadmap)

## The problem

Dashboards answer *what happened*. Chat assistants answer *what should I do*, often with numbers nobody calculated. A recommendation is only as good as the evidence under it, and in most AI analytics tools that evidence is invisible or invented.

DeciSense closes the gap with one rule enforced in code: a language model may choose analyses and word the answer, but it is never the source of a number. Totals, changes, forecasts and elasticities come from SQL and statistics. Every sentence is checked against those calculations before it is shown, and anything that fails is withheld.

## What it does

- **Upload** CSV or XLSX. Columns are typed, given analytical roles (measure, dimension, date, identifier) and profiled. Every change made while loading (a renamed header, a stripped currency sign, a date format assumption) is listed. The data itself is never silently altered.
- **Learns what can be calculated.** A metric catalog is derived from the columns present. Without a cost column there is no "profit" metric, so a question about profit is answered with what is missing, not a guess.
- **Investigates.** For *"Why did revenue decline in Q3?"* it:
  - measures the change and checks it against the same quarter a year earlier;
  - attributes it to categories, regions, products and channels;
  - splits it into price, volume and mix effects;
  - scans for abnormal weeks;
  - and, when the decline is concentrated, drills into where it is concentrated.
- **Answers with labelled claims.** Each statement is a *fact*, *inference*, *forecast* or *assumption*. Recommendations state the action, the reason, the expected impact (with its arithmetic), the risk and what to monitor.
- **Shows its work.** A **Why?** button on each recommendation walks recommendation → finding → evidence → calculation (tool, inputs, SQL) → dataset (content hash). The execution trace shows the plan, every tool call, the critic's reviews and every fallback.
- **Calculates confidence** from seven explicit factors: evidence coverage, statistical strength, data completeness, model skill, consistency, critic review and assumptions. It never uses a model's opinion of itself.
- **Says when it cannot answer.** Unsupported questions get *"The available data is insufficient to answer this reliably"* with the reason, and no recommendation.

## Architecture

```text
 Next.js web app ──(same-origin proxy; no credentials in the browser)──► FastAPI /api/v1
                                                                            │
                     upload ─► validate ─► type ─► profile ─► Parquet + metadata (PostgreSQL / SQLite)
                                                                            │
                     question ─► job runner ─► LangGraph
                                                 │
     plan ─► data analyst ─► ML analyst ─► synthesize ─► critic ─(follow-ups, bounded)─┐
                    ▲                                                                   │
                    └───────────────────────────────────────────────────────────────────┘
                                                 │ passed / budget spent
                                                 ▼
                                             decision ─► answer · recommendations · confidence · charts

     analysts ─► ToolClient ──MCP (in-memory transport)──► Analytics MCP server (one per session)
                                                             │
                                                     tool executor: validate · scope · timeout · audit
                                                             │
                                                     DuckDB, in memory, one dataset, no file access
```

One Python distribution with layered packages (`contracts → common → storage/ingestion → analytics → tools → mcp_server → llm/evidence → agents → orchestration → api`). A test parses the import graph and fails the build if a layer reaches past its boundary. For example, the API may not import analytics, and agents may reach tools only through the `ToolClient` protocol.

| Choice | Why |
|---|---|
| **LangGraph** | The investigation is a stateful, multi-step workflow with one loop (critic → analysts). LangGraph makes that loop explicit, typed and bounded. |
| **MCP** | A standard, typed interface between agent reasoning and analytical capability. The same server the agents use can be attached to any MCP client. |
| **DuckDB** | Fast analytical SQL over a single table, embedded, and sandboxable per call. |
| **FastAPI + Pydantic** | Typed contracts end to end: tool inputs and outputs, evidence, state and API bodies are all Pydantic models. |
| **Deterministic analytics** | Numerical correctness, reproducibility and explainability need code, not generation. |
| **Evidence layer** | So that every claim and recommendation points at a calculation, and unsupported claims can be removed mechanically. |
| **Critic** | Checks completeness and grounding before anything is concluded, and repairs incomplete plans. |
| **Model selection for forecasts** | A complex model has to earn its place in a backtest against simple baselines. |

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the [ADRs](docs/ADR/).

## Agents

| Agent | Responsibility | Tools |
|---|---|---|
| **Planner** | Reads the question against the dataset: metrics, filters, periods, intent, and anything asked about that the data lacks. Periods such as "Q3" and "last quarter" are resolved by code against the data's own dates. Produces a typed plan from rule templates or from LLM structured output. Both go through one validator that drops unknown tools, metrics, columns and periods, and screens SQL. | none |
| **Data analyst** | KPIs, comparisons, trends, decomposition, anomalies, ranking, segmentation, guarded SQL | 10 |
| **ML analyst** | Forecasting with model selection, price elasticity, regression | 3 |
| **Critic** | Removes statements that fail verification, enforces claim types, requires the core evidence for the kind of question, schedules drill-downs. Bounded by `MAX_CRITIC_LOOPS` and `MAX_TOOL_CALLS`. | none |
| **Decision** | Turns validated findings into recommendations through decision rules; computes confidence; optionally lets an LLM reword, under the same checks | none |

Every agent step that can use an LLM has a deterministic implementation behind it ([ADR-0003](docs/ADR/0003-deterministic-baseline-for-every-agent.md)). With `LLM_PROVIDER=none` the whole system runs without a model; that is how the test suite and the benchmark run. More in [docs/AGENTS.md](docs/AGENTS.md).

## The MCP tool layer

Thirteen tools, one registry: `inspect_dataset`, `profile_data`, `run_sql`, `calculate_kpi`, `compare_periods`, `analyze_trend`, `analyze_revenue_decomposition`, `detect_anomalies`, `analyze_dimension_performance`, `segment_customers`, `forecast`, `calculate_elasticity`, `run_regression`.

- **Schemas from code.** Input and output JSON schemas are generated from the Pydantic models (`additionalProperties: false`).
- **One envelope for every result:** `{ok, tool, output, error, provenance}`. Typed error codes (`metric_unavailable`, `insufficient_data`, `sql_rejected`, `timeout`, …) replace exceptions.
- **One instance per analysis.** A server instance is bound to the analysis's dataset. A call naming any other dataset gets `access_denied`.
- **Each call runs on a fresh in-memory DuckDB** holding one table, with external access disabled, configuration locked, a memory cap and a timeout. All calls, including rejected SQL, are written to an audit table.
- **Free-form SQL is screened twice:** on the parsed syntax tree (single read-only statement, known table and columns, no file or system functions, row limit), and again by the sandbox. Only SQL regenerated from the validated tree is executed.
- **Runs standalone** with `uv run decisense-mcp` (stdio) or `--http`, for any MCP client.

More in [docs/MCP.md](docs/MCP.md).

## Evidence: how a number reaches you

1. A tool computes it and returns it with **provenance**: tool and version, the inputs including defaults, the SQL run, and the dataset's SHA-256 content hash.
2. It becomes a value in an **evidence** object. A **finding** states it, formatted by code, and cites that evidence.
3. Before display, every number in every sentence is matched against the cited evidence **at the precision written**. "482.9K" must be within 50 of a calculated value; "11%" may round 11.4%; "42%" for an unrelated 0.42 fails. Causal verbs without a causal method are rejected. Direction words must agree with the sign of the change.
4. Text written by a language model is held to the numbers it was **shown**, not to every value in the evidence. A rewrite that fails is discarded and the rule-generated text is used; the fallback is recorded in the trace.
5. A recommendation's impact figure is scenario arithmetic, with its formula and inputs stored and labelled as such.

More in [docs/EVIDENCE.md](docs/EVIDENCE.md).

## Analytics and ML

| Capability | Method |
|---|---|
| Period comparison | Any of `2026`, `2026-Q3`, `2026-07`, `2026-07-14`, `2026-07-01..2026-08-15`; partial coverage and unequal lengths are flagged |
| Decomposition | Contribution by member of each dimension (shares sum to 100%), with an over-representation test; an **exact** price/volume/mix bridge |
| Anomalies | z-score, IQR, rolling median scaled by series-wide MAD, STL seasonal residuals. Flagged as "worth a look", never as causes. |
| Ranking | Weighted percentile score over size, growth, margin and stability; weights shown |
| Segmentation | RFM quintiles with rule-based segments; top-decile and top-10 concentration |
| Forecasting | Eight candidates (naive → Holt-Winters) backtested on shared rolling folds; the simplest within 5% of the best error wins; intervals from the selected model's own backtest errors; flags when the forecast lags a recent change in level |
| Elasticity | log-log OLS with product and period fixed effects and robust errors; falls back to a trend control when period effects would absorb all price variation; per-product slopes; always labelled non-causal |
| Regression | OLS with robust errors, categorical baselines, collinearity check |

Each method is tested against hand-computed values, against constructed data with an exact known answer, and against effects planted in the synthetic dataset.

## Evaluation

`uv run decisense-eval` runs 31 golden questions. They cover KPI, comparison, trend, anomaly, segmentation, forecasting, elasticity, ranking, root cause, recommendation, and seven questions the data cannot answer. Numbers are compared with **independent pandas oracles**, not with the engine, and no LLM judges anything. The synthetic dataset has planted effects: a Q3 decline concentrated in Electronics and the West, known elasticities, one spike week, and one outage week. Its last three months are **held out** and never shown to the system.

Latest run (rule-based agents, deterministic):

| Metric | Result |
|---|---|
| Numerical accuracy | 100% |
| Tool selection accuracy | 100% |
| Intent accuracy | 100% |
| Evidence coverage | 100% |
| Recommendation grounding | 100% |
| Refusal accuracy | 100% (7 of 7) |
| Unsupported claim rate | **0 of 882** numbers shown |
| End-to-end success | 31 / 31 |
| Forecast error on held-out months | MAE 5,400 against 28,406 for the naive baseline (81% lower); 3 of 3 actuals inside the 95% interval |
| Average latency | 0.76 s per analysis (p95 1.6 s) |

The critic pass rate is 96%. The one analysis that did not pass is an intended refusal: the question asks about a year outside the data. A pytest suite enforces these thresholds, so a regression fails CI. The method is in [docs/EVALUATION.md](docs/EVALUATION.md) and the raw results in [reports/evaluation.json](reports/evaluation.json).

Adversarial tests run the whole pipeline with a scripted model that lies at every step. It plans with invented tools and metrics, attempts `DROP TABLE`, raises a made-up critique, and writes an answer full of invented figures and causal claims. The tests verify that none of it reaches the user.

## Screenshots

| | |
|---|---|
| ![Landing](docs/screenshots/landing.png) | ![Dataset profile](docs/screenshots/dataset-profile.png) |
| **Landing**: one-click demo on synthetic data | **Profile**: roles, the metric catalog, every loading change |
| ![Forecast, dark mode](docs/screenshots/forecast-dark.png) | ![Phone width](docs/screenshots/mobile.png) |
| **Forecast** with interval band and backtested model choice (dark mode) | **390px phone width** |

## Run it locally

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), Node 20+. No database or API key needed.

```bash
# backend
uv sync --extra anthropic
uv run python scripts/generate_sample_data.py   # optional: the sample CSV is committed
uv run decisense-api                            # http://127.0.0.1:8000  (OpenAPI docs at /docs)

# web app, in a second terminal
cd apps/web
npm ci
npm run dev                                     # http://localhost:3000
```

Open http://localhost:3000 and choose **Try it on sample data**.

The MCP server can be run on its own for other clients: `uv run decisense-mcp` (stdio) or `uv run decisense-mcp --http`.

## Configuration

All configuration is through environment variables (see [.env.example](.env.example)); nothing secret is committed.

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite:///.decisense/metadata.db` | Metadata database; `postgresql+psycopg://…` in deployment |
| `STORAGE_ROOT` | `.decisense/objects` | Uploaded files and canonical Parquet |
| `MAX_UPLOAD_MB` | `50` | Upload size limit |
| `LLM_PROVIDER` | `none` | `none`, `anthropic` or `openai` (any OpenAI-compatible endpoint) |
| `LLM_MODEL` / `LLM_API_KEY` | | Model and key. For `anthropic` the model defaults to `claude-opus-5-5`, and the key can come from the SDK's usual credentials. |
| `LLM_FALLBACK_PROVIDER` / `LLM_FALLBACK_MODEL` | | Second model tried if the first fails; recorded in the trace |
| `TOOL_TRANSPORT` | `mcp` | `mcp` (real protocol, in-memory) or `inprocess` |
| `TOOL_TIMEOUT_SECONDS` / `DUCKDB_MEMORY_LIMIT` | `30` / `2GB` | Per-call limits |
| `MAX_TOOL_CALLS` / `MAX_CRITIC_LOOPS` | `24` / `2` | Bounds on one analysis |
| `API_KEY` | | If set, the API requires `X-API-Key` (the web proxy adds it server-side), and each browser gets a private workspace |
| `RATE_LIMIT_DATASETS_PER_HOUR` / `RATE_LIMIT_ANALYSES_PER_HOUR` | `0` / `0` | Per-address limits on uploads and questions; `0` means none |
| `OTEL_ENDPOINT` | | If set (and `--extra otel` installed), spans are exported over OTLP/HTTP |

## Tests and checks

```bash
uv run ruff format --check src tests scripts && uv run ruff check src tests scripts
uv run mypy                       # strict
uv run pytest -q                  # unit, integration, MCP, agent, evaluation, end-to-end
uv run decisense-eval             # benchmark; rewrites the results in docs/EVALUATION.md

cd apps/web && npm run lint && npm run typecheck && npm run build
```

The backend suite has 673 tests. It takes under two minutes in CI and several minutes on a laptop. They need no network and no API key: LLM behaviour is tested with a scripted provider that returns chosen answers, including deliberately wrong ones.

## Deployment

`docker compose up --build` starts PostgreSQL, the API and the web app (http://localhost:3000). The images run as non-root users with health checks. CI (`.github/workflows/ci.yml`) runs every check above on each pull request. It also builds the images, starts the stack on PostgreSQL and runs `scripts/smoke_test.py`, a real analysis through the web app.

A free public demo runs the web app on Vercel and the API on Render's free tier (`render.yaml`): each visitor gets a private workspace, uploads and questions are rate-limited, and data is wiped when the free server sleeps. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Limitations

Stated plainly, because the project's premise is not overstating things:

- **Docker and PostgreSQL are verified in CI only.** The development machine had no Docker. The CI `docker` job builds both images, starts the stack on PostgreSQL and runs an end-to-end smoke test on every pull request. The full test suite itself runs on SQLite.
- **One live model so far:** the OpenAI-compatible provider has been run against Gemini (`gemini-3.5-flash-lite`, free tier): 29 of 31 benchmark questions met every expectation, and no number failed grounding. The Claude provider is tested only against a faked client. CI never calls a live model: the LLM paths for the planner, critic and decision agent are tested end to end with a scripted model.
- **The rule-based planner understands a limited vocabulary.** Questions phrased far outside it are classified less reliably without an LLM.
- **Associations, not causes.** There is no causal-inference method, so the system never claims a cause; it says what changed and what moved together.
- **Grounding is strong but not total.** A number that matches no calculation is always caught. A correct number attached to the wrong label can still pass if it matches a value in the evidence that sentence cites.
- **One dataset per session**, analyses run on an in-process thread pool, there is no schema migration tool (`create_all` only), there are no user accounts (a visitor's workspace is tied to a browser cookie), and rate limits are kept in memory in one process.
- **The demo data is synthetic** and describes no real company.

## Roadmap

- **Phase 2:** external research agent (kept separate from dataset evidence), scenario and what-if analysis, richer segmentation (clustering), causal methods (difference-in-differences for price tests), a proper task queue, Alembic migrations, user accounts, cloud object storage.
- **Phase 3:** multi-dataset reasoning, warehouse connectors (Snowflake, BigQuery, PostgreSQL), and decision history with outcome tracking.

## Documentation

[Product spec](docs/PRODUCT_SPEC.md) · [Architecture](docs/ARCHITECTURE.md) · [Agents](docs/AGENTS.md) · [MCP](docs/MCP.md) · [Data pipeline](docs/DATA_PIPELINE.md) · [Evidence](docs/EVIDENCE.md) · [Evaluation](docs/EVALUATION.md) · [API](docs/API.md) · [Security](docs/SECURITY.md) · [Deployment](docs/DEPLOYMENT.md) · [ADRs](docs/ADR/) · [Implementation plan](docs/IMPLEMENTATION_PLAN.md)
