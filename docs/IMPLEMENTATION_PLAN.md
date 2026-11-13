# DeciSense — Implementation Plan

Phases run in order. Each ends with tests run, failures fixed, docs updated and a commit. Status is updated as phases complete.

| # | Phase | Deliverables | Exit test | Status |
|---|---|---|---|---|
| 0 | Architecture | Six design docs, ADRs, Pydantic contracts, ORM schema, agent state | Contracts import; schema tests pass | in progress |
| 1 | Foundation | Settings, structured logging, ids, error types, object store, metadata DB, FastAPI app with `/health`, auth dependency | Health endpoint test; storage round-trip tests | pending |
| 2 | Data layer | CSV/XLSX parsing and validation, type inference, profiling, metric catalog, Parquet + DuckDB loader, dataset endpoints, synthetic data generator | Malformed-file tests; profile values on a known fixture | pending |
| 3 | Analytics engine | Periods, KPI, comparison, trend, decomposition + PVM, anomalies, dimension performance, RFM, forecasting with backtests, elasticity, regression | Hand-computed expected values for every function | pending |
| 4 | Tools + MCP | Tool registry, executor (timeout, provenance, audit), SQL guard, FastMCP server, `ToolClient` implementations | MCP protocol tests: listing, calls, errors, timeout, determinism | pending |
| 5 | Agents | LLM abstraction and providers, planner (rules + LLM), analysts, critic, decision, confidence | Agent tests with scripted fake provider | pending |
| 6 | Evidence | Evidence builders, finding templates, grounding checks, graph, explanation, chart specs | Grounding tests incl. adversarial text | pending |
| 7 | Orchestration | LangGraph graph, runner, job runner, persistence, session and analysis endpoints | End-to-end API test for the four demo scenarios | pending |
| 8 | Frontend | Landing, datasets, upload and profile, sessions, analysis page (progress, answer, findings, charts, recommendations, Why?, trace) | Type check, lint, production build; manual run against the API | pending |
| 9 | Evaluation | Golden questions, oracles, harness, report, thresholds in CI | `decisense-eval` report generated; threshold test passes | pending |
| 10 | Hardening | Security and privacy review, error-path review, performance timings | Full suite, ruff, mypy clean | pending |
| 11 | Documentation | README, API, data pipeline, security, deployment docs, evaluation results | Docs match the code | pending |
| 12 | Deployment | Dockerfiles, Compose (API + web + Postgres), CI workflow | Compose file validated where Docker is available | pending |

Phases 5 and 6 are built together in practice: the agents cannot produce findings without the evidence builders. They are reported separately.

## Known constraints of the build environment

- No Docker and no PostgreSQL on the development machine. The Postgres path is exercised only through SQLAlchemy's dialect-neutral API; container files are written but not run here. This is stated wherever it matters.
- No LLM API key is configured. LLM providers are implemented and unit-tested against a fake transport; live-model behaviour is covered by tests marked `llm`, which are skipped unless a provider is configured.
