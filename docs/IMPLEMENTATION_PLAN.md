# DeciSense — Implementation Plan

Phases run in order. Each ends with tests run, failures fixed, docs updated and a commit. Status is updated as phases complete.

Last verified 2026-11-19 on `feat/decisense-mvp`:

- backend: 673 tests pass; ruff (lint and format) and strict mypy are clean; the benchmark meets 31 of 31 golden questions;
- web: ESLint, `tsc --noEmit` and `next build` pass.

| # | Phase | Deliverables | Exit test | Status |
|---|---|---|---|---|
| 0 | Architecture | Six design docs, ADRs, Pydantic contracts, ORM schema, agent state | Contracts import; schema tests pass | done |
| 1 | Foundation | Settings, structured logging, ids, error types, object store, metadata DB, FastAPI app with `/health`, auth dependency | Health endpoint test; storage round-trip tests | done |
| 2 | Data layer | CSV/XLSX parsing and validation, type inference, profiling, metric catalog, Parquet + DuckDB loader, dataset endpoints, synthetic data generator | Malformed-file tests; profile values on a known fixture | done |
| 3 | Analytics engine | Periods, KPI, comparison, trend, decomposition + PVM, anomalies, dimension performance, RFM, forecasting with backtests, elasticity, regression | Hand-computed expected values for every function | done |
| 4 | Tools + MCP | Tool registry, executor (timeout, provenance, audit), SQL guard, FastMCP server, `ToolClient` implementations | MCP protocol tests: listing, calls, errors, timeout, determinism | done |
| 5 | Agents | LLM abstraction and providers, planner (rules + LLM), analysts, critic, decision, confidence | Agent tests with scripted fake provider | done |
| 6 | Evidence | Evidence builders, finding templates, grounding checks, graph, explanation, chart specs | Grounding tests incl. adversarial text | done |
| 7 | Orchestration | LangGraph graph, runner, job runner, persistence, session and analysis endpoints | End-to-end API test for the four demo scenarios | done |
| 8 | Frontend | Landing, datasets, upload and profile, sessions, analysis page (progress, answer, findings, charts, recommendations, Why?, trace) | Type check, lint, production build; run against the API | done: verified by screenshots at desktop, 390px phone width (no horizontal overflow) and dark mode |
| 9 | Evaluation | Golden questions, oracles, harness, report, thresholds in CI | `decisense-eval` report generated; threshold test passes | done |
| 10 | Hardening | Security and privacy review, error-path review, performance timings | Full suite, ruff, mypy clean | done: XLSX expansion limit, DuckDB memory cap, plan-time SQL screening, OpenTelemetry spans; open items listed in `docs/SECURITY.md` |
| 11 | Documentation | README, API, data pipeline, security, deployment docs, evaluation results | Docs match the code | done |
| 12 | Deployment | Dockerfiles, Compose (API + web + Postgres), CI workflow | Compose file validated where Docker is available | done: images built and the stack run on PostgreSQL with an end-to-end smoke test, by the CI `docker` job |

Phases 5 and 6 were built together in practice: the agents cannot produce findings without the evidence builders.

## Known constraints of the build environment

- **No Docker and no PostgreSQL** on the development machine. The containers and the PostgreSQL path are verified by the CI `docker` job. The test suite runs on SQLite.
- **No Claude API key.** The Claude provider is tested against a faked SDK client. The OpenAI-compatible provider was also run by hand against Gemini's free tier (29 of 31 benchmark questions; the run exposed three planner and decision defects, fixed with tests). Every LLM path in the agents is tested end to end with a scripted model, including adversarial answers. No automated test calls a live model.
