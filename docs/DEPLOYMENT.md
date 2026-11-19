# DeciSense — Deployment

> **Status.** The images, the Compose stack and the PostgreSQL path are built and run by the CI `docker` job on every pull request: it starts the stack, waits for health checks and runs an end-to-end smoke test. They have not been run on a developer machine, which had no Docker.

## Shape

Three processes and a database. Nothing more is needed for the MVP.

```text
browser ─► web (Next.js, :3000) ─► api (FastAPI + LangGraph + MCP in-process, :8000) ─► PostgreSQL
                                                     │
                                                     └─► object store volume (uploads + Parquet)
```

The MCP server runs inside the API process: each analysis builds its own scoped server instance and talks to it over FastMCP's in-memory transport. A separate MCP container is only needed for external MCP clients; the same image runs `decisense-mcp --http`.

## Docker Compose

```bash
cp .env.example .env          # set POSTGRES_PASSWORD, API_KEY, and LLM settings if wanted
docker compose up --build
open http://localhost:3000
```

| Service | Image | Notes |
|---|---|---|
| `db` | `postgres:16-alpine` | Health-checked; data in the `pgdata` volume |
| `api` | `docker/api.Dockerfile` | Python 3.11, `uv sync --frozen` with the `anthropic` and `postgres` extras; non-root; health check on `/api/v1/health`; uploads in the `objects` volume; JSON logs |
| `web` | `docker/web.Dockerfile` | Next.js standalone build; non-root; reaches the API at `http://api:8000` and adds `API_KEY` server-side |

Start order is gated on health: web waits for api, and api waits for db.

## Environment

See `.env.example`. In production set at least:

- `APP_ENV=production`
- `DATABASE_URL=postgresql+psycopg://…`
- `API_KEY` (and the same value as `DECISENSE_API_KEY` for the web container)
- `CORS_ORIGINS` (only needed if a browser calls the API directly; the web app does not)
- `LLM_PROVIDER`, `LLM_MODEL` and `LLM_API_KEY` if an LLM is wanted. With `none` the system runs entirely on its deterministic agents.
- `OTEL_ENDPOINT` to export traces (the image needs the `otel` extra added to its `uv sync`)

## Database

Tables are created at start-up with SQLAlchemy `create_all`. There is no migration tool yet, so a schema change needs a fresh database or a manual migration. Adding Alembic is the first item on the deployment roadmap.

## Object storage

The local object store writes under `STORAGE_ROOT`. The `ObjectStore` protocol (`storage/object_store.py`) is the seam for S3, Azure Blob or GCS: implement `put/get/exists/delete_prefix/local_path`. `local_path` can download to a cache, because DuckDB reads Parquet from a path.

## Scaling notes

- Analyses run on a thread pool inside the API process (`MAX_CONCURRENT_ANALYSES`). On restart, analyses left running are marked failed. For more throughput, or to survive restarts, implement the `JobRunner` protocol (`orchestration/jobs.py`) on a real queue (Celery, RQ, or a cloud queue) and run workers from the same image.
- Every tool call loads its dataset into a fresh in-memory DuckDB. At the 50 MB upload limit this takes milliseconds to tens of milliseconds (ADR-0004). Larger data would want a cached connection per analysis.
- Put a reverse proxy with TLS and rate limiting in front of the web container.

## CI

`.github/workflows/ci.yml` runs on every pull request and every push to `main`:

- **backend:** `uv sync --frozen`, ruff format and lint, strict mypy, and the full pytest suite, including the evaluation thresholds;
- **web:** `npm ci`, ESLint, `tsc --noEmit` and `next build`;
- **docker:** `docker compose up --build --wait` (PostgreSQL, API, web), then `python3 scripts/smoke_test.py http://localhost:3000 postgresql`. The smoke test checks that the API is healthy on PostgreSQL with all 13 tools. It then loads the sample dataset, analyses "Why did revenue decline in Q3?" over MCP, and verifies the answer, recommendations, charts, stored evidence with dataset hashes, and that every "Why?" chain reaches its SQL. Service logs are printed after every run.
