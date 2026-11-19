# ADR-0002: Metadata database through SQLAlchemy — PostgreSQL in deployment, SQLite locally

**Status:** accepted

## Context

The brief specifies PostgreSQL for application and session metadata. The metadata is small and simple: datasets, sessions, analyses, evidence, tool-call audit rows. A reviewer cloning the repository should be able to run it without installing a database, and the test suite should not need one.

## Decision

Access metadata only through SQLAlchemy 2 ORM models (`storage/models.py`) using dialect-neutral types (`JSON`, `String`, `DateTime`). `DATABASE_URL` chooses the engine. The default is a SQLite file under `.decisense/`; Docker Compose sets a PostgreSQL URL. Tables are created with `metadata.create_all` at startup.

## Consequences

- `git clone`, `uv sync`, run — no database setup.
- Tests run against SQLite in a temporary directory.
- PostgreSQL is the deployment target. It is exercised by the CI `docker` job, which runs the full stack and an end-to-end analysis against PostgreSQL 16. The test suite itself runs on SQLite. No dialect-specific SQL is used.
- No migration tool yet. `create_all` does not alter existing tables, so a schema change currently means recreating the metadata database. Alembic is the planned next step and is listed under limitations.
