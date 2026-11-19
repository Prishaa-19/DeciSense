# ADR-0004: Canonical Parquet per dataset, queried by ephemeral in-memory DuckDB

**Status:** accepted

## Context

DuckDB is the analytical engine. The obvious design is one persistent DuckDB file holding a table per dataset. That file would be a single-writer resource shared by concurrent analyses, would let any query see every dataset, and would tie analytical storage to one local path.

## Decision

At ingestion, write the typed table once as Parquet to the object store (`datasets/{id}/table.parquet`). For each tool execution:

1. open a new in-memory DuckDB connection;
2. `CREATE TABLE dataset AS SELECT * FROM read_parquet(...)`;
3. `SET enable_external_access = false` and `SET lock_configuration = true`;
4. run the tool's queries, then close the connection.

## Consequences

- **Isolation by construction.** A connection contains one table from one dataset and cannot touch the filesystem afterwards, even if a query slipped past the SQL guard.
- **No lock contention.** Concurrent analyses never share a connection or a file.
- **Storage portability.** The dataset is a Parquet object; moving to S3, Azure Blob or GCS changes the object store implementation only.
- **Cost.** The table is loaded on every tool call. For the MVP's upload limit this takes milliseconds to tens of milliseconds, and load time is recorded in tool duration. For much larger datasets the loader can switch to a view over Parquet or a cached connection per analysis; the interface (`open_dataset`) does not change.
- `DUCKDB_PATH` from the brief is unnecessary and is not a setting.
