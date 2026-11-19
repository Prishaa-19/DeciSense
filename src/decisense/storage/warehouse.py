"""DuckDB access to a dataset (see ADR-0004).

Each call gets a fresh in-memory database containing exactly one table,
`dataset`, after which external access is disabled and the configuration is
locked. A query on this connection cannot read files, attach databases or
install extensions, whatever SQL it contains.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import duckdb

TABLE_NAME = "dataset"
DEFAULT_MEMORY_LIMIT = "2GB"


class QueryTimeoutError(Exception):
    pass


class DatasetConnection:
    """A sandboxed connection that records every query it runs."""

    def __init__(self, connection: duckdb.DuckDBPyConnection) -> None:
        self._con = connection
        self.queries: list[str] = []
        self._timed_out = False

    def _run(self, sql: str, params: list[Any] | None) -> duckdb.DuckDBPyConnection:
        self.queries.append(" ".join(sql.split()))
        try:
            return self._con.execute(sql, params or [])
        except duckdb.InterruptException as exc:
            if self._timed_out:
                raise QueryTimeoutError("Query exceeded the time limit.") from exc
            raise

    def fetchall(self, sql: str, params: list[Any] | None = None) -> list[tuple[Any, ...]]:
        return self._run(sql, params).fetchall()

    def fetchone(self, sql: str, params: list[Any] | None = None) -> tuple[Any, ...] | None:
        return self._run(sql, params).fetchone()

    def fetchdicts(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        cursor = self._run(sql, params)
        names = [d[0] for d in cursor.description or []]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]

    def fetchdf(self, sql: str, params: list[Any] | None = None) -> Any:
        return self._run(sql, params).df()

    def interrupt_for_timeout(self) -> None:
        self._timed_out = True
        self._con.interrupt()


@contextmanager
def open_dataset(
    parquet_path: Path,
    *,
    timeout_seconds: float | None = None,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
) -> Iterator[DatasetConnection]:
    # The limit is fixed at creation; with the configuration locked a query cannot raise it.
    con = duckdb.connect(":memory:", config={"memory_limit": memory_limit})
    timer: threading.Timer | None = None
    try:
        con.execute(
            f"CREATE TABLE {TABLE_NAME} AS SELECT * FROM read_parquet(?)", [parquet_path.as_posix()]
        )
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
        wrapped = DatasetConnection(con)
        if timeout_seconds is not None:
            timer = threading.Timer(timeout_seconds, wrapped.interrupt_for_timeout)
            timer.daemon = True
            timer.start()
        yield wrapped
    finally:
        if timer is not None:
            timer.cancel()
        con.close()
