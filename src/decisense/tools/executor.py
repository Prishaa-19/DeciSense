"""Tool execution: the one path every tool call takes, whatever the transport.

    look up tool -> check scope -> validate arguments -> load dataset (sandboxed)
    -> run handler under a time limit -> envelope with provenance -> audit log

Nothing raises across this boundary. Every outcome, including a rejected or
timed-out call, is a `ToolResult`.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Any

import duckdb
from pydantic import ValidationError

from decisense.analytics.context import AnalysisContext
from decisense.analytics.errors import AnalyticsError
from decisense.common.clock import utcnow
from decisense.common.logging import get_logger
from decisense.common.telemetry import set_attributes, span
from decisense.contracts.tools import (
    Provenance,
    ToolError,
    ToolErrorCode,
    ToolInput,
    ToolOutput,
    ToolResult,
)
from decisense.storage.object_store import ObjectStore
from decisense.storage.repositories import DatasetRepository, StoredDataset, ToolCallRepository
from decisense.storage.warehouse import (
    DEFAULT_MEMORY_LIMIT,
    DatasetConnection,
    QueryTimeoutError,
    open_dataset,
)
from decisense.tools.registry import ToolEnv, ToolRegistry, ToolSpec
from decisense.tools.sql_guard import SqlRejectedError

log = get_logger(__name__)

MAX_AUDIT_ARGUMENT_CHARS = 10_000


@dataclass(frozen=True)
class ToolScope:
    """What a caller is allowed to touch.

    `owner`        only datasets belonging to this principal (None = internal caller)
    `dataset_ids`  only these datasets (None = any dataset the owner has)
    `analysis_id`  recorded in the audit log
    """

    owner: str | None = None
    dataset_ids: frozenset[str] | None = None
    analysis_id: str | None = None


class _NoConnection:
    """Stands in for a database connection in tools that declared they do not need one."""

    def _refuse(self, *_: Any, **__: Any) -> Any:
        raise RuntimeError("This tool was registered with needs_connection=False.")

    fetchall = fetchone = fetchdicts = _refuse


class _Run:
    """State shared between the caller and the worker thread of one execution."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cancelled = False
        self.connection: DatasetConnection | None = None
        self.queries: list[str] = []


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        datasets: DatasetRepository,
        store: ObjectStore,
        *,
        timeout_seconds: float,
        memory_limit: str = DEFAULT_MEMORY_LIMIT,
        audit: ToolCallRepository | None = None,
        max_workers: int = 8,
    ) -> None:
        self.registry = registry
        self._datasets = datasets
        self._store = store
        self._timeout = timeout_seconds
        self._memory_limit = memory_limit
        self._audit = audit
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="tool")

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ public

    def execute(
        self, tool: str, arguments: dict[str, Any], scope: ToolScope | None = None
    ) -> ToolResult:
        scope = scope or ToolScope()
        with span(f"tool.{tool}", tool=tool, analysis_id=scope.analysis_id) as current:
            result = self._execute(tool, arguments, scope)
            set_attributes(
                current,
                ok=result.ok,
                error_code=result.error.code.value if result.error else None,
                queries=len(result.provenance.queries) if result.provenance else 0,
            )
            return result

    def _execute(self, tool: str, arguments: dict[str, Any], scope: ToolScope) -> ToolResult:
        started = time.perf_counter()
        executed_at = utcnow()
        spec = self.registry.get(tool)
        args: ToolInput | None = None
        stored: StoredDataset | None = None
        run = _Run()

        def finish(
            *, output: ToolOutput | None = None, error: ToolError | None = None
        ) -> ToolResult:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            provenance = None
            if spec is not None and args is not None and stored is not None:
                provenance = Provenance(
                    tool=spec.name,
                    tool_version=spec.version,
                    dataset_id=stored.meta.id,
                    dataset_version=stored.meta.content_hash,
                    input=args.model_dump(mode="json"),
                    queries=list(run.queries),
                    executed_at=executed_at,
                    duration_ms=duration_ms,
                )
            result = ToolResult(
                ok=error is None,
                tool=tool,
                output=output.model_dump(mode="json") if output is not None else None,
                error=error,
                provenance=provenance,
            )
            self._record(result, spec, arguments, scope, duration_ms)
            return result

        if spec is None:
            return finish(
                error=ToolError(
                    code=ToolErrorCode.UNKNOWN_TOOL,
                    message=f"There is no tool named '{tool}'.",
                    details={"available_tools": self.registry.names()},
                )
            )

        try:
            args = spec.input_model.model_validate(arguments)
        except ValidationError as exc:
            issues = [
                {"field": ".".join(str(p) for p in e["loc"]) or "(root)", "message": e["msg"]}
                for e in exc.errors(include_url=False, include_input=False)
            ]
            summary = "; ".join(f"{i['field']}: {i['message']}" for i in issues[:5])
            return finish(
                error=ToolError(
                    code=ToolErrorCode.INVALID_INPUT,
                    message=f"Invalid arguments for {tool}: {summary}",
                    details={"issues": issues},
                )
            )

        if scope.dataset_ids is not None and args.dataset_id not in scope.dataset_ids:
            return finish(
                error=ToolError(
                    code=ToolErrorCode.ACCESS_DENIED,
                    message="This dataset is not part of the current analysis session.",
                )
            )
        stored = self._datasets.get(args.dataset_id, scope.owner)
        if stored is None:
            return finish(
                error=ToolError(
                    code=ToolErrorCode.DATASET_NOT_FOUND,
                    message=f"Dataset '{args.dataset_id}' was not found.",
                )
            )

        future = self._pool.submit(self._work, spec, args, stored, run)
        try:
            output = future.result(timeout=self._timeout)
        except FutureTimeoutError:
            with run.lock:
                run.cancelled = True
                if run.connection is not None:
                    run.connection.interrupt_for_timeout()
            return finish(error=self._timeout_error(tool))
        except QueryTimeoutError:
            return finish(error=self._timeout_error(tool))
        except AnalyticsError as exc:
            return finish(error=ToolError(code=exc.code, message=exc.message, details=exc.details))
        except SqlRejectedError as exc:
            return finish(error=ToolError(code=ToolErrorCode.SQL_REJECTED, message=exc.reason))
        except duckdb.Error as exc:
            first_line = str(exc).strip().splitlines()[0][:300] if str(exc).strip() else ""
            return finish(
                error=ToolError(
                    code=ToolErrorCode.EXECUTION_ERROR,
                    message=f"The query failed: {first_line}",
                    details={"error_type": type(exc).__name__},
                )
            )
        except Exception as exc:
            log.error(
                "tool_failed_unexpectedly", tool=tool, error_type=type(exc).__name__, exc_info=exc
            )
            return finish(
                error=ToolError(
                    code=ToolErrorCode.EXECUTION_ERROR,
                    message=f"The tool failed unexpectedly ({type(exc).__name__}).",
                    retryable=True,
                    details={"error_type": type(exc).__name__},
                )
            )

        if not isinstance(output, spec.output_model):
            log.error("tool_returned_wrong_type", tool=tool, returned=type(output).__name__)
            return finish(
                error=ToolError(
                    code=ToolErrorCode.EXECUTION_ERROR,
                    message="The tool returned a result that does not match its contract.",
                )
            )
        return finish(output=output)

    # ---------------------------------------------------------------- internals

    def _timeout_error(self, tool: str) -> ToolError:
        return ToolError(
            code=ToolErrorCode.TIMEOUT,
            message=f"{tool} exceeded the {self._timeout:g}-second time limit.",
            retryable=True,
            details={"timeout_seconds": self._timeout},
        )

    def _work(
        self, spec: ToolSpec, args: ToolInput, stored: StoredDataset, run: _Run
    ) -> ToolOutput:
        """Runs on a worker thread. Owns the database connection for its whole life."""
        meta = stored.meta
        if not spec.needs_connection:
            env = ToolEnv(
                ctx=AnalysisContext(con=_NoConnection(), profile=meta.profile, dataset_id=meta.id),
                meta=meta,
            )
            return spec.handler(env, args)

        with open_dataset(
            self._store.local_path(stored.table_key), memory_limit=self._memory_limit
        ) as connection:
            with run.lock:
                if run.cancelled:
                    raise QueryTimeoutError("Cancelled before the query started.")
                run.connection = connection
            try:
                env = ToolEnv(
                    ctx=AnalysisContext(con=connection, profile=meta.profile, dataset_id=meta.id),
                    meta=meta,
                )
                return spec.handler(env, args)
            finally:
                with run.lock:
                    run.queries = list(connection.queries)
                    run.connection = None

    def _record(
        self,
        result: ToolResult,
        spec: ToolSpec | None,
        arguments: dict[str, Any],
        scope: ToolScope,
        duration_ms: float,
    ) -> None:
        log.info(
            "tool_call",
            tool=result.tool,
            ok=result.ok,
            error_code=result.error.code.value if result.error else None,
            duration_ms=duration_ms,
            analysis_id=scope.analysis_id,
        )
        if self._audit is None:
            return
        try:
            self._audit.log(
                result,
                dataset_id=str(arguments.get("dataset_id", ""))[:40],
                arguments=_audit_arguments(arguments),
                tool_version=spec.version if spec else "",
                duration_ms=duration_ms,
                analysis_id=scope.analysis_id,
            )
        except Exception as exc:  # the audit log must never break a tool call
            log.warning("tool_audit_failed", tool=result.tool, error_type=type(exc).__name__)


def _audit_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """Arguments as stored in the audit log: JSON-safe and bounded in size."""
    try:
        text = json.dumps(arguments, default=str)
    except (TypeError, ValueError):
        return {"_unserializable": True}
    if len(text) > MAX_AUDIT_ARGUMENT_CHARS:
        return {"_truncated": text[:MAX_AUDIT_ARGUMENT_CHARS]}
    loaded: dict[str, Any] = json.loads(text)
    return loaded
