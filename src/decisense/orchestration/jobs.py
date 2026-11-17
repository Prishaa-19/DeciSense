"""Background execution of analyses.

`JobRunner` is the seam for a real queue. The MVP runs analyses on a bounded
thread pool inside the API process; a Celery, RQ or cloud-queue implementation
would satisfy the same two methods. Cancellation is cooperative: the API marks
the analysis cancelled and the runner stops at the next graph node.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from decisense.common.logging import get_logger
from decisense.orchestration.runner import AnalysisRunner

log = get_logger(__name__)


class JobRunner(Protocol):
    def submit(self, analysis_id: str) -> None: ...

    def shutdown(self) -> None: ...


def _run(runner: AnalysisRunner, analysis_id: str) -> None:
    try:
        asyncio.run(runner.run(analysis_id))
    except Exception as exc:  # the runner records failures itself; this is the last resort
        log.error(
            "job_crashed", analysis_id=analysis_id, error_type=type(exc).__name__, exc_info=exc
        )


class ThreadJobRunner:
    def __init__(self, runner: AnalysisRunner, max_workers: int = 2) -> None:
        self._runner = runner
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="analysis")

    def submit(self, analysis_id: str) -> None:
        self._pool.submit(_run, self._runner, analysis_id)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class InlineJobRunner:
    """Runs the analysis before `submit` returns. For tests and debugging."""

    def __init__(self, runner: AnalysisRunner) -> None:
        self._runner = runner

    def submit(self, analysis_id: str) -> None:
        _run(self._runner, analysis_id)

    def shutdown(self) -> None:
        return None
