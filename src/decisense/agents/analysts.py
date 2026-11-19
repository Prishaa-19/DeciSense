"""The analyst agents: bounded executors of the plan.

The data analyst and the ML analyst share this implementation and differ in
what they are allowed to do: each may call only the tools the registry assigns
to it. An analyst takes its tasks from the plan, calls each tool through the
`ToolClient`, retries transient failures with backoff, and turns every
successful result into evidence and findings.

It does not decide what to analyse. That is the planner's and the critic's
job, which keeps tool use auditable and the number of calls predictable.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from decisense.agents.support import trace
from decisense.contracts.analysis import AgentName, PlanTask, TaskOutcome, TaskStatus, TraceEvent
from decisense.contracts.evidence import Evidence, Finding
from decisense.contracts.tools import ToolErrorCode, ToolResult
from decisense.evidence.builders import build_evidence
from decisense.evidence.findings import FindingIds, findings_from_evidence
from decisense.tools.client import ToolClient
from decisense.tools.registry import ToolRegistry

MAX_ATTEMPTS = 3


@dataclass
class AnalystResult:
    outcomes: list[TaskOutcome] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    events: list[TraceEvent] = field(default_factory=list)
    tool_calls: int = 0


class AnalystAgent:
    def __init__(
        self,
        name: AgentName,
        registry: ToolRegistry,
        *,
        max_attempts: int = MAX_ATTEMPTS,
        backoff_seconds: float = 0.25,
    ) -> None:
        self.name = name
        self._registry = registry
        self._allowed = {spec.name for spec in registry.for_agent(name)}
        self._max_attempts = max_attempts
        self._backoff = backoff_seconds

    @property
    def allowed_tools(self) -> set[str]:
        return set(self._allowed)

    async def run(
        self,
        tasks: list[PlanTask],
        client: ToolClient,
        *,
        analysis_id: str,
        ids: FindingIds,
        calls_remaining: int,
    ) -> AnalystResult:
        result = AnalystResult()
        for task in tasks:
            if task.agent != self.name:
                continue
            if task.tool not in self._allowed:
                self._skip(
                    result, task, "tool_not_allowed", f"{self.name.value} may not call {task.tool}."
                )
                continue
            if calls_remaining - result.tool_calls <= 0:
                self._skip(
                    result,
                    task,
                    "budget_exhausted",
                    "The tool-call budget for this analysis was used up.",
                )
                continue
            await self._execute(task, client, analysis_id, ids, result, calls_remaining)
        return result

    def _skip(self, result: AnalystResult, task: PlanTask, code: str, message: str) -> None:
        result.outcomes.append(
            TaskOutcome(
                task_id=task.id, tool=task.tool, agent=self.name, status=TaskStatus.SKIPPED,
                error_code=code, error_message=message, attempts=0,
            )
        )  # fmt: skip
        result.events.append(
            trace(self.name, "tool_call", f"Skipped {task.tool}", status="info",
                  task_id=task.id, reason=code, message=message)
        )  # fmt: skip

    async def _execute(
        self,
        task: PlanTask,
        client: ToolClient,
        analysis_id: str,
        ids: FindingIds,
        result: AnalystResult,
        calls_remaining: int,
    ) -> None:
        response: ToolResult | None = None
        attempts = 0
        total_ms = 0.0
        while attempts < self._max_attempts and calls_remaining - result.tool_calls > 0:
            attempts += 1
            result.tool_calls += 1
            response = await client.call(task.tool, task.arguments)
            total_ms += response.provenance.duration_ms if response.provenance else 0.0
            if response.ok or response.error is None or not response.error.retryable:
                break
            if attempts < self._max_attempts:
                # Only transient failures (timeouts, unexpected errors) are retried.
                result.events.append(
                    trace(self.name, "retry", f"Retrying {task.tool}", status="info", task_id=task.id,
                          attempt=attempts, reason=response.error.code.value)
                )  # fmt: skip
                await asyncio.sleep(self._backoff * 2 ** (attempts - 1))
        assert response is not None
        shown = {k: v for k, v in task.arguments.items() if k != "dataset_id"}

        if not response.ok or response.output is None:
            error = response.error
            code = error.code.value if error else ToolErrorCode.EXECUTION_ERROR.value
            message = error.message if error else "The tool returned no result."
            result.outcomes.append(
                TaskOutcome(
                    task_id=task.id, tool=task.tool, agent=self.name, status=TaskStatus.FAILED,
                    error_code=code, error_message=message, attempts=attempts, duration_ms=total_ms,
                )
            )  # fmt: skip
            result.events.append(
                trace(self.name, "tool_call", f"{task.tool} failed: {code}", status="error",
                      duration_ms=total_ms, task_id=task.id, tool=task.tool, arguments=shown,
                      error_code=code, message=message, attempts=attempts, transport=client.transport)
            )  # fmt: skip
            return

        spec = self._registry.get(task.tool)
        assert spec is not None
        evidence = build_evidence(
            response, analysis_id=analysis_id, task_id=task.id, evidence_type=spec.evidence_type
        )
        findings = findings_from_evidence(evidence, task.purpose, ids)
        result.evidence.append(evidence)
        result.findings.extend(findings)
        result.outcomes.append(
            TaskOutcome(
                task_id=task.id, tool=task.tool, agent=self.name, status=TaskStatus.COMPLETED,
                evidence_id=evidence.id, attempts=attempts, duration_ms=total_ms,
            )
        )  # fmt: skip
        provenance = response.provenance
        result.events.append(
            trace(
                self.name, "tool_call", task.title, duration_ms=total_ms,
                task_id=task.id, tool=task.tool, tool_version=provenance.tool_version if provenance else None,
                arguments=shown, evidence_id=evidence.id, evidence_title=evidence.title,
                queries=len(provenance.queries) if provenance else 0, attempts=attempts,
                transport=client.transport, findings=[f.id for f in findings],
            )
        )  # fmt: skip
