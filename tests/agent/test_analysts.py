"""The analyst agents: allowlists, retries, budgets, and evidence from results."""

from __future__ import annotations

import asyncio
from typing import Any

from decisense.agents.analysts import AnalystAgent, AnalystResult
from decisense.contracts.analysis import AgentName, PlanTask, TaskStatus
from decisense.contracts.evidence import EvidenceType
from decisense.contracts.tools import ToolError, ToolErrorCode, ToolResult
from decisense.evidence.findings import FindingIds
from decisense.tools.client import InProcessToolClient
from decisense.tools.executor import ToolScope
from tests.helpers import PipelineEnv


class FlakyClient:
    """A ToolClient that fails a set number of times before delegating to a real one."""

    transport = "fake"

    def __init__(self, real: Any, failures: list[ToolError]) -> None:
        self._real = real
        self._failures = list(failures)
        self.calls: list[str] = []

    async def call(self, tool: str, arguments: dict[str, Any]) -> ToolResult:
        self.calls.append(tool)
        if self._failures:
            return ToolResult(ok=False, tool=tool, error=self._failures.pop(0))
        result: ToolResult = await self._real.call(tool, arguments)
        return result

    async def list_tools(self) -> list[str]:
        return []


def task(
    env: PipelineEnv, tool: str, agent: AgentName, task_id: str = "t1", **arguments: Any
) -> PlanTask:
    return PlanTask(
        id=task_id, title=f"Run {tool}", agent=agent, tool=tool,  # type: ignore[arg-type]
        arguments={"dataset_id": env.dataset_id, **arguments}, rationale="test", purpose="kpi",
    )  # fmt: skip


def run(
    agent: AnalystAgent, tasks: list[PlanTask], client: Any, calls_remaining: int = 20
) -> AnalystResult:
    return asyncio.run(
        agent.run(
            tasks, client, analysis_id="an_test", ids=FindingIds(), calls_remaining=calls_remaining
        )
    )


def real_client(env: PipelineEnv) -> InProcessToolClient:
    return InProcessToolClient(env.ctx.executor, ToolScope(dataset_ids=frozenset({env.dataset_id})))


def analyst(env: PipelineEnv, name: AgentName) -> AnalystAgent:
    return AnalystAgent(name, env.ctx.registry, backoff_seconds=0.0)


TIMEOUT = ToolError(code=ToolErrorCode.TIMEOUT, message="too slow", retryable=True)


def test_each_agent_has_its_own_tools(minimal_env: PipelineEnv) -> None:
    data = analyst(minimal_env, AgentName.DATA_ANALYST).allowed_tools
    ml = analyst(minimal_env, AgentName.ML_ANALYST).allowed_tools
    assert ml == {"forecast", "calculate_elasticity", "run_regression"}
    assert "compare_periods" in data
    assert not data & ml
    assert data | ml == set(minimal_env.ctx.registry.names())


def test_successful_task_becomes_evidence_and_findings(minimal_env: PipelineEnv) -> None:
    agent = analyst(minimal_env, AgentName.DATA_ANALYST)
    result = run(
        agent,
        [task(minimal_env, "calculate_kpi", AgentName.DATA_ANALYST, metric="revenue")],
        real_client(minimal_env),
    )
    (outcome,) = result.outcomes
    (evidence,) = result.evidence
    assert outcome.status is TaskStatus.COMPLETED
    assert outcome.evidence_id == evidence.id
    assert outcome.attempts == 1
    assert evidence.type is EvidenceType.METRIC
    assert evidence.task_id == "t1"
    assert evidence.analysis_id == "an_test"
    assert result.findings[0].evidence_ids == [evidence.id]
    assert result.tool_calls == 1
    event = result.events[-1]
    assert (event.kind, event.status, event.agent) == ("tool_call", "ok", AgentName.DATA_ANALYST)
    assert event.detail["arguments"] == {
        "metric": "revenue"
    }  # dataset id is not repeated in the trace
    assert event.detail["evidence_id"] == evidence.id


def test_an_agent_only_runs_its_own_tasks_and_refuses_tools_it_does_not_own(
    minimal_env: PipelineEnv,
) -> None:
    ml = analyst(minimal_env, AgentName.ML_ANALYST)
    tasks = [
        task(minimal_env, "calculate_kpi", AgentName.DATA_ANALYST, "t1", metric="revenue"),
        # A plan that wrongly hands a data tool to the ML analyst:
        task(minimal_env, "calculate_kpi", AgentName.ML_ANALYST, "t2", metric="revenue"),
    ]
    result = run(ml, tasks, real_client(minimal_env))
    (outcome,) = result.outcomes  # t1 is not the ML analyst's and is left alone
    assert outcome.task_id == "t2"
    assert outcome.status is TaskStatus.SKIPPED
    assert outcome.error_code == "tool_not_allowed"
    assert result.tool_calls == 0
    assert result.evidence == []


def test_transient_failures_are_retried_with_a_bound(minimal_env: PipelineEnv) -> None:
    agent = analyst(minimal_env, AgentName.DATA_ANALYST)
    kpi = task(minimal_env, "calculate_kpi", AgentName.DATA_ANALYST, metric="revenue")

    recovering = FlakyClient(real_client(minimal_env), [TIMEOUT, TIMEOUT])
    result = run(agent, [kpi], recovering)
    assert result.outcomes[0].status is TaskStatus.COMPLETED
    assert result.outcomes[0].attempts == 3
    assert len(recovering.calls) == 3
    assert [e.kind for e in result.events] == ["retry", "retry", "tool_call"]

    hopeless = FlakyClient(real_client(minimal_env), [TIMEOUT] * 10)
    result = run(agent, [kpi], hopeless)
    assert result.outcomes[0].status is TaskStatus.FAILED
    assert result.outcomes[0].error_code == "timeout"
    assert len(hopeless.calls) == 3  # never more than the limit


def test_deterministic_failures_are_not_retried(minimal_env: PipelineEnv) -> None:
    agent = analyst(minimal_env, AgentName.DATA_ANALYST)
    client = FlakyClient(real_client(minimal_env), [])
    result = run(
        agent,
        [task(minimal_env, "calculate_kpi", AgentName.DATA_ANALYST, metric="gross_profit")],
        client,
    )
    (outcome,) = result.outcomes
    assert outcome.status is TaskStatus.FAILED
    assert outcome.error_code == "metric_unavailable"
    assert outcome.attempts == 1
    assert client.calls == ["calculate_kpi"]
    assert result.events[-1].status == "error"
    assert "does not contain the columns needed" in (outcome.error_message or "")


def test_tool_call_budget_is_respected(minimal_env: PipelineEnv) -> None:
    agent = analyst(minimal_env, AgentName.DATA_ANALYST)
    tasks = [
        task(
            minimal_env,
            "calculate_kpi",
            AgentName.DATA_ANALYST,
            f"t{i}",
            metric="revenue",
            period=f"2025-0{i}",
        )
        for i in range(1, 5)
    ]
    result = run(agent, tasks, real_client(minimal_env), calls_remaining=2)
    statuses = [o.status for o in result.outcomes]
    assert statuses == [
        TaskStatus.COMPLETED,
        TaskStatus.COMPLETED,
        TaskStatus.SKIPPED,
        TaskStatus.SKIPPED,
    ]
    assert result.outcomes[2].error_code == "budget_exhausted"
    assert result.tool_calls == 2

    # Retries draw on the same budget.
    flaky = FlakyClient(real_client(minimal_env), [TIMEOUT] * 10)
    result = run(agent, tasks[:1], flaky, calls_remaining=2)
    assert len(flaky.calls) == 2
    assert result.outcomes[0].status is TaskStatus.FAILED
