"""The analysis graph.

    START ─► plan ──(nothing to run)────────────────────────────► decision ─► END
               │
               ▼
        data_analyst ─► ml_analyst ─► synthesize ─► critic ──(passed / budget spent)──► decision
               ▲                                      │
               └────────────(follow-up tasks)─────────┘

Each node returns a partial update of `AnalysisState`. The loop is bounded three
ways: the critic may schedule follow-ups only while `max_critic_loops` allows,
every tool call draws on `max_tool_calls`, and LangGraph's recursion limit is a
final backstop.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph

from decisense.agents.analysts import AnalystAgent, AnalystResult
from decisense.agents.critic import Critic, CriticInput
from decisense.agents.decision import DecisionAgent, DecisionInput
from decisense.agents.planner import Planner
from decisense.agents.support import trace
from decisense.contracts.analysis import AgentName, PlanTask, TraceEvent
from decisense.contracts.dataset import DatasetMeta
from decisense.contracts.evidence import Finding
from decisense.evidence.findings import FindingIds
from decisense.evidence.synthesis import synthesize
from decisense.orchestration.state import AnalysisState
from decisense.tools.client import ToolClient

RECURSION_LIMIT = 60
_FINDING_NUMBER = re.compile(r"^f_(\d+)$")


@dataclass
class GraphDeps:
    planner: Planner
    data_analyst: AnalystAgent
    ml_analyst: AnalystAgent
    critic: Critic
    decision: DecisionAgent
    client: ToolClient
    dataset: DatasetMeta
    max_tool_calls: int
    max_critic_loops: int


def _with_trace(state: AnalysisState, events: list[TraceEvent]) -> list[TraceEvent]:
    """Append events, numbering them in execution order."""
    start = len(state.execution_trace)
    return [
        *state.execution_trace,
        *(event.model_copy(update={"seq": start + i + 1}) for i, event in enumerate(events)),
    ]


def _finding_ids(findings: list[Finding]) -> FindingIds:
    numbers = [int(m.group(1)) for f in findings if (m := _FINDING_NUMBER.match(f.id))]
    return FindingIds(max(numbers, default=0))


def build_graph(deps: GraphDeps) -> Any:
    async def plan(state: AnalysisState) -> dict[str, Any]:
        result = await deps.planner.plan(state.user_question, deps.dataset)
        return {
            "intent": result.plan.intent,
            "analysis_plan": result.plan,
            "pending_tasks": list(result.plan.tasks),
            "execution_trace": _with_trace(state, result.events),
        }

    async def run_analyst(state: AnalysisState, agent: AnalystAgent) -> dict[str, Any]:
        mine = [t for t in state.pending_tasks if t.agent == agent.name]
        if not mine:
            return {}
        result: AnalystResult = await agent.run(
            mine,
            deps.client,
            analysis_id=state.analysis_id,
            ids=_finding_ids(state.findings),
            calls_remaining=deps.max_tool_calls - state.tool_calls_used,
        )
        return {
            "pending_tasks": [t for t in state.pending_tasks if t.agent != agent.name],
            "task_outcomes": [*state.task_outcomes, *result.outcomes],
            "evidence": [*state.evidence, *result.evidence],
            "findings": [*state.findings, *result.findings],
            "tool_calls_used": state.tool_calls_used + result.tool_calls,
            "execution_trace": _with_trace(state, result.events),
        }

    async def data_analyst(state: AnalysisState) -> dict[str, Any]:
        return await run_analyst(state, deps.data_analyst)

    async def ml_analyst(state: AnalysisState) -> dict[str, Any]:
        return await run_analyst(state, deps.ml_analyst)

    async def synthesize_findings(state: AnalysisState) -> dict[str, Any]:
        inferred = synthesize(state.findings, _finding_ids(state.findings))
        if not inferred:
            return {}
        event = trace(
            AgentName.DATA_ANALYST, "finding", f"{len(inferred)} inference(s) drawn across evidence",
            findings=[{"id": f.id, "topic": f.topic, "derived_from": f.derived_from} for f in inferred],
        )  # fmt: skip
        return {
            "findings": [*state.findings, *inferred],
            "execution_trace": _with_trace(state, [event]),
        }

    async def critic(state: AnalysisState) -> dict[str, Any]:
        assert state.analysis_plan is not None
        result = await deps.critic.review(
            CriticInput(
                plan=state.analysis_plan,
                outcomes=state.task_outcomes,
                evidence=state.evidence,
                findings=state.findings,
                iteration=state.critic_iterations + 1,
                loops_remaining=deps.max_critic_loops - state.critic_iterations,
                calls_remaining=deps.max_tool_calls - state.tool_calls_used,
                profile=deps.dataset.profile,
                dataset_id=deps.dataset.id,
            )
        )
        follow_ups: list[PlanTask] = result.critique.follow_up_tasks
        updated_plan = state.analysis_plan.model_copy(
            update={"tasks": [*state.analysis_plan.tasks, *follow_ups]}
        )
        return {
            "findings": result.findings,
            "critiques": [*state.critiques, result.critique],
            "critic_iterations": state.critic_iterations + 1,
            "analysis_plan": updated_plan,
            "pending_tasks": follow_ups,
            "execution_trace": _with_trace(state, result.events),
        }

    async def decision(state: AnalysisState) -> dict[str, Any]:
        assert state.analysis_plan is not None
        result = await deps.decision.decide(
            DecisionInput(
                plan=state.analysis_plan,
                outcomes=state.task_outcomes,
                evidence=state.evidence,
                findings=state.findings,
                critique=state.latest_critique,
                profile=deps.dataset.profile,
            )
        )
        return {
            "result": result.result,
            "recommendations": result.result.recommendations,
            "confidence": result.result.confidence,
            "assumptions": result.result.assumptions,
            "limitations": result.result.limitations,
            "execution_trace": _with_trace(state, result.events),
        }

    def after_plan(state: AnalysisState) -> str:
        return "analyse" if state.pending_tasks else "decide"

    def after_critic(state: AnalysisState) -> str:
        return "analyse" if state.pending_tasks else "decide"

    graph = StateGraph(AnalysisState)
    graph.add_node("plan", plan)
    graph.add_node("data_analyst", data_analyst)
    graph.add_node("ml_analyst", ml_analyst)
    graph.add_node("synthesize", synthesize_findings)
    graph.add_node("critic", critic)
    graph.add_node("decision", decision)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges(
        "plan", after_plan, {"analyse": "data_analyst", "decide": "decision"}
    )
    graph.add_edge("data_analyst", "ml_analyst")
    graph.add_edge("ml_analyst", "synthesize")
    graph.add_edge("synthesize", "critic")
    graph.add_conditional_edges(
        "critic", after_critic, {"analyse": "data_analyst", "decide": "decision"}
    )
    graph.add_edge("decision", END)
    return graph.compile()
