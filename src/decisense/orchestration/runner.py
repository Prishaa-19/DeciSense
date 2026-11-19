"""Runs one analysis from queued to a terminal status, persisting as it goes.

After every graph node the record (plan, task outcomes, trace, progress) and the
evidence collected so far are saved. That is what lets a client poll for live
progress, and it means a crash leaves a truthful partial record behind.
"""

from __future__ import annotations

import time
from typing import Literal

from decisense import __version__
from decisense.agents.analysts import AnalystAgent
from decisense.agents.critic import Critic
from decisense.agents.decision import DecisionAgent
from decisense.agents.planner import Planner
from decisense.agents.support import trace
from decisense.common.clock import utcnow
from decisense.common.config import Settings
from decisense.common.logging import get_logger, log_context
from decisense.common.telemetry import set_attributes, span
from decisense.contracts.analysis import (
    AgentName,
    AnalysisRecord,
    AnalysisStatus,
    ProgressStep,
    RunMetadata,
    TaskStatus,
)
from decisense.llm.base import LLMProvider
from decisense.mcp_server.client import open_tool_client
from decisense.orchestration.graph import RECURSION_LIMIT, GraphDeps, build_graph
from decisense.orchestration.state import AnalysisState
from decisense.storage.repositories import AnalysisRepository, DatasetRepository
from decisense.tools.executor import ToolExecutor, ToolScope

log = get_logger(__name__)
StepStatus = Literal["pending", "running", "done", "failed", "skipped"]


def progress_steps(state: AnalysisState) -> list[ProgressStep]:
    """The checklist shown while an analysis runs, derived from the state."""
    plan = state.analysis_plan
    finished = state.result is not None
    steps = [
        ProgressStep(key="plan", label="Plan the analysis", status="done" if plan else "running")
    ]
    outcomes = {o.task_id: o for o in state.task_outcomes}
    running_marked = False
    for task in plan.tasks if plan else []:
        outcome = outcomes.get(task.id)
        status: StepStatus
        if outcome is None:
            status = "skipped" if finished else "pending" if running_marked else "running"
            running_marked = True
        elif outcome.status is TaskStatus.COMPLETED:
            status = "done"
        elif outcome.status is TaskStatus.FAILED:
            status = "failed"
        else:
            status = "skipped"
        steps.append(ProgressStep(key=task.id, label=task.title, status=status))
    if plan is not None and (plan.tasks or finished):
        all_ran = all(t.id in outcomes for t in plan.tasks)
        reviewed = bool(state.critiques) and not state.pending_tasks
        if plan.tasks:
            steps.append(
                ProgressStep(
                    key="validate",
                    label="Validate the evidence",
                    status="done" if finished or reviewed else "running" if all_ran else "pending",
                )
            )
        steps.append(
            ProgressStep(
                key="decide",
                label="Form the answer",
                status="done" if finished else "running" if reviewed else "pending",
            )
        )
    return steps


class AnalysisRunner:
    def __init__(
        self,
        *,
        settings: Settings,
        executor: ToolExecutor,
        datasets: DatasetRepository,
        analyses: AnalysisRepository,
        llm: LLMProvider | None,
    ) -> None:
        self._settings = settings
        self._executor = executor
        self._datasets = datasets
        self._analyses = analyses
        self._llm = llm

    async def run(self, analysis_id: str) -> AnalysisRecord | None:
        record = self._analyses.get(analysis_id)
        if record is None or record.status is not AnalysisStatus.QUEUED:
            return record
        with (
            log_context(analysis_id=analysis_id, session_id=record.session_id),
            span("analysis", analysis_id=analysis_id, dataset_id=record.dataset_id) as current,
        ):
            done = await self._run(record)
            set_attributes(
                current,
                status=done.status.value,
                outcome=done.result.outcome.value if done.result else None,
                tool_calls=len(done.task_outcomes),
            )
            return done

    async def _run(self, record: AnalysisRecord) -> AnalysisRecord:
        started = time.perf_counter()
        record.status = AnalysisStatus.RUNNING
        record.started_at = utcnow()
        record.progress = [ProgressStep(key="plan", label="Plan the analysis", status="running")]
        self._analyses.save(record)
        state = AnalysisState(
            analysis_id=record.id,
            session_id=record.session_id,
            dataset_ids=[record.dataset_id],
            user_question=record.question,
        )
        try:
            stored = self._datasets.get(record.dataset_id)
            if stored is None:
                raise LookupError("The dataset for this analysis no longer exists.")
            registry = self._executor.registry
            scope = ToolScope(
                owner=stored.meta.owner,
                dataset_ids=frozenset({record.dataset_id}),
                analysis_id=record.id,
            )
            async with open_tool_client(
                self._settings.tool_transport, self._executor, scope, self._datasets
            ) as client:
                graph = build_graph(
                    GraphDeps(
                        planner=Planner(registry, self._llm),
                        data_analyst=AnalystAgent(AgentName.DATA_ANALYST, registry),
                        ml_analyst=AnalystAgent(AgentName.ML_ANALYST, registry),
                        critic=Critic(registry, self._llm),
                        decision=DecisionAgent(self._llm),
                        client=client,
                        dataset=stored.meta,
                        max_tool_calls=self._settings.max_tool_calls,
                        max_critic_loops=self._settings.max_critic_loops,
                    )
                )
                async for snapshot in graph.astream(
                    state, stream_mode="values", config={"recursion_limit": RECURSION_LIMIT}
                ):
                    state = AnalysisState.model_validate(snapshot)
                    if self._analyses.get_status(record.id) is AnalysisStatus.CANCELLED:
                        record.status = AnalysisStatus.CANCELLED
                        break
                    self._apply(record, state)
                    self._analyses.save(record)
                    self._analyses.replace_evidence(record.id, state.evidence)

            if record.status is AnalysisStatus.CANCELLED:
                record.error = "Cancelled by the user."
            elif state.result is None:
                raise RuntimeError("The analysis ended without producing a result.")
            else:
                record.status = AnalysisStatus.COMPLETED
                record.result = state.result
        except Exception as exc:
            log.error("analysis_failed", error_type=type(exc).__name__, exc_info=exc)
            record.status = AnalysisStatus.FAILED
            record.error = (
                str(exc)
                if isinstance(exc, LookupError)
                else f"The analysis failed unexpectedly ({type(exc).__name__})."
            )
            state.execution_trace.append(
                trace(AgentName.SYSTEM, "error", "Analysis failed", status="error",
                      error_type=type(exc).__name__).model_copy(update={"seq": len(state.execution_trace) + 1})
            )  # fmt: skip

        self._apply(record, state)
        record.metadata = self._metadata(record, state)
        record.completed_at = utcnow()
        record.duration_ms = round((time.perf_counter() - started) * 1000, 1)
        self._analyses.save(record)
        self._analyses.replace_evidence(record.id, state.evidence)
        log.info(
            "analysis_finished",
            status=record.status.value,
            outcome=record.result.outcome.value if record.result else None,
            tool_calls=state.tool_calls_used,
            duration_ms=record.duration_ms,
        )
        return record

    @staticmethod
    def _apply(record: AnalysisRecord, state: AnalysisState) -> None:
        record.plan = state.analysis_plan
        record.task_outcomes = state.task_outcomes
        record.critiques = state.critiques
        record.trace = state.execution_trace
        record.progress = progress_steps(state)

    def _metadata(self, record: AnalysisRecord, state: AnalysisState) -> RunMetadata:
        calls = [e for e in state.execution_trace if e.kind == "llm_call"]
        used_tools = {o.tool for o in state.task_outcomes}
        versions = self._executor.registry.versions()
        dataset_versions = {
            e.provenance.dataset_id: e.provenance.dataset_version
            for e in state.evidence
            if e.provenance
        }
        return RunMetadata(
            app_version=__version__,
            llm_provider=self._settings.llm_provider,
            llm_model=self._llm.model if self._llm else None,
            llm_models_used=list(dict.fromkeys(str(e.detail.get("model")) for e in calls)),
            prompt_versions={
                str(e.detail["prompt"]): str(e.detail["prompt_version"]) for e in calls
            },
            tool_versions={name: versions[name] for name in sorted(used_tools) if name in versions},
            dataset_versions=dataset_versions,
            tool_transport=self._settings.tool_transport,
            llm_input_tokens=sum(int(e.detail.get("input_tokens", 0)) for e in calls),
            llm_output_tokens=sum(int(e.detail.get("output_tokens", 0)) for e in calls),
        )
