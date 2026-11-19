"""OpenTelemetry spans: emitted when configured, absent otherwise, never carrying data."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest

pytest.importorskip("opentelemetry.sdk", reason="install the otel extra")

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from decisense.common.telemetry import configure_tracing, disable_tracing, span
from decisense.llm.base import LLMRequest
from decisense.llm.factory import TracedProvider
from tests.fakes import ScriptedLLM
from tests.helpers import PipelineEnv


@pytest.fixture
def exporter() -> Iterator[InMemorySpanExporter]:
    memory = InMemorySpanExporter()
    assert configure_tracing("", exporter=memory)
    yield memory
    disable_tracing()


def test_spans_are_a_no_op_when_tracing_is_off() -> None:
    disable_tracing()
    with span("anything", a=1) as current:
        assert current is None


def test_an_analysis_produces_nested_spans_without_data(
    exporter: InMemorySpanExporter, minimal_env: PipelineEnv
) -> None:
    record, _ = minimal_env.run("What were total sales last month?")
    spans = exporter.get_finished_spans()
    names = [s.name for s in spans]
    assert "analysis" in names
    assert "tool.calculate_kpi" in names

    analysis = next(s for s in spans if s.name == "analysis")
    tool = next(s for s in spans if s.name == "tool.calculate_kpi")
    assert analysis.attributes is not None
    assert tool.attributes is not None
    assert analysis.attributes["decisense.analysis_id"] == record.id
    assert analysis.attributes["decisense.outcome"] == "answered"
    assert tool.attributes["decisense.ok"] is True
    assert tool.attributes["decisense.queries"] >= 1
    # Tool calls run inside the analysis span (through the MCP layer and a worker thread).
    assert tool.context.trace_id == analysis.context.trace_id

    # Attributes are identifiers, names, counts and statuses: no values from the data.
    for item in spans:
        for value in (item.attributes or {}).values():
            assert not (isinstance(value, float) and value > 1000), (item.name, value)


def test_llm_calls_are_traced_with_model_and_tokens(exporter: InMemorySpanExporter) -> None:
    from pydantic import BaseModel

    class Answer(BaseModel):
        ok: bool

    provider = TracedProvider(ScriptedLLM({"planner": [Answer(ok=True)]}))
    request = LLMRequest(system="s", prompt="p", prompt_name="planner", prompt_version="planner-1")
    asyncio.run(provider.generate_structured(request, Answer))
    (traced,) = exporter.get_finished_spans()
    assert traced.name == "llm.planner"
    assert traced.attributes is not None
    assert traced.attributes["decisense.model"] == "scripted-1"
    assert traced.attributes["decisense.input_tokens"] == 100
    assert traced.attributes["decisense.prompt_version"] == "planner-1"
