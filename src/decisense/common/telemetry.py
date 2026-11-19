"""OpenTelemetry tracing, optional.

`span(...)` is used around each analysis, tool call and LLM call. It costs
nothing unless tracing has been configured: with `OTEL_ENDPOINT` set and the
`otel` extra installed (`uv sync --extra otel`), spans are exported over
OTLP/HTTP. Attributes are identifiers, names, counts and durations, never data.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from decisense.common.logging import get_logger

log = get_logger(__name__)

_tracer: Any = None
SERVICE_NAME = "decisense"


def configure_tracing(endpoint: str, *, exporter: Any = None) -> bool:
    """Start exporting spans. Returns False (and leaves tracing off) if OTel is not installed.

    `exporter` lets tests capture spans in memory instead of sending them.
    """
    global _tracer
    if not endpoint and exporter is None:
        return False
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
    except ImportError:
        log.warning("tracing_unavailable", reason="install the otel extra: uv sync --extra otel")
        return False
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces"))
        )
    # A private provider, not the global one, so configuring tracing twice (tests,
    # several app instances in one process) never fights over global state.
    _tracer = provider.get_tracer("decisense")
    log.info("tracing_enabled", endpoint=endpoint or "(in-memory)")
    return True


def disable_tracing() -> None:
    global _tracer
    _tracer = None


@contextmanager
def span(name: str, **attributes: str | int | float | bool | None) -> Iterator[Any]:
    """A tracing span, or nothing when tracing is off."""
    if _tracer is None:
        yield None
        return
    clean = {f"decisense.{k}": v for k, v in attributes.items() if v is not None}
    with _tracer.start_as_current_span(name, attributes=clean) as current:
        yield current


def set_attributes(current: Any, **attributes: str | int | float | bool | None) -> None:
    if current is None:
        return
    for key, value in attributes.items():
        if value is not None:
            current.set_attribute(f"decisense.{key}", value)
