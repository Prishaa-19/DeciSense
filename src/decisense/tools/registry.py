"""The tool registry: one `ToolSpec` per analytics capability.

This is the single list of what the system can compute. The MCP server, the
in-process client, the planner's validation, `GET /api/v1/tools` and the docs
are all driven from it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, create_model

from decisense.analytics.context import AnalysisContext
from decisense.contracts.analysis import AgentName
from decisense.contracts.api import ToolInfo
from decisense.contracts.dataset import DatasetMeta
from decisense.contracts.evidence import EvidenceType
from decisense.contracts.tools import Provenance, ToolError, ToolInput, ToolOutput


@dataclass
class ToolEnv:
    """What a handler receives: a sandboxed query context and the dataset's metadata."""

    ctx: AnalysisContext
    meta: DatasetMeta


Handler = Callable[[ToolEnv, Any], ToolOutput]
# (validated arguments, dataset column names) -> reason the call cannot run, or None
Precheck = Callable[[Any, list[str]], str | None]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    version: str
    description: str
    input_model: type[ToolInput]
    output_model: type[ToolOutput]
    agents: tuple[AgentName, ...]
    handler: Handler
    evidence_type: EvidenceType
    needs_connection: bool = True
    precheck: Precheck | None = None  # cheap check run when a plan is validated

    def envelope_model(self) -> type[BaseModel]:
        """Pydantic model of the `ToolResult` envelope with this tool's concrete output type."""
        name = "".join(part.title() for part in self.name.split("_")) + "Result"
        output_type: Any = self.output_model | None
        return create_model(
            name,
            ok=(bool, ...),
            tool=(str, ...),
            output=(output_type, None),
            error=(ToolError | None, None),
            provenance=(Provenance | None, None),
        )

    def info(self) -> ToolInfo:
        return ToolInfo(
            name=self.name,
            version=self.version,
            description=self.description,
            agents=[a.value for a in self.agents],
            input_schema=self.input_model.model_json_schema(),
            output_schema=self.output_model.model_json_schema(),
        )


class DuplicateToolError(ValueError):
    pass


class ToolRegistry:
    def __init__(self, specs: Iterable[ToolSpec]) -> None:
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs:
            if spec.name in self._specs:
                raise DuplicateToolError(spec.name)
            self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def names(self) -> list[str]:
        return list(self._specs)

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def for_agent(self, agent: AgentName) -> list[ToolSpec]:
        return [s for s in self._specs.values() if agent in s.agents]

    def versions(self) -> dict[str, str]:
        return {s.name: s.version for s in self._specs.values()}

    def info(self) -> list[ToolInfo]:
        return [s.info() for s in self._specs.values()]

    def with_extra(self, *specs: ToolSpec) -> ToolRegistry:
        """A new registry with additional tools (used by tests to add probes)."""
        return ToolRegistry([*self._specs.values(), *specs])

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, name: object) -> bool:
        return name in self._specs
