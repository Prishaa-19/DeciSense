"""The LLM abstraction every agent depends on.

Agents receive `LLMProvider | None`. `None` means "run the rule-based baseline";
nothing above this module knows which vendor, if any, is behind the interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, Literal, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)
Effort = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class LLMRequest:
    system: str
    prompt: str
    prompt_name: str  # e.g. "planner"; recorded in the trace and run metadata
    prompt_version: str
    max_tokens: int = 16000
    effort: Effort = "medium"


@dataclass(frozen=True)
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class LLMResponse:
    text: str
    provider: str
    model: str  # the model that actually answered (may differ from the one requested)
    usage: LLMUsage
    duration_ms: float
    fallbacks: list[str] = field(default_factory=list)  # human-readable notes, if any occurred


@dataclass(frozen=True)
class StructuredResponse(Generic[T]):
    value: T
    provider: str
    model: str
    usage: LLMUsage
    duration_ms: float
    fallbacks: list[str] = field(default_factory=list)


ErrorKind = Literal[
    "configuration", "authentication", "rate_limit", "timeout", "connection", "server",
    "bad_request", "refusal", "truncated", "invalid_output",
]  # fmt: skip


class LLMError(Exception):
    """Any failure to get a usable answer from a model."""

    def __init__(self, kind: ErrorKind, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retryable = retryable


class LLMProvider(Protocol):
    name: str
    model: str

    async def generate(self, request: LLMRequest) -> LLMResponse: ...

    async def generate_structured(
        self, request: LLMRequest, schema: type[T]
    ) -> StructuredResponse[T]: ...
