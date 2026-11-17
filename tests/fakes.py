"""A scripted LLM for tests.

It returns whatever the test queued, including deliberately wrong answers
(invented numbers, unknown tools, causal claims), so the guards around the LLM
can be tested without a network call or an API key.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from decisense.llm.base import (
    LLMError,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    StructuredResponse,
    T,
)

Scripted = BaseModel | Exception | str | Callable[[LLMRequest, type[BaseModel] | None], Any]


class ScriptedLLM:
    """Answers by prompt name. `script` maps a prompt name to a queue of answers.

    An answer may be a Pydantic instance, a string, an exception to raise, or a
    callable `(request, schema) -> answer`. When a queue runs dry the last answer repeats.
    """

    name = "scripted"

    def __init__(
        self, script: dict[str, list[Scripted]] | None = None, model: str = "scripted-1"
    ) -> None:
        self.model = model
        self._script = {name: list(answers) for name, answers in (script or {}).items()}
        self.requests: list[LLMRequest] = []

    def calls(self, prompt_name: str) -> list[LLMRequest]:
        return [r for r in self.requests if r.prompt_name == prompt_name]

    def _next(self, request: LLMRequest, schema: type[BaseModel] | None) -> Any:
        self.requests.append(request)
        queue = self._script.get(request.prompt_name)
        if not queue:
            raise LLMError("invalid_output", f"No scripted answer for '{request.prompt_name}'.")
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(answer) and not isinstance(answer, BaseModel):
            answer = answer(request, schema)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def generate(self, request: LLMRequest) -> LLMResponse:
        answer = self._next(request, None)
        return LLMResponse(
            text=str(answer), provider=self.name, model=self.model,
            usage=LLMUsage(input_tokens=100, output_tokens=20), duration_ms=1.0,
        )  # fmt: skip

    async def generate_structured(
        self, request: LLMRequest, schema: type[T]
    ) -> StructuredResponse[T]:
        answer = self._next(request, schema)
        if not isinstance(answer, schema):
            raise LLMError("invalid_output", "The scripted answer does not match the schema.")
        return StructuredResponse(
            value=answer, provider=self.name, model=self.model,
            usage=LLMUsage(input_tokens=100, output_tokens=20), duration_ms=1.0,
        )  # fmt: skip
