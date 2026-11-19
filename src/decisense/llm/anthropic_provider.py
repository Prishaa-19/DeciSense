"""Claude through the official Anthropic SDK.

Notes on the request shape (current Claude models):
- Structured output uses `messages.parse(output_format=Model)`; the response's
  `parsed_output` is a validated instance of the Pydantic model.
- Thinking is adaptive and is not configured here. Depth is set with
  `output_config.effort`, passed explicitly because the default differs by model.
- Sampling parameters (temperature, top_p) are not sent; current models reject them.
- `fallbacks="default"` asks the API to re-run a request that a safety classifier
  declined on a fallback model inside the same call. `response.model` reports which
  model answered, and that is what gets recorded.
- Transient failures (429, 5xx, connection errors) are retried by the SDK itself.
"""

from __future__ import annotations

import time
from typing import Any

from decisense.common.logging import get_logger
from decisense.llm.base import (
    LLMError,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    StructuredResponse,
    T,
)

log = get_logger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        *,
        model: str = "",
        api_key: str = "",
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        client: Any | None = None,
    ) -> None:
        self.model = model or DEFAULT_MODEL
        if client is not None:
            self._client = client
            return
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on the installed extras
            raise LLMError(
                "configuration",
                "LLM_PROVIDER=anthropic needs the Anthropic SDK: uv sync --extra anthropic",
            ) from exc
        options: dict[str, Any] = {"timeout": timeout_seconds, "max_retries": max_retries}
        if api_key:
            options["api_key"] = api_key
        # With no key given, the SDK resolves credentials from the environment or a login profile.
        self._client = anthropic.AsyncAnthropic(**options)

    def _arguments(self, request: LLMRequest) -> dict[str, Any]:
        return {
            "model": self.model,
            "max_tokens": request.max_tokens,
            "system": request.system,
            "messages": [{"role": "user", "content": request.prompt}],
            "output_config": {"effort": request.effort},
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }

    async def generate(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        response = await self._call(self._client.beta.messages.create, self._arguments(request))
        self._check_stop(response)
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if not text:
            raise LLMError("invalid_output", "The model returned no text.")
        return LLMResponse(
            text=text,
            provider=self.name,
            model=response.model,
            usage=_usage(response),
            duration_ms=_elapsed(started),
            fallbacks=self._fallback_notes(response),
        )

    async def generate_structured(
        self, request: LLMRequest, schema: type[T]
    ) -> StructuredResponse[T]:
        started = time.perf_counter()
        arguments = {**self._arguments(request), "output_format": schema}
        response = await self._call(self._client.beta.messages.parse, arguments)
        self._check_stop(response)
        value = getattr(response, "parsed_output", None)
        if not isinstance(value, schema):
            raise LLMError(
                "invalid_output", "The model's answer did not match the requested schema."
            )
        return StructuredResponse(
            value=value,
            provider=self.name,
            model=response.model,
            usage=_usage(response),
            duration_ms=_elapsed(started),
            fallbacks=self._fallback_notes(response),
        )

    def _fallback_notes(self, response: Any) -> list[str]:
        if response.model and response.model != self.model:
            return [f"{self.model} declined the request; {response.model} answered."]
        return []

    @staticmethod
    def _check_stop(response: Any) -> None:
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None)
            raise LLMError(
                "refusal",
                "The model declined the request"
                + (f" (category: {category})." if category else "."),
            )
        if response.stop_reason == "max_tokens":
            raise LLMError("truncated", "The model's answer was cut off by the output limit.")

    @staticmethod
    async def _call(method: Any, arguments: dict[str, Any]) -> Any:
        import anthropic

        try:
            return await method(**arguments)
        except anthropic.AuthenticationError as exc:
            raise LLMError("authentication", "The Anthropic credentials were rejected.") from exc
        except anthropic.PermissionDeniedError as exc:
            raise LLMError("authentication", "The Anthropic credentials lack permission.") from exc
        except anthropic.NotFoundError as exc:
            raise LLMError("bad_request", "The requested model was not found.") from exc
        except anthropic.BadRequestError as exc:
            raise LLMError("bad_request", f"The request was rejected: {exc.message}") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError(
                "rate_limit", "The Anthropic API rate limit was hit.", retryable=True
            ) from exc
        except anthropic.APITimeoutError as exc:
            raise LLMError("timeout", "The Anthropic API timed out.", retryable=True) from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(
                "connection", "Could not reach the Anthropic API.", retryable=True
            ) from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code >= 500:
                raise LLMError(
                    "server", f"The Anthropic API returned {exc.status_code}.", retryable=True
                ) from exc
            raise LLMError("bad_request", f"The Anthropic API returned {exc.status_code}.") from exc
        except anthropic.AnthropicError as exc:
            raise LLMError(
                "configuration", f"Anthropic client error: {type(exc).__name__}."
            ) from exc


def _usage(response: Any) -> LLMUsage:
    usage = getattr(response, "usage", None)
    return LLMUsage(
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
    )


def _elapsed(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
