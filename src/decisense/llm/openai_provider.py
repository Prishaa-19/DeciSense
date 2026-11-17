"""Any vendor that serves the OpenAI-style `/chat/completions` endpoint.

This provider exists to prove the abstraction: agents are not coupled to one
vendor. It talks plain HTTP, asks for a JSON-schema-constrained answer, and
retries transient failures with exponential backoff. Claude is never called
through this path; it has its own provider built on the Anthropic SDK.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
from pydantic import ValidationError

from decisense.llm.base import (
    LLMError,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    StructuredResponse,
    T,
)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
RETRYABLE_STATUS = {408, 409, 429}


class OpenAICompatibleProvider:
    name = "openai"

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = "",
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not model:
            raise LLMError("configuration", "LLM_MODEL must be set when LLM_PROVIDER=openai.")
        self.model = model
        self._url = (base_url or DEFAULT_BASE_URL).rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._backoff = backoff_seconds
        self._transport = transport

    async def generate(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        body, usage, model = await self._complete(request, response_format=None)
        return LLMResponse(
            text=body, provider=self.name, model=model, usage=usage, duration_ms=_elapsed(started)
        )

    async def generate_structured(
        self, request: LLMRequest, schema: type[T]
    ) -> StructuredResponse[T]:
        started = time.perf_counter()
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
        }
        body, usage, model = await self._complete(request, response_format=response_format)
        try:
            value = schema.model_validate_json(body)
        except ValidationError as exc:
            raise LLMError(
                "invalid_output", "The model's answer did not match the requested schema."
            ) from exc
        return StructuredResponse(
            value=value, provider=self.name, model=model, usage=usage, duration_ms=_elapsed(started)
        )

    async def _complete(
        self, request: LLMRequest, *, response_format: dict[str, Any] | None
    ) -> tuple[str, LLMUsage, str]:
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_tokens,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.prompt},
            ],
        }
        if response_format is not None:
            payload["response_format"] = response_format

        last: LLMError | None = None
        for attempt in range(self._max_retries + 1):
            if attempt:
                await asyncio.sleep(self._backoff * 2 ** (attempt - 1))
            try:
                return await self._post(payload)
            except LLMError as exc:
                last = exc
                if not exc.retryable:
                    raise
        assert last is not None
        raise last

    async def _post(self, payload: dict[str, Any]) -> tuple[str, LLMUsage, str]:
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport
            ) as client:
                response = await client.post(self._url, json=payload, headers=self._headers)
        except httpx.TimeoutException as exc:
            raise LLMError("timeout", "The LLM endpoint timed out.", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise LLMError(
                "connection", "Could not reach the LLM endpoint.", retryable=True
            ) from exc

        status = response.status_code
        if status in (401, 403):
            raise LLMError("authentication", "The LLM credentials were rejected.")
        if status in RETRYABLE_STATUS or status >= 500:
            kind = "rate_limit" if status == 429 else "server"
            raise LLMError(kind, f"The LLM endpoint returned {status}.", retryable=True)  # type: ignore[arg-type]
        if status >= 400:
            raise LLMError("bad_request", f"The LLM endpoint returned {status}.")

        try:
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(
                "invalid_output", "The LLM endpoint returned an unexpected body."
            ) from exc
        if choice.get("finish_reason") == "length":
            raise LLMError("truncated", "The model's answer was cut off by the output limit.")
        if choice.get("finish_reason") == "content_filter" or not content:
            raise LLMError("refusal", "The model declined the request or returned nothing.")
        usage = data.get("usage") or {}
        return (
            str(content),
            LLMUsage(
                input_tokens=int(usage.get("prompt_tokens", 0) or 0),
                output_tokens=int(usage.get("completion_tokens", 0) or 0),
            ),
            str(data.get("model") or self.model),
        )


def _elapsed(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
