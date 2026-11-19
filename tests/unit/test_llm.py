"""LLM providers, tested against fake transports. No network, no API key."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import httpx2
import pytest
from pydantic import BaseModel

from decisense.llm.anthropic_provider import DEFAULT_MODEL, AnthropicProvider
from decisense.llm.base import LLMError, LLMRequest
from decisense.llm.factory import FallbackProvider, TracedProvider, build_llm
from decisense.llm.openai_provider import OpenAICompatibleProvider
from tests.conftest import make_settings
from tests.fakes import ScriptedLLM


class Answer(BaseModel):
    verdict: str
    score: int


REQUEST = LLMRequest(
    system="You are terse.", prompt="Judge this.", prompt_name="judge", prompt_version="1"
)


def run(coroutine: Any) -> Any:
    return asyncio.run(coroutine)


# --------------------------------------------------------------------------- Anthropic


class FakeAnthropic:
    """Stands in for `anthropic.AsyncAnthropic`: records calls, returns or raises what it is given."""

    def __init__(self, result: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        messages = SimpleNamespace(parse=self._call, create=self._call)
        self.beta = SimpleNamespace(messages=messages)
        self._result = result

    async def _call(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def message(**overrides: Any) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "parsed_output": Answer(verdict="ok", score=7),
        "stop_reason": "end_turn",
        "stop_details": None,
        "model": DEFAULT_MODEL,
        "usage": SimpleNamespace(input_tokens=120, output_tokens=30),
        "content": [SimpleNamespace(type="text", text="plain answer")],
    }
    return SimpleNamespace(**{**fields, **overrides})


def test_anthropic_structured_request_shape_and_result() -> None:
    client = FakeAnthropic(message())
    provider = AnthropicProvider(client=client)
    result = run(provider.generate_structured(REQUEST, Answer))

    assert result.value == Answer(verdict="ok", score=7)
    assert (result.provider, result.model) == ("anthropic", "claude-opus-5-5")
    assert (result.usage.input_tokens, result.usage.output_tokens) == (120, 30)
    assert result.fallbacks == []

    (call,) = client.calls
    assert call["model"] == "claude-opus-5-5"
    assert call["output_format"] is Answer
    assert call["system"] == "You are terse."
    assert call["messages"] == [{"role": "user", "content": "Judge this."}]
    assert call["output_config"] == {"effort": "medium"}
    assert call["fallbacks"] == "default"
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    # Parameters that current models reject are never sent.
    assert not {"temperature", "top_p", "top_k", "tool_choice", "thinking"} & set(call)


def test_anthropic_text_generation_and_custom_model() -> None:
    client = FakeAnthropic(message(model="claude-sonnet-5-5"))
    provider = AnthropicProvider(client=client, model="claude-sonnet-5-5")
    result = run(provider.generate(REQUEST))
    assert result.text == "plain answer"
    assert result.model == "claude-sonnet-5-5"
    assert "output_format" not in client.calls[0]


def test_anthropic_records_when_a_different_model_answered() -> None:
    provider = AnthropicProvider(client=FakeAnthropic(message(model="claude-opus-4-8")))
    result = run(provider.generate_structured(REQUEST, Answer))
    assert result.model == "claude-opus-4-8"
    assert result.fallbacks == ["claude-opus-5-5 declined the request; claude-opus-4-8 answered."]


@pytest.mark.parametrize(
    ("response", "kind"),
    [
        (message(stop_reason="refusal", stop_details=SimpleNamespace(category="cyber")), "refusal"),
        (message(stop_reason="max_tokens"), "truncated"),
        (message(parsed_output=None), "invalid_output"),
        (message(parsed_output={"verdict": "ok"}), "invalid_output"),
    ],
)
def test_anthropic_unusable_answers_become_typed_errors(
    response: SimpleNamespace, kind: str
) -> None:
    with pytest.raises(LLMError) as excinfo:
        run(AnthropicProvider(client=FakeAnthropic(response)).generate_structured(REQUEST, Answer))
    assert excinfo.value.kind == kind
    assert excinfo.value.retryable is False


def _status_error(cls: type[anthropic.APIStatusError], status: int) -> anthropic.APIStatusError:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx2.Response(status, request=request), body=None)


@pytest.mark.parametrize(
    ("error", "kind", "retryable"),
    [
        (_status_error(anthropic.AuthenticationError, 401), "authentication", False),
        (_status_error(anthropic.PermissionDeniedError, 403), "authentication", False),
        (_status_error(anthropic.NotFoundError, 404), "bad_request", False),
        (_status_error(anthropic.BadRequestError, 400), "bad_request", False),
        (_status_error(anthropic.RateLimitError, 429), "rate_limit", True),
        (_status_error(anthropic.InternalServerError, 500), "server", True),
        (
            anthropic.APIConnectionError(
                request=httpx2.Request("POST", "https://api.anthropic.com")
            ),
            "connection",
            True,
        ),
        (
            anthropic.APITimeoutError(request=httpx2.Request("POST", "https://api.anthropic.com")),
            "timeout",
            True,
        ),
    ],
)
def test_anthropic_sdk_errors_are_mapped(error: Exception, kind: str, retryable: bool) -> None:
    with pytest.raises(LLMError) as excinfo:
        run(AnthropicProvider(client=FakeAnthropic(error)).generate_structured(REQUEST, Answer))
    assert (excinfo.value.kind, excinfo.value.retryable) == (kind, retryable)


# --------------------------------------------------------------------------- OpenAI-compatible


def completion(content: str, finish_reason: str = "stop") -> dict[str, Any]:
    return {
        "model": "vendor-model-2",
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 9},
    }


def openai_provider(handler: Any, **kwargs: Any) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        model="vendor-model", api_key="sk-test", base_url="https://llm.example/v1",
        backoff_seconds=0.0, transport=httpx.MockTransport(handler), **kwargs,
    )  # fmt: skip


def test_openai_structured_request_and_response() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=completion('{"verdict": "ok", "score": 3}'))

    result = run(openai_provider(handler).generate_structured(REQUEST, Answer))
    assert result.value == Answer(verdict="ok", score=3)
    assert (result.provider, result.model) == ("openai", "vendor-model-2")
    assert (result.usage.input_tokens, result.usage.output_tokens) == (50, 9)

    (request,) = seen
    assert str(request.url) == "https://llm.example/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer sk-test"
    body = json.loads(request.content)
    assert body["model"] == "vendor-model"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"]["required"] == ["verdict", "score"]


def test_openai_retries_transient_failures_then_succeeds() -> None:
    attempts = []

    def handler(_: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) < 3:
            return httpx.Response(503)
        return httpx.Response(200, json=completion('{"verdict": "ok", "score": 1}'))

    result = run(openai_provider(handler, max_retries=2).generate_structured(REQUEST, Answer))
    assert result.value.score == 1
    assert len(attempts) == 3


@pytest.mark.parametrize(
    ("response", "kind", "expected_attempts"),
    [
        (httpx.Response(401), "authentication", 1),  # never retried
        (httpx.Response(400), "bad_request", 1),
        (httpx.Response(429), "rate_limit", 3),  # retried, then given up
        (httpx.Response(200, text="not json"), "invalid_output", 1),
        (httpx.Response(200, json=completion("{}", "length")), "truncated", 1),
        (httpx.Response(200, json=completion('{"verdict": 5}')), "invalid_output", 1),
        (httpx.Response(200, json=completion("", "content_filter")), "refusal", 1),
    ],
)
def test_openai_failures_are_typed_and_retried_only_when_transient(
    response: httpx.Response, kind: str, expected_attempts: int
) -> None:
    attempts = []

    def handler(_: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return response

    with pytest.raises(LLMError) as excinfo:
        run(openai_provider(handler, max_retries=2).generate_structured(REQUEST, Answer))
    assert excinfo.value.kind == kind
    assert len(attempts) == expected_attempts


def test_openai_connection_errors_are_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMError) as excinfo:
        run(openai_provider(handler, max_retries=0).generate(REQUEST))
    assert (excinfo.value.kind, excinfo.value.retryable) == ("connection", True)


# --------------------------------------------------------------------------- fallback + factory


def test_fallback_is_used_and_recorded_when_the_primary_fails() -> None:
    primary = ScriptedLLM(
        {"judge": [LLMError("server", "down", retryable=True)]}, model="primary-1"
    )
    secondary = ScriptedLLM({"judge": [Answer(verdict="ok", score=2)]}, model="secondary-1")
    result = run(FallbackProvider(primary, secondary).generate_structured(REQUEST, Answer))
    assert result.value.score == 2
    assert result.model == "secondary-1"
    assert result.fallbacks == [
        "scripted/primary-1 failed (server); scripted/secondary-1 answered."
    ]


def test_fallback_is_not_touched_when_the_primary_answers() -> None:
    primary = ScriptedLLM({"judge": [Answer(verdict="ok", score=9)]}, model="primary-1")
    secondary = ScriptedLLM({}, model="secondary-1")
    result = run(FallbackProvider(primary, secondary).generate_structured(REQUEST, Answer))
    assert (result.model, result.fallbacks) == ("primary-1", [])
    assert secondary.requests == []


def test_fallback_gives_up_gracefully_when_both_fail() -> None:
    primary = ScriptedLLM({"judge": [LLMError("server", "down")]})
    secondary = ScriptedLLM({"judge": [LLMError("rate_limit", "busy", retryable=True)]})
    with pytest.raises(LLMError) as excinfo:
        run(FallbackProvider(primary, secondary).generate_structured(REQUEST, Answer))
    assert excinfo.value.kind == "rate_limit"


def test_factory_builds_what_the_settings_ask_for(tmp_path: Path) -> None:
    assert build_llm(make_settings(tmp_path)) is None

    claude = build_llm(make_settings(tmp_path, llm_provider="anthropic", llm_api_key="sk-ant-test"))
    assert isinstance(claude, TracedProvider)
    assert isinstance(claude._inner, AnthropicProvider)
    assert claude.model == "claude-opus-5-5"  # default when LLM_MODEL is empty

    other = build_llm(
        make_settings(tmp_path, llm_provider="openai", llm_model="vendor-model", llm_api_key="k")
    )
    assert isinstance(other, TracedProvider)
    assert isinstance(other._inner, OpenAICompatibleProvider)

    with pytest.raises(LLMError) as excinfo:
        build_llm(make_settings(tmp_path, llm_provider="openai", llm_api_key="k"))
    assert excinfo.value.kind == "configuration"

    both = build_llm(
        make_settings(
            tmp_path, llm_provider="anthropic", llm_api_key="sk-ant-test",
            llm_fallback_provider="anthropic", llm_fallback_model="claude-sonnet-5-5",
        )
    )  # fmt: skip
    assert isinstance(both, TracedProvider)
    assert isinstance(both._inner, FallbackProvider)
    assert both.model == "claude-opus-5-5"
