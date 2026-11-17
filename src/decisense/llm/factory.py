"""Build the configured provider, with an optional fallback behind it."""

from __future__ import annotations

from dataclasses import replace

from decisense.common.config import Settings
from decisense.common.logging import get_logger
from decisense.llm.anthropic_provider import AnthropicProvider
from decisense.llm.base import LLMError, LLMProvider, LLMRequest, LLMResponse, StructuredResponse, T
from decisense.llm.openai_provider import OpenAICompatibleProvider

log = get_logger(__name__)


class FallbackProvider:
    """Primary model first; if it fails for any reason, the secondary.

    The switch is never silent: the response lists it in `fallbacks`, and `model`
    names the model that actually answered, which is what the analysis records.
    """

    def __init__(self, primary: LLMProvider, secondary: LLMProvider) -> None:
        self._primary = primary
        self._secondary = secondary
        self.name = primary.name
        self.model = primary.model

    def _note(self, error: LLMError) -> str:
        return (
            f"{self._primary.name}/{self._primary.model} failed ({error.kind}); "
            f"{self._secondary.name}/{self._secondary.model} answered."
        )

    async def generate(self, request: LLMRequest) -> LLMResponse:
        try:
            return await self._primary.generate(request)
        except LLMError as error:
            log.warning("llm_fallback", prompt=request.prompt_name, reason=error.kind)
            response = await self._secondary.generate(request)
            return replace(response, fallbacks=[self._note(error), *response.fallbacks])

    async def generate_structured(
        self, request: LLMRequest, schema: type[T]
    ) -> StructuredResponse[T]:
        try:
            return await self._primary.generate_structured(request, schema)
        except LLMError as error:
            log.warning("llm_fallback", prompt=request.prompt_name, reason=error.kind)
            response = await self._secondary.generate_structured(request, schema)
            return replace(response, fallbacks=[self._note(error), *response.fallbacks])


def _single(provider: str, model: str, settings: Settings) -> LLMProvider:
    key = settings.llm_api_key.get_secret_value()
    if provider == "anthropic":
        return AnthropicProvider(
            model=model,
            api_key=key,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    return OpenAICompatibleProvider(
        model=model,
        api_key=key,
        base_url=settings.llm_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


def build_llm(settings: Settings) -> LLMProvider | None:
    """The provider agents should use, or None to run the rule-based baseline."""
    if settings.llm_provider == "none":
        return None
    primary = _single(settings.llm_provider, settings.llm_model, settings)
    if settings.llm_fallback_provider == "none":
        return primary
    secondary = _single(settings.llm_fallback_provider, settings.llm_fallback_model, settings)
    return FallbackProvider(primary, secondary)
