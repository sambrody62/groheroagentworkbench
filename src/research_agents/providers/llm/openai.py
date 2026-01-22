"""OpenAI LLM provider implementation."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Sequence
from typing import cast

import tiktoken
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from research_agents.core.config import get_settings
from research_agents.core.exceptions import LLMError
from research_agents.core.retry import retry_llm

from ..base import LLMMessage, LLMResponse, ModelInfo, is_retryable_api_error

logger = logging.getLogger(__name__)


# =============================================================================
# Model Registry
# =============================================================================

_OPENAI_MODELS: dict[str, ModelInfo] = {
    "gpt-4o": ModelInfo(
        provider="openai",
        model="gpt-4o",
        context_window=128_000,
        max_output_tokens=16_384,
        supports_streaming=True,
        supports_tools=True,
        cost_per_1k_input=0.0025,
        cost_per_1k_output=0.01,
    ),
    "gpt-4o-mini": ModelInfo(
        provider="openai",
        model="gpt-4o-mini",
        context_window=128_000,
        max_output_tokens=16_384,
        supports_streaming=True,
        supports_tools=True,
        cost_per_1k_input=0.00015,
        cost_per_1k_output=0.0006,
    ),
    "gpt-4-turbo": ModelInfo(
        provider="openai",
        model="gpt-4-turbo",
        context_window=128_000,
        max_output_tokens=4_096,
        supports_streaming=True,
        supports_tools=True,
        cost_per_1k_input=0.01,
        cost_per_1k_output=0.03,
    ),
    "gpt-4": ModelInfo(
        provider="openai",
        model="gpt-4",
        context_window=8_192,
        max_output_tokens=4_096,
        supports_streaming=True,
        supports_tools=True,
        cost_per_1k_input=0.03,
        cost_per_1k_output=0.06,
    ),
    "gpt-3.5-turbo": ModelInfo(
        provider="openai",
        model="gpt-3.5-turbo",
        context_window=16_385,
        max_output_tokens=4_096,
        supports_streaming=True,
        supports_tools=True,
        cost_per_1k_input=0.0005,
        cost_per_1k_output=0.0015,
    ),
}


def get_available_models() -> list[str]:
    """Return list of available OpenAI model names."""
    return list(_OPENAI_MODELS.keys())


# =============================================================================
# Provider Implementation
# =============================================================================


class OpenAILLMProvider:
    """
    OpenAI ChatCompletion provider.

    Implements the LLMProvider protocol for OpenAI's chat models.

    Example:
        provider = OpenAILLMProvider("gpt-4o")
        response = await provider.generate([
            LLMMessage(role="user", content="Hello!")
        ])
        print(response.content)
    """

    def __init__(self, model: str = "gpt-4o", *, api_key: str | None = None) -> None:
        """
        Initialize OpenAI provider.

        Args:
            model: Model identifier (e.g., "gpt-4o", "gpt-4o-mini")
            api_key: Optional API key override (uses settings if not provided)

        Raises:
            ValueError: If model is not recognized
            LLMError: If API key is not configured
        """
        if model not in _OPENAI_MODELS:
            raise ValueError(f"Unknown OpenAI model: {model}. Available: {list(_OPENAI_MODELS)}")

        self._model = model
        self._info = _OPENAI_MODELS[model]

        key = api_key or get_settings().get_openai_key()
        if not key:
            raise LLMError(
                "OpenAI API key not configured",
                provider="openai",
                model=model,
                is_retryable=False,
            )

        self._client = AsyncOpenAI(api_key=key)

        # Use cl100k_base for GPT-4 models, handle edge cases
        try:
            self._tokenizer = tiktoken.encoding_for_model(model)
        except KeyError:
            # Fallback to cl100k_base for newer models
            self._tokenizer = tiktoken.get_encoding("cl100k_base")

        logger.debug(f"Initialized OpenAI provider with model: {model}")

    @property
    def model_info(self) -> ModelInfo:
        """Return model metadata."""
        return self._info

    @retry_llm
    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        """
        Generate a completion for the given messages.

        Args:
            messages: Conversation history as a sequence of LLMMessage
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            stop: Optional stop sequences

        Returns:
            LLMResponse with content and usage metadata

        Raises:
            LLMError: On API errors
        """
        start = time.perf_counter()

        try:
            # Cast messages to proper type for OpenAI API
            api_messages = cast(
                list[ChatCompletionMessageParam],
                [{"role": m.role, "content": m.content} for m in messages],
            )
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=api_messages,
                temperature=temperature,
                max_tokens=max_tokens or self._info.max_output_tokens,
                stop=stop,
            )
        except Exception as e:
            raise LLMError(
                f"OpenAI API error: {e}",
                provider="openai",
                model=self._model,
                is_retryable=is_retryable_api_error(e),
                details={"error_type": type(e).__name__},
            ) from e

        latency_ms = (time.perf_counter() - start) * 1000
        choice = response.choices[0]
        usage = response.usage

        return LLMResponse(
            content=choice.message.content or "",
            model=response.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason or "stop",
            latency_ms=latency_ms,
        )

    async def generate_stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
    ) -> AsyncIterator[str]:
        """
        Stream completion tokens.

        Args:
            messages: Conversation history
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stop: Optional stop sequences

        Yields:
            String chunks as they are generated

        Raises:
            LLMError: On API errors
        """
        try:
            api_messages = cast(
                list[ChatCompletionMessageParam],
                [{"role": m.role, "content": m.content} for m in messages],
            )
            stream = await self._client.chat.completions.create(
                model=self._model,
                messages=api_messages,
                temperature=temperature,
                max_tokens=max_tokens or self._info.max_output_tokens,
                stop=stop,
                stream=True,
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            raise LLMError(
                f"OpenAI streaming error: {e}",
                provider="openai",
                model=self._model,
                is_retryable=is_retryable_api_error(e),
            ) from e

    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text for this model.

        Args:
            text: Text to tokenize

        Returns:
            Number of tokens
        """
        return len(self._tokenizer.encode(text))
