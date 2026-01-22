"""Anthropic LLM provider implementation."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Sequence
from typing import cast

from anthropic import AsyncAnthropic
from anthropic.types import MessageParam

from research_agents.core.config import get_settings
from research_agents.core.exceptions import LLMError
from research_agents.core.retry import retry_llm

from ..base import LLMMessage, LLMResponse, ModelInfo, is_retryable_api_error

logger = logging.getLogger(__name__)


# =============================================================================
# Model Registry
# =============================================================================

_ANTHROPIC_MODELS: dict[str, ModelInfo] = {
    "claude-3-5-sonnet-20241022": ModelInfo(
        provider="anthropic",
        model="claude-3-5-sonnet-20241022",
        context_window=200_000,
        max_output_tokens=8_192,
        supports_streaming=True,
        supports_tools=True,
        cost_per_1k_input=0.003,
        cost_per_1k_output=0.015,
    ),
    "claude-3-5-haiku-20241022": ModelInfo(
        provider="anthropic",
        model="claude-3-5-haiku-20241022",
        context_window=200_000,
        max_output_tokens=8_192,
        supports_streaming=True,
        supports_tools=True,
        cost_per_1k_input=0.001,
        cost_per_1k_output=0.005,
    ),
    "claude-3-opus-20240229": ModelInfo(
        provider="anthropic",
        model="claude-3-opus-20240229",
        context_window=200_000,
        max_output_tokens=4_096,
        supports_streaming=True,
        supports_tools=True,
        cost_per_1k_input=0.015,
        cost_per_1k_output=0.075,
    ),
    "claude-3-sonnet-20240229": ModelInfo(
        provider="anthropic",
        model="claude-3-sonnet-20240229",
        context_window=200_000,
        max_output_tokens=4_096,
        supports_streaming=True,
        supports_tools=True,
        cost_per_1k_input=0.003,
        cost_per_1k_output=0.015,
    ),
    "claude-3-haiku-20240307": ModelInfo(
        provider="anthropic",
        model="claude-3-haiku-20240307",
        context_window=200_000,
        max_output_tokens=4_096,
        supports_streaming=True,
        supports_tools=True,
        cost_per_1k_input=0.00025,
        cost_per_1k_output=0.00125,
    ),
}

# Aliases for convenience
_MODEL_ALIASES: dict[str, str] = {
    "claude-3.5-sonnet": "claude-3-5-sonnet-20241022",
    "claude-3.5-haiku": "claude-3-5-haiku-20241022",
    "claude-3-opus": "claude-3-opus-20240229",
    "claude-3-sonnet": "claude-3-sonnet-20240229",
    "claude-3-haiku": "claude-3-haiku-20240307",
}


def get_available_models() -> list[str]:
    """Return list of available Anthropic model names (including aliases)."""
    return list(_ANTHROPIC_MODELS.keys()) + list(_MODEL_ALIASES.keys())


def _resolve_model(model: str) -> str:
    """Resolve model alias to full model name."""
    return _MODEL_ALIASES.get(model, model)


# =============================================================================
# Provider Implementation
# =============================================================================


class AnthropicLLMProvider:
    """
    Anthropic Messages API provider.

    Implements the LLMProvider protocol for Anthropic's Claude models.

    Example:
        provider = AnthropicLLMProvider("claude-3.5-sonnet")
        response = await provider.generate([
            LLMMessage(role="user", content="Hello!")
        ])
        print(response.content)
    """

    def __init__(
        self, model: str = "claude-3-5-sonnet-20241022", *, api_key: str | None = None
    ) -> None:
        """
        Initialize Anthropic provider.

        Args:
            model: Model identifier or alias (e.g., "claude-3.5-sonnet")
            api_key: Optional API key override (uses settings if not provided)

        Raises:
            ValueError: If model is not recognized
            LLMError: If API key is not configured
        """
        resolved_model = _resolve_model(model)

        if resolved_model not in _ANTHROPIC_MODELS:
            raise ValueError(
                f"Unknown Anthropic model: {model}. Available: {get_available_models()}"
            )

        self._model = resolved_model
        self._info = _ANTHROPIC_MODELS[resolved_model]

        key = api_key or get_settings().get_anthropic_key()
        if not key:
            raise LLMError(
                "Anthropic API key not configured",
                provider="anthropic",
                model=resolved_model,
                is_retryable=False,
            )

        self._client = AsyncAnthropic(api_key=key)
        logger.debug(f"Initialized Anthropic provider with model: {resolved_model}")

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
            temperature: Sampling temperature (0.0-1.0 for Anthropic)
            max_tokens: Maximum tokens to generate
            stop: Optional stop sequences

        Returns:
            LLMResponse with content and usage metadata

        Raises:
            LLMError: On API errors
        """
        start = time.perf_counter()

        # Extract system message if present
        system_content: str | None = None
        user_messages: list[MessageParam] = []

        for msg in messages:
            if msg.role == "system":
                system_content = msg.content
            else:
                user_messages.append(cast(MessageParam, {"role": msg.role, "content": msg.content}))

        # Ensure we have at least one user message
        if not user_messages:
            user_messages = [cast(MessageParam, {"role": "user", "content": ""})]

        try:
            response = await self._client.messages.create(
                model=self._model,
                messages=user_messages,
                max_tokens=max_tokens or self._info.max_output_tokens or 4096,
                temperature=min(temperature, 1.0),  # Anthropic max is 1.0
                system=system_content if system_content else "",
                stop_sequences=stop if stop else [],
            )

        except Exception as e:
            raise LLMError(
                f"Anthropic API error: {e}",
                provider="anthropic",
                model=self._model,
                is_retryable=is_retryable_api_error(e),
                details={"error_type": type(e).__name__},
            ) from e

        latency_ms = (time.perf_counter() - start) * 1000

        # Extract text content from response
        content = ""
        for block in response.content:
            if block.type == "text":
                content += block.text

        return LLMResponse(
            content=content,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            finish_reason=response.stop_reason or "stop",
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
        # Extract system message if present
        system_content: str | None = None
        user_messages: list[MessageParam] = []

        for msg in messages:
            if msg.role == "system":
                system_content = msg.content
            else:
                user_messages.append(cast(MessageParam, {"role": msg.role, "content": msg.content}))

        if not user_messages:
            user_messages = [cast(MessageParam, {"role": "user", "content": ""})]

        try:
            async with self._client.messages.stream(
                model=self._model,
                messages=user_messages,
                max_tokens=max_tokens or self._info.max_output_tokens or 4096,
                temperature=min(temperature, 1.0),
                system=system_content if system_content else "",
                stop_sequences=stop if stop else [],
            ) as stream:
                async for text in stream.text_stream:
                    yield text

        except Exception as e:
            raise LLMError(
                f"Anthropic streaming error: {e}",
                provider="anthropic",
                model=self._model,
                is_retryable=is_retryable_api_error(e),
            ) from e

    def count_tokens(self, text: str) -> int:
        """
        Estimate token count for text.

        Note: Anthropic doesn't provide a public tokenizer, so we use a
        character-based estimate (~4 chars per token for English text).

        Args:
            text: Text to estimate tokens for

        Returns:
            Estimated token count
        """
        # Anthropic's tokenizer is not publicly available
        # Use approximate character-based estimation (~4 chars/token)
        return max(1, len(text) // 4)
