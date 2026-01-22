"""Tests for LLM provider implementations."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from research_agents.core.exceptions import LLMError
from research_agents.providers import (
    AnthropicLLMProvider,
    LLMMessage,
    LLMResponse,
    ModelInfo,
    OpenAILLMProvider,
)
from research_agents.providers.llm.anthropic import (
    _ANTHROPIC_MODELS,
    _resolve_model,
)
from research_agents.providers.llm.anthropic import (
    get_available_models as get_anthropic_models,
)
from research_agents.providers.llm.openai import (
    _OPENAI_MODELS,
)
from research_agents.providers.llm.openai import (
    get_available_models as get_openai_models,
)

# =============================================================================
# OpenAI Provider Tests
# =============================================================================


class TestOpenAILLMProvider:
    """Tests for OpenAILLMProvider."""

    @patch("research_agents.providers.llm.openai.get_settings")
    @patch("research_agents.providers.llm.openai.AsyncOpenAI")
    def test_init_with_valid_model(self, mock_client: MagicMock, mock_settings: MagicMock) -> None:
        """Provider initializes with valid model."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test-key"

        provider = OpenAILLMProvider("gpt-4o")

        assert provider.model_info.model == "gpt-4o"
        assert provider.model_info.provider == "openai"
        mock_client.assert_called_once_with(api_key="sk-test-key")

    @patch("research_agents.providers.llm.openai.get_settings")
    def test_init_with_invalid_model(self, mock_settings: MagicMock) -> None:
        """Provider raises ValueError for unknown model."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test-key"

        with pytest.raises(ValueError, match="Unknown OpenAI model"):
            OpenAILLMProvider("gpt-99-turbo")

    @patch("research_agents.providers.llm.openai.get_settings")
    def test_init_without_api_key(self, mock_settings: MagicMock) -> None:
        """Provider raises LLMError when API key is missing."""
        mock_settings.return_value.get_openai_key.return_value = None

        with pytest.raises(LLMError, match="API key not configured"):
            OpenAILLMProvider("gpt-4o")

    @patch("research_agents.providers.llm.openai.get_settings")
    @patch("research_agents.providers.llm.openai.AsyncOpenAI")
    def test_init_with_explicit_api_key(
        self, mock_client: MagicMock, mock_settings: MagicMock
    ) -> None:
        """Provider uses explicit API key over settings."""
        mock_settings.return_value.get_openai_key.return_value = "settings-key"

        OpenAILLMProvider("gpt-4o", api_key="explicit-key")

        mock_client.assert_called_once_with(api_key="explicit-key")

    @patch("research_agents.providers.llm.openai.get_settings")
    @patch("research_agents.providers.llm.openai.AsyncOpenAI")
    def test_model_info_property(self, mock_client: MagicMock, mock_settings: MagicMock) -> None:
        """model_info returns correct metadata."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test"

        provider = OpenAILLMProvider("gpt-4o-mini")
        info = provider.model_info

        assert isinstance(info, ModelInfo)
        assert info.model == "gpt-4o-mini"
        assert info.provider == "openai"
        assert info.context_window == 128_000
        assert info.supports_streaming is True

    @patch("research_agents.providers.llm.openai.get_settings")
    @patch("research_agents.providers.llm.openai.AsyncOpenAI")
    def test_count_tokens(self, mock_client: MagicMock, mock_settings: MagicMock) -> None:
        """count_tokens returns token count."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test"

        provider = OpenAILLMProvider("gpt-4o")
        count = provider.count_tokens("Hello, world!")

        assert isinstance(count, int)
        assert count > 0

    @pytest.mark.asyncio
    @patch("research_agents.providers.llm.openai.get_settings")
    @patch("research_agents.providers.llm.openai.AsyncOpenAI")
    async def test_generate_success(
        self, mock_client_class: MagicMock, mock_settings: MagicMock
    ) -> None:
        """generate returns LLMResponse on success."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test"

        # Mock the response
        mock_response = MagicMock()
        mock_response.model = "gpt-4o"
        mock_response.choices = [
            MagicMock(
                message=MagicMock(content="Hello!"),
                finish_reason="stop",
            )
        ]
        mock_response.usage = MagicMock(prompt_tokens=10, completion_tokens=5)

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_client_class.return_value = mock_client

        provider = OpenAILLMProvider("gpt-4o")
        messages = [LLMMessage(role="user", content="Hi")]

        response = await provider.generate(messages)

        assert isinstance(response, LLMResponse)
        assert response.content == "Hello!"
        assert response.model == "gpt-4o"
        assert response.input_tokens == 10
        assert response.output_tokens == 5
        assert response.finish_reason == "stop"

    @pytest.mark.asyncio
    @patch("research_agents.providers.llm.openai.get_settings")
    @patch("research_agents.providers.llm.openai.AsyncOpenAI")
    async def test_generate_stream_success(
        self, mock_client_class: MagicMock, mock_settings: MagicMock
    ) -> None:
        """generate_stream yields chunks."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test"

        # Create async generator for stream
        async def mock_stream() -> AsyncIterator[Any]:
            chunks = [
                MagicMock(choices=[MagicMock(delta=MagicMock(content="Hello"))]),
                MagicMock(choices=[MagicMock(delta=MagicMock(content=" "))]),
                MagicMock(choices=[MagicMock(delta=MagicMock(content="World"))]),
            ]
            for chunk in chunks:
                yield chunk

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_stream())
        mock_client_class.return_value = mock_client

        provider = OpenAILLMProvider("gpt-4o")
        messages = [LLMMessage(role="user", content="Hi")]

        chunks = []
        async for chunk in provider.generate_stream(messages):
            chunks.append(chunk)

        assert "".join(chunks) == "Hello World"


class TestOpenAIModels:
    """Tests for OpenAI model registry."""

    def test_available_models_not_empty(self) -> None:
        """get_available_models returns non-empty list."""
        models = get_openai_models()
        assert len(models) > 0
        assert "gpt-4o" in models
        assert "gpt-4o-mini" in models

    def test_model_info_has_required_fields(self) -> None:
        """All registered models have required fields."""
        for model_name, info in _OPENAI_MODELS.items():
            assert info.provider == "openai"
            assert info.model == model_name
            assert info.context_window > 0
            assert info.max_output_tokens is None or info.max_output_tokens > 0


# =============================================================================
# Anthropic Provider Tests
# =============================================================================


class TestAnthropicLLMProvider:
    """Tests for AnthropicLLMProvider."""

    @patch("research_agents.providers.llm.anthropic.get_settings")
    @patch("research_agents.providers.llm.anthropic.AsyncAnthropic")
    def test_init_with_valid_model(self, mock_client: MagicMock, mock_settings: MagicMock) -> None:
        """Provider initializes with valid model."""
        mock_settings.return_value.get_anthropic_key.return_value = "sk-ant-test"

        provider = AnthropicLLMProvider("claude-3-5-sonnet-20241022")

        assert provider.model_info.model == "claude-3-5-sonnet-20241022"
        assert provider.model_info.provider == "anthropic"

    @patch("research_agents.providers.llm.anthropic.get_settings")
    @patch("research_agents.providers.llm.anthropic.AsyncAnthropic")
    def test_init_with_alias(self, mock_client: MagicMock, mock_settings: MagicMock) -> None:
        """Provider resolves model aliases."""
        mock_settings.return_value.get_anthropic_key.return_value = "sk-ant-test"

        provider = AnthropicLLMProvider("claude-3.5-sonnet")

        assert provider.model_info.model == "claude-3-5-sonnet-20241022"

    @patch("research_agents.providers.llm.anthropic.get_settings")
    def test_init_with_invalid_model(self, mock_settings: MagicMock) -> None:
        """Provider raises ValueError for unknown model."""
        mock_settings.return_value.get_anthropic_key.return_value = "sk-ant-test"

        with pytest.raises(ValueError, match="Unknown Anthropic model"):
            AnthropicLLMProvider("claude-99")

    @patch("research_agents.providers.llm.anthropic.get_settings")
    def test_init_without_api_key(self, mock_settings: MagicMock) -> None:
        """Provider raises LLMError when API key is missing."""
        mock_settings.return_value.get_anthropic_key.return_value = None

        with pytest.raises(LLMError, match="API key not configured"):
            AnthropicLLMProvider("claude-3.5-sonnet")

    @patch("research_agents.providers.llm.anthropic.get_settings")
    @patch("research_agents.providers.llm.anthropic.AsyncAnthropic")
    def test_count_tokens_estimation(
        self, mock_client: MagicMock, mock_settings: MagicMock
    ) -> None:
        """count_tokens returns character-based estimate."""
        mock_settings.return_value.get_anthropic_key.return_value = "sk-ant-test"

        provider = AnthropicLLMProvider("claude-3.5-sonnet")

        # ~4 chars per token
        count = provider.count_tokens("Hello, world!")  # 13 chars
        assert count >= 1
        assert count <= 13  # At most 1 token per char

    @pytest.mark.asyncio
    @patch("research_agents.providers.llm.anthropic.get_settings")
    @patch("research_agents.providers.llm.anthropic.AsyncAnthropic")
    async def test_generate_success(
        self, mock_client_class: MagicMock, mock_settings: MagicMock
    ) -> None:
        """generate returns LLMResponse on success."""
        mock_settings.return_value.get_anthropic_key.return_value = "sk-ant-test"

        # Mock the response
        mock_response = MagicMock()
        mock_response.model = "claude-3-5-sonnet-20241022"
        mock_response.content = [MagicMock(type="text", text="Hello!")]
        mock_response.usage = MagicMock(input_tokens=10, output_tokens=5)
        mock_response.stop_reason = "end_turn"

        mock_client = MagicMock()
        mock_client.messages.create = AsyncMock(return_value=mock_response)
        mock_client_class.return_value = mock_client

        provider = AnthropicLLMProvider("claude-3.5-sonnet")
        messages = [LLMMessage(role="user", content="Hi")]

        response = await provider.generate(messages)

        assert isinstance(response, LLMResponse)
        assert response.content == "Hello!"
        assert response.input_tokens == 10
        assert response.output_tokens == 5

    @pytest.mark.asyncio
    @patch("research_agents.providers.llm.anthropic.get_settings")
    @patch("research_agents.providers.llm.anthropic.AsyncAnthropic")
    async def test_generate_with_system_message(
        self, mock_client_class: MagicMock, mock_settings: MagicMock
    ) -> None:
        """generate extracts system message correctly."""
        mock_settings.return_value.get_anthropic_key.return_value = "sk-ant-test"

        mock_response = MagicMock()
        mock_response.model = "claude-3-5-sonnet-20241022"
        mock_response.content = [MagicMock(type="text", text="Response")]
        mock_response.usage = MagicMock(input_tokens=20, output_tokens=5)
        mock_response.stop_reason = "end_turn"

        mock_client = MagicMock()
        mock_client.messages.create = AsyncMock(return_value=mock_response)
        mock_client_class.return_value = mock_client

        provider = AnthropicLLMProvider("claude-3.5-sonnet")
        messages = [
            LLMMessage(role="system", content="You are helpful."),
            LLMMessage(role="user", content="Hi"),
        ]

        await provider.generate(messages)

        # Verify system was passed separately
        call_kwargs = mock_client.messages.create.call_args[1]
        assert call_kwargs.get("system") == "You are helpful."
        assert len(call_kwargs["messages"]) == 1  # Only user message


class TestAnthropicModels:
    """Tests for Anthropic model registry."""

    def test_available_models_includes_aliases(self) -> None:
        """get_available_models includes aliases."""
        models = get_anthropic_models()
        assert "claude-3.5-sonnet" in models
        assert "claude-3-5-sonnet-20241022" in models

    def test_resolve_model_alias(self) -> None:
        """_resolve_model converts aliases to full names."""
        assert _resolve_model("claude-3.5-sonnet") == "claude-3-5-sonnet-20241022"
        assert _resolve_model("claude-3-haiku") == "claude-3-haiku-20240307"

    def test_resolve_model_passthrough(self) -> None:
        """_resolve_model passes through full names."""
        full_name = "claude-3-5-sonnet-20241022"
        assert _resolve_model(full_name) == full_name

    def test_model_info_has_required_fields(self) -> None:
        """All registered models have required fields."""
        for model_name, info in _ANTHROPIC_MODELS.items():
            assert info.provider == "anthropic"
            assert info.model == model_name
            assert info.context_window > 0
