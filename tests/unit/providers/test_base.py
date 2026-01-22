"""Tests for provider base types and protocols."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

import pytest

from research_agents.providers import (
    EmbeddingModelInfo,
    EmbeddingProvider,
    EmbeddingResponse,
    LLMMessage,
    LLMProvider,
    LLMResponse,
    ModelInfo,
    is_retryable_api_error,
)

# =============================================================================
# Test Data Types
# =============================================================================


class TestModelInfo:
    """Tests for ModelInfo dataclass."""

    def test_creation_with_required_fields(self) -> None:
        """ModelInfo can be created with required fields only."""
        info = ModelInfo(provider="openai", model="gpt-4o", context_window=128_000)

        assert info.provider == "openai"
        assert info.model == "gpt-4o"
        assert info.context_window == 128_000
        assert info.max_output_tokens is None
        assert info.supports_streaming is True
        assert info.supports_tools is False

    def test_creation_with_all_fields(self) -> None:
        """ModelInfo can be created with all fields."""
        info = ModelInfo(
            provider="anthropic",
            model="claude-3-opus",
            context_window=200_000,
            max_output_tokens=4096,
            supports_streaming=True,
            supports_tools=True,
            cost_per_1k_input=0.015,
            cost_per_1k_output=0.075,
        )

        assert info.provider == "anthropic"
        assert info.max_output_tokens == 4096
        assert info.supports_tools is True
        assert info.cost_per_1k_input == 0.015

    def test_immutability(self) -> None:
        """ModelInfo is immutable (frozen)."""
        info = ModelInfo(provider="openai", model="gpt-4o", context_window=128_000)

        with pytest.raises(AttributeError):
            info.provider = "anthropic"  # type: ignore[misc]


class TestEmbeddingModelInfo:
    """Tests for EmbeddingModelInfo dataclass."""

    def test_creation_with_required_fields(self) -> None:
        """EmbeddingModelInfo can be created with required fields."""
        info = EmbeddingModelInfo(
            provider="openai",
            model="text-embedding-3-small",
            dimensions=1536,
            max_tokens=8191,
        )

        assert info.provider == "openai"
        assert info.dimensions == 1536
        assert info.max_tokens == 8191
        assert info.supports_batching is True

    def test_immutability(self) -> None:
        """EmbeddingModelInfo is immutable (frozen)."""
        info = EmbeddingModelInfo(
            provider="openai",
            model="text-embedding-3-small",
            dimensions=1536,
            max_tokens=8191,
        )

        with pytest.raises(AttributeError):
            info.dimensions = 768  # type: ignore[misc]


class TestLLMMessage:
    """Tests for LLMMessage dataclass."""

    def test_creation(self) -> None:
        """LLMMessage can be created."""
        msg = LLMMessage(role="user", content="Hello, world!")

        assert msg.role == "user"
        assert msg.content == "Hello, world!"

    def test_immutability(self) -> None:
        """LLMMessage is immutable (frozen)."""
        msg = LLMMessage(role="user", content="Hello")

        with pytest.raises(AttributeError):
            msg.content = "Goodbye"  # type: ignore[misc]


class TestLLMResponse:
    """Tests for LLMResponse dataclass."""

    def test_creation(self) -> None:
        """LLMResponse can be created with all fields."""
        response = LLMResponse(
            content="Hello!",
            model="gpt-4o",
            input_tokens=10,
            output_tokens=5,
            finish_reason="stop",
            latency_ms=150.5,
        )

        assert response.content == "Hello!"
        assert response.model == "gpt-4o"
        assert response.input_tokens == 10
        assert response.output_tokens == 5
        assert response.finish_reason == "stop"
        assert response.latency_ms == 150.5


class TestEmbeddingResponse:
    """Tests for EmbeddingResponse dataclass."""

    def test_creation(self) -> None:
        """EmbeddingResponse can be created with embeddings."""
        embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        response = EmbeddingResponse(
            embeddings=embeddings,
            model="text-embedding-3-small",
            total_tokens=20,
            latency_ms=50.0,
        )

        assert response.embeddings == embeddings
        assert len(response.embeddings) == 2
        assert response.total_tokens == 20


# =============================================================================
# Test Protocol Compliance
# =============================================================================


class MockLLMProvider:
    """Mock LLM provider for protocol testing."""

    def __init__(self, model: str = "mock-model") -> None:
        self._model = model
        self._info = ModelInfo(provider="mock", model=model, context_window=4096)

    @property
    def model_info(self) -> ModelInfo:
        return self._info

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            content="mock response",
            model=self._model,
            input_tokens=10,
            output_tokens=5,
            finish_reason="stop",
            latency_ms=10.0,
        )

    async def generate_stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
    ) -> AsyncIterator[str]:
        for chunk in ["mock", " ", "response"]:
            yield chunk

    def count_tokens(self, text: str) -> int:
        return len(text.split())


class MockEmbeddingProvider:
    """Mock embedding provider for protocol testing."""

    def __init__(self, model: str = "mock-embed") -> None:
        self._model = model
        self._info = EmbeddingModelInfo(
            provider="mock",
            model=model,
            dimensions=768,
            max_tokens=512,
        )

    @property
    def model_info(self) -> EmbeddingModelInfo:
        return self._info

    @property
    def dimensions(self) -> int:
        return self._info.dimensions

    async def embed(self, text: str) -> list[float]:
        return [0.1] * self.dimensions

    async def embed_batch(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 100,
    ) -> EmbeddingResponse:
        return EmbeddingResponse(
            embeddings=[[0.1] * self.dimensions for _ in texts],
            model=self._model,
            total_tokens=len(texts) * 10,
            latency_ms=5.0 * len(texts),
        )


class TestLLMProviderProtocol:
    """Tests for LLMProvider protocol compliance."""

    def test_mock_implements_protocol(self) -> None:
        """MockLLMProvider implements the LLMProvider protocol."""
        provider = MockLLMProvider()
        assert isinstance(provider, LLMProvider)

    def test_model_info_property(self) -> None:
        """Provider exposes model_info property."""
        provider = MockLLMProvider("test-model")
        info = provider.model_info

        assert info.provider == "mock"
        assert info.model == "test-model"

    @pytest.mark.asyncio
    async def test_generate(self) -> None:
        """Provider can generate completions."""
        provider = MockLLMProvider()
        messages = [LLMMessage(role="user", content="Hello")]

        response = await provider.generate(messages)

        assert response.content == "mock response"
        assert response.finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_generate_stream(self) -> None:
        """Provider can stream completions."""
        provider = MockLLMProvider()
        messages = [LLMMessage(role="user", content="Hello")]

        chunks = []
        async for chunk in provider.generate_stream(messages):
            chunks.append(chunk)

        assert "".join(chunks) == "mock response"

    def test_count_tokens(self) -> None:
        """Provider can count tokens."""
        provider = MockLLMProvider()
        count = provider.count_tokens("hello world")
        assert count == 2


class TestEmbeddingProviderProtocol:
    """Tests for EmbeddingProvider protocol compliance."""

    def test_mock_implements_protocol(self) -> None:
        """MockEmbeddingProvider implements the EmbeddingProvider protocol."""
        provider = MockEmbeddingProvider()
        assert isinstance(provider, EmbeddingProvider)

    def test_dimensions_property(self) -> None:
        """Provider exposes dimensions property."""
        provider = MockEmbeddingProvider()
        assert provider.dimensions == 768

    @pytest.mark.asyncio
    async def test_embed(self) -> None:
        """Provider can embed single text."""
        provider = MockEmbeddingProvider()
        embedding = await provider.embed("test text")

        assert len(embedding) == 768
        assert all(isinstance(x, float) for x in embedding)

    @pytest.mark.asyncio
    async def test_embed_batch(self) -> None:
        """Provider can embed batch of texts."""
        provider = MockEmbeddingProvider()
        texts = ["text one", "text two", "text three"]

        response = await provider.embed_batch(texts)

        assert len(response.embeddings) == 3
        assert all(len(e) == 768 for e in response.embeddings)


# =============================================================================
# Test Utility Functions
# =============================================================================


class TestIsRetryableApiError:
    """Tests for is_retryable_api_error utility."""

    @pytest.mark.parametrize(
        "error_msg",
        [
            "Rate limit exceeded",
            "Connection timeout",
            "502 Bad Gateway",
            "503 Service Unavailable",
            "Server temporarily unavailable",
            "API overloaded",
        ],
    )
    def test_retryable_errors(self, error_msg: str) -> None:
        """Known retryable errors are detected."""
        error = Exception(error_msg)
        assert is_retryable_api_error(error) is True

    @pytest.mark.parametrize(
        "error_msg",
        [
            "Invalid API key",
            "Authentication failed",
            "Model not found",
            "Invalid request format",
        ],
    )
    def test_non_retryable_errors(self, error_msg: str) -> None:
        """Non-retryable errors are detected."""
        error = Exception(error_msg)
        assert is_retryable_api_error(error) is False
