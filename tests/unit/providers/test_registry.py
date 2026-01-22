"""Tests for ProviderRegistry."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from unittest.mock import MagicMock, patch

import pytest

from research_agents.providers import (
    LLMMessage,
    LLMResponse,
    ModelInfo,
    ProviderRegistry,
    register_default_providers,
)

# =============================================================================
# Mock Provider for Testing
# =============================================================================


class MockLLMProvider:
    """Mock LLM provider for testing."""

    def __init__(self, model: str) -> None:
        self._model = model
        self._info = ModelInfo(
            provider="mock",
            model=model,
            context_window=4096,
        )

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
            latency_ms=1.0,
        )

    async def generate_stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
    ) -> AsyncIterator[str]:
        yield "mock"

    def count_tokens(self, text: str) -> int:
        return len(text.split())


# =============================================================================
# Registry Tests
# =============================================================================


class TestProviderRegistrySingleton:
    """Tests for singleton behavior."""

    def setup_method(self) -> None:
        """Reset registry before each test."""
        ProviderRegistry.reset()

    def test_get_instance_returns_same_instance(self) -> None:
        """get_instance returns the same instance."""
        instance1 = ProviderRegistry.get_instance()
        instance2 = ProviderRegistry.get_instance()

        assert instance1 is instance2

    def test_direct_init_raises_after_instance_exists(self) -> None:
        """Direct instantiation raises after singleton exists."""
        ProviderRegistry.get_instance()

        with pytest.raises(RuntimeError, match="singleton"):
            ProviderRegistry()

    def test_reset_allows_new_instance(self) -> None:
        """reset() allows creation of new instance."""
        instance1 = ProviderRegistry.get_instance()
        ProviderRegistry.reset()
        instance2 = ProviderRegistry.get_instance()

        assert instance1 is not instance2


class TestLLMProviderRegistration:
    """Tests for LLM provider registration and retrieval."""

    def setup_method(self) -> None:
        """Reset registry before each test."""
        ProviderRegistry.reset()

    def test_register_llm_provider(self) -> None:
        """Can register an LLM provider factory."""
        registry = ProviderRegistry.get_instance()
        registry.register_llm("mock", MockLLMProvider)

        assert "mock" in registry.list_llm_providers()

    def test_get_llm_creates_provider(self) -> None:
        """get_llm creates provider instance."""
        registry = ProviderRegistry.get_instance()
        registry.register_llm("mock", MockLLMProvider)

        provider = registry.get_llm("mock", "test-model")

        assert provider.model_info.model == "test-model"
        assert provider.model_info.provider == "mock"

    def test_get_llm_caches_instance(self) -> None:
        """get_llm caches provider instances."""
        registry = ProviderRegistry.get_instance()
        registry.register_llm("mock", MockLLMProvider)

        provider1 = registry.get_llm("mock", "model-a")
        provider2 = registry.get_llm("mock", "model-a")
        provider3 = registry.get_llm("mock", "model-b")

        assert provider1 is provider2  # Same model = same instance
        assert provider1 is not provider3  # Different model = different instance

    def test_get_llm_unknown_provider_raises(self) -> None:
        """get_llm raises KeyError for unknown provider."""
        registry = ProviderRegistry.get_instance()

        with pytest.raises(KeyError, match="Unknown LLM provider"):
            registry.get_llm("nonexistent", "model")

    def test_list_llm_providers(self) -> None:
        """list_llm_providers returns registered providers."""
        registry = ProviderRegistry.get_instance()
        registry.register_llm("mock1", MockLLMProvider)
        registry.register_llm("mock2", MockLLMProvider)

        providers = registry.list_llm_providers()

        assert "mock1" in providers
        assert "mock2" in providers

    def test_is_llm_registered(self) -> None:
        """is_llm_registered returns correct status."""
        registry = ProviderRegistry.get_instance()
        registry.register_llm("mock", MockLLMProvider)

        assert registry.is_llm_registered("mock") is True
        assert registry.is_llm_registered("unknown") is False


class TestEmbeddingProviderRegistration:
    """Tests for embedding provider registration and retrieval."""

    def setup_method(self) -> None:
        """Reset registry before each test."""
        ProviderRegistry.reset()

    def test_get_embedding_invalid_spec_raises(self) -> None:
        """get_embedding raises ValueError for invalid spec format."""
        registry = ProviderRegistry.get_instance()

        with pytest.raises(ValueError, match="Invalid embedding model spec"):
            registry.get_embedding("no-slash-here")

    def test_get_embedding_unknown_provider_raises(self) -> None:
        """get_embedding raises KeyError for unknown provider."""
        registry = ProviderRegistry.get_instance()

        with pytest.raises(KeyError, match="Unknown embedding provider"):
            registry.get_embedding("unknown/model")


class TestCacheManagement:
    """Tests for cache management."""

    def setup_method(self) -> None:
        """Reset registry before each test."""
        ProviderRegistry.reset()

    def test_clear_cache_removes_instances(self) -> None:
        """clear_cache removes cached instances."""
        registry = ProviderRegistry.get_instance()
        registry.register_llm("mock", MockLLMProvider)

        provider1 = registry.get_llm("mock", "model")
        registry.clear_cache()
        provider2 = registry.get_llm("mock", "model")

        assert provider1 is not provider2


class TestDefaultProviderRegistration:
    """Tests for register_default_providers."""

    def setup_method(self) -> None:
        """Reset registry before each test."""
        ProviderRegistry.reset()

    @patch("research_agents.providers.registry.logger")
    def test_register_default_providers(self, mock_logger: MagicMock) -> None:
        """register_default_providers registers openai and anthropic."""
        register_default_providers()

        registry = ProviderRegistry.get_instance()
        providers = registry.list_llm_providers()

        assert "openai" in providers
        assert "anthropic" in providers
        mock_logger.info.assert_called()

    def test_default_providers_can_be_retrieved(self) -> None:
        """Registered default providers can create instances."""
        register_default_providers()
        registry = ProviderRegistry.get_instance()

        # Just check factories are callable (don't actually create due to API key needs)
        assert registry.is_llm_registered("openai")
        assert registry.is_llm_registered("anthropic")
