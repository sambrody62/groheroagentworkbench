"""Provider registry for LLM and embedding providers."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from .base import EmbeddingProvider, LLMProvider
    from .reranking.base import RerankerProvider

    # Factory types - use Any for kwargs to allow provider-specific options
    LLMFactory = Callable[..., LLMProvider]
    EmbeddingFactory = Callable[..., EmbeddingProvider]
    RerankerFactory = Callable[..., RerankerProvider]

logger = logging.getLogger(__name__)


# =============================================================================
# Registry Implementation
# =============================================================================


class ProviderRegistry:
    """
    Singleton registry for LLM and embedding provider factories.

    Provides lazy instantiation and caching of provider instances.

    Usage:
        registry = ProviderRegistry.get_instance()

        # Register providers
        registry.register_llm("openai", OpenAILLMProvider)
        registry.register_embedding("openai", OpenAIEmbeddingProvider)

        # Get provider instances (cached)
        llm = registry.get_llm("openai", "gpt-4o")
        embedder = registry.get_embedding("openai/text-embedding-3-small")

    Example integration with AgentTemplate:
        template = AgentTemplate(llm_provider="openai", llm_model="gpt-4o", ...)
        llm = registry.get_llm(template.llm_provider, template.llm_model)
        embedder = registry.get_embedding(template.embedding_model)
    """

    _instance: ProviderRegistry | None = None

    def __init__(self) -> None:
        """Initialize the registry. Use get_instance() instead of direct instantiation."""
        if ProviderRegistry._instance is not None:
            raise RuntimeError(
                "ProviderRegistry is a singleton. Use ProviderRegistry.get_instance()"
            )

        self._llm_factories: dict[str, LLMFactory] = {}
        self._embedding_factories: dict[str, EmbeddingFactory] = {}
        self._reranker_factories: dict[str, RerankerFactory] = {}
        self._llm_cache: dict[tuple[str, str], LLMProvider] = {}
        self._embedding_cache: dict[str, EmbeddingProvider] = {}
        self._reranker_cache: dict[str, RerankerProvider] = {}

    @classmethod
    def get_instance(cls) -> ProviderRegistry:
        """
        Get the singleton registry instance.

        Returns:
            The global ProviderRegistry instance
        """
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """
        Reset the registry singleton.

        Primarily used for testing to ensure clean state between tests.
        """
        cls._instance = None

    # -------------------------------------------------------------------------
    # Registration Methods
    # -------------------------------------------------------------------------

    def register_llm(self, provider_name: str, factory: LLMFactory) -> None:
        """
        Register an LLM provider factory.

        Args:
            provider_name: Provider identifier (e.g., "openai", "anthropic")
            factory: Callable that takes model name and returns LLMProvider

        Example:
            registry.register_llm("openai", OpenAILLMProvider)
        """
        if provider_name in self._llm_factories:
            logger.warning(f"Overwriting LLM provider registration: {provider_name}")
        self._llm_factories[provider_name] = factory
        logger.debug(f"Registered LLM provider: {provider_name}")

    def register_embedding(self, provider_name: str, factory: EmbeddingFactory) -> None:
        """
        Register an embedding provider factory.

        Args:
            provider_name: Provider identifier (e.g., "openai", "sentence-transformers")
            factory: Callable that takes model name and returns EmbeddingProvider

        Example:
            registry.register_embedding("openai", OpenAIEmbeddingProvider)
        """
        if provider_name in self._embedding_factories:
            logger.warning(f"Overwriting embedding provider registration: {provider_name}")
        self._embedding_factories[provider_name] = factory
        logger.debug(f"Registered embedding provider: {provider_name}")

    def register_reranker(self, reranker_name: str, factory: RerankerFactory) -> None:
        """
        Register a reranker provider factory.

        Args:
            reranker_name: Reranker identifier (e.g., "cohere-rerank-v3", "bge-reranker-large")
            factory: Callable that returns RerankerProvider

        Example:
            registry.register_reranker("cohere-rerank-v3", CohereReranker)
        """
        if reranker_name in self._reranker_factories:
            logger.warning(f"Overwriting reranker provider registration: {reranker_name}")
        self._reranker_factories[reranker_name] = factory
        logger.debug(f"Registered reranker provider: {reranker_name}")

    # -------------------------------------------------------------------------
    # Provider Access Methods
    # -------------------------------------------------------------------------

    def get_llm(self, provider: str, model: str) -> LLMProvider:
        """
        Get an LLM provider instance.

        Instances are cached by (provider, model) tuple for efficiency.

        Args:
            provider: Provider name (e.g., "openai", "anthropic")
            model: Model identifier (e.g., "gpt-4o", "claude-3.5-sonnet")

        Returns:
            Configured LLMProvider instance

        Raises:
            KeyError: If provider is not registered

        Example:
            llm = registry.get_llm("openai", "gpt-4o")
            response = await llm.generate(messages)
        """
        cache_key = (provider, model)

        if cache_key not in self._llm_cache:
            if provider not in self._llm_factories:
                raise KeyError(
                    f"Unknown LLM provider: '{provider}'. Available: {self.list_llm_providers()}"
                )
            self._llm_cache[cache_key] = self._llm_factories[provider](model)
            logger.debug(f"Created LLM provider instance: {provider}/{model}")

        return self._llm_cache[cache_key]

    def get_embedding(self, model_spec: str) -> EmbeddingProvider:
        """
        Get an embedding provider instance.

        Instances are cached by model_spec for efficiency.

        Args:
            model_spec: Model specification in format "provider/model"
                       (e.g., "openai/text-embedding-3-small")

        Returns:
            Configured EmbeddingProvider instance

        Raises:
            ValueError: If model_spec format is invalid
            KeyError: If provider is not registered

        Example:
            embedder = registry.get_embedding("openai/text-embedding-3-small")
            vector = await embedder.embed("some text")
        """
        if model_spec in self._embedding_cache:
            return self._embedding_cache[model_spec]

        if "/" not in model_spec:
            raise ValueError(
                f"Invalid embedding model spec: '{model_spec}'. "
                "Expected format: 'provider/model' (e.g., 'openai/text-embedding-3-small')"
            )

        provider, model = model_spec.split("/", 1)

        if provider not in self._embedding_factories:
            raise KeyError(
                f"Unknown embedding provider: '{provider}'. "
                f"Available: {self.list_embedding_providers()}"
            )

        instance = self._embedding_factories[provider](model)
        self._embedding_cache[model_spec] = instance
        logger.debug(f"Created embedding provider instance: {model_spec}")

        return instance

    def get_reranker(self, reranker_name: str) -> RerankerProvider:
        """
        Get a reranker provider instance.

        Instances are cached by name for efficiency.

        Args:
            reranker_name: Reranker identifier (e.g., "cohere-rerank-v3", "bge-reranker-large")

        Returns:
            Configured RerankerProvider instance

        Raises:
            KeyError: If reranker is not registered

        Example:
            reranker = registry.get_reranker("cohere-rerank-v3")
            result = await reranker.rerank(query, documents)
        """
        if reranker_name in self._reranker_cache:
            return self._reranker_cache[reranker_name]

        if reranker_name not in self._reranker_factories:
            raise KeyError(
                f"Unknown reranker: '{reranker_name}'. "
                f"Available: {self.list_rerankers()}"
            )

        instance = self._reranker_factories[reranker_name]()
        self._reranker_cache[reranker_name] = instance
        logger.debug(f"Created reranker provider instance: {reranker_name}")

        return instance

    # -------------------------------------------------------------------------
    # Introspection Methods
    # -------------------------------------------------------------------------

    def list_llm_providers(self) -> list[str]:
        """
        List registered LLM provider names.

        Returns:
            List of registered provider names
        """
        return list(self._llm_factories.keys())

    def list_embedding_providers(self) -> list[str]:
        """
        List registered embedding provider names.

        Returns:
            List of registered provider names
        """
        return list(self._embedding_factories.keys())

    def is_llm_registered(self, provider: str) -> bool:
        """Check if an LLM provider is registered."""
        return provider in self._llm_factories

    def is_embedding_registered(self, provider: str) -> bool:
        """Check if an embedding provider is registered."""
        return provider in self._embedding_factories

    def list_rerankers(self) -> list[str]:
        """
        List registered reranker names.

        Returns:
            List of registered reranker names
        """
        return list(self._reranker_factories.keys())

    def is_reranker_registered(self, reranker: str) -> bool:
        """Check if a reranker is registered."""
        return reranker in self._reranker_factories

    # -------------------------------------------------------------------------
    # Cache Management
    # -------------------------------------------------------------------------

    def clear_cache(self) -> None:
        """
        Clear the provider instance cache.

        Useful for testing or when API keys change.
        """
        self._llm_cache.clear()
        self._embedding_cache.clear()
        self._reranker_cache.clear()
        logger.debug("Cleared provider cache")


# =============================================================================
# Default Provider Registration
# =============================================================================


def register_default_providers() -> None:
    """
    Register all built-in providers with the global registry.

    Call this once at application startup to make providers available.

    Example:
        from research_agents.providers import register_default_providers

        register_default_providers()
        registry = ProviderRegistry.get_instance()
        llm = registry.get_llm("openai", "gpt-4o")
    """
    from .embedding.openai import OpenAIEmbeddingProvider
    from .llm.anthropic import AnthropicLLMProvider
    from .llm.openai import OpenAILLMProvider

    registry = ProviderRegistry.get_instance()

    # LLM providers
    # Type ignore: Provider classes are callable factories that return protocol-compatible instances
    registry.register_llm("openai", OpenAILLMProvider)  # type: ignore[arg-type]
    registry.register_llm("anthropic", AnthropicLLMProvider)  # type: ignore[arg-type]

    # Embedding providers
    # Type ignore: Provider classes are callable factories that return protocol-compatible instances
    registry.register_embedding("openai", OpenAIEmbeddingProvider)  # type: ignore[arg-type]

    # Register sentence-transformers only if available
    try:
        from .embedding.sentence_transformers import SentenceTransformersEmbeddingProvider

        registry.register_embedding("sentence-transformers", SentenceTransformersEmbeddingProvider)
    except ImportError:
        pass

    # Register rerankers
    _register_rerankers(registry)

    logger.info("Registered default providers")


def _register_rerankers(registry: ProviderRegistry) -> None:
    """Register available reranker providers."""
    from functools import partial

    # Always register API-based rerankers (they check for keys at runtime)
    from .reranking.cohere import CohereReranker
    from .reranking.jina import JinaReranker

    registry.register_reranker(
        "cohere-rerank-v3",
        partial(CohereReranker, model="rerank-v3.5"),
    )
    registry.register_reranker(
        "jina-reranker-v2",
        partial(JinaReranker, model="jina-reranker-v2-base-multilingual"),
    )

    # Register local rerankers if sentence-transformers is available
    try:
        from .reranking.local import LocalBGEReranker

        registry.register_reranker(
            "bge-reranker-large",
            partial(LocalBGEReranker, model="bge-reranker-large"),
        )
        registry.register_reranker(
            "bge-reranker-base",
            partial(LocalBGEReranker, model="bge-reranker-base"),
        )
    except ImportError:
        logger.debug("sentence-transformers not available, skipping local rerankers")
