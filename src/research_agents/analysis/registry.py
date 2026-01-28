"""Registry for NLP analysis providers."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from research_agents.analysis.base import AnalysisProvider

    AnalyzerFactory = Callable[[], AnalysisProvider]

logger = logging.getLogger(__name__)


class AnalysisRegistry:
    """
    Registry for NLP analysis provider factories.

    Provides lazy instantiation and caching of analyzer instances.

    Usage:
        registry = AnalysisRegistry.get_instance()
        analyzer = registry.get_analyzer("finbert")
        result = await analyzer.analyze("Stock prices are rising!")
    """

    _instance: AnalysisRegistry | None = None

    def __init__(self) -> None:
        """Initialize the registry. Use get_instance() instead of direct instantiation."""
        if AnalysisRegistry._instance is not None:
            raise RuntimeError(
                "AnalysisRegistry is a singleton. Use AnalysisRegistry.get_instance()"
            )

        self._factories: dict[str, AnalyzerFactory] = {}
        self._cache: dict[str, AnalysisProvider] = {}

    @classmethod
    def get_instance(cls) -> AnalysisRegistry:
        """Get the singleton registry instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the registry singleton. Primarily for testing."""
        cls._instance = None

    def register(self, name: str, factory: AnalyzerFactory) -> None:
        """
        Register an analyzer factory.

        Args:
            name: Analyzer identifier (e.g., "finbert", "twitter-roberta-sentiment")
            factory: Callable that returns an AnalysisProvider instance
        """
        if name in self._factories:
            logger.warning(f"Overwriting analyzer registration: {name}")
        self._factories[name] = factory
        logger.debug(f"Registered analyzer: {name}")

    def get_analyzer(self, name: str) -> AnalysisProvider:
        """
        Get an analyzer instance.

        Instances are cached by name for efficiency.

        Args:
            name: Analyzer identifier

        Returns:
            Configured AnalysisProvider instance

        Raises:
            KeyError: If analyzer is not registered
        """
        if name in self._cache:
            return self._cache[name]

        if name not in self._factories:
            raise KeyError(f"Unknown analyzer: '{name}'. Available: {self.list_analyzers()}")

        instance = self._factories[name]()
        self._cache[name] = instance
        logger.debug(f"Created analyzer instance: {name}")

        return instance

    def list_analyzers(self) -> list[str]:
        """List registered analyzer names."""
        return list(self._factories.keys())

    def is_registered(self, name: str) -> bool:
        """Check if an analyzer is registered."""
        return name in self._factories

    def clear_cache(self) -> None:
        """Clear the analyzer instance cache."""
        self._cache.clear()
        logger.debug("Cleared analyzer cache")


def register_default_analyzers() -> None:
    """
    Register all built-in analyzers with the global registry.

    Call this once at application startup to make analyzers available.
    """
    registry = AnalysisRegistry.get_instance()

    # Try to register sentiment analyzers
    try:
        from research_agents.analysis.sentiment import (
            FinBERTSentiment,
            TwitterRoBERTaSentiment,
        )

        registry.register("finbert", FinBERTSentiment)
        registry.register("twitter-roberta-sentiment", TwitterRoBERTaSentiment)
    except ImportError:
        logger.debug("transformers not available, skipping sentiment analyzers")

    # Try to register NER analyzers
    try:
        from research_agents.analysis.ner import BertBaseNER

        registry.register("bert-base-ner", BertBaseNER)
    except ImportError:
        logger.debug("transformers not available, skipping BERT NER")

    try:
        from research_agents.analysis.ner import OntoNotesNER

        registry.register("ontonotes-ner", OntoNotesNER)
    except ImportError:
        logger.debug("flair not available, skipping OntoNotes NER")

    # Try to register emotion analyzers
    try:
        from research_agents.analysis.emotion import GoEmotions

        registry.register("go-emotions", GoEmotions)
    except ImportError:
        logger.debug("transformers not available, skipping emotion analyzers")

    logger.info(f"Registered analyzers: {registry.list_analyzers()}")
