"""Base protocol for reranking providers."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class RerankedDocument:
    """A document with its reranking score."""

    index: int  # Original index in the input list
    content: str
    relevance_score: float  # 0-1 normalized score


@dataclass
class RerankResult:
    """Result of a reranking operation."""

    documents: list[RerankedDocument]
    model: str
    query: str
    total_tokens: int | None = None  # For API-based rerankers


@runtime_checkable
class RerankerProvider(Protocol):
    """Protocol for reranking providers.

    Rerankers take a query and a list of documents, and return
    the documents sorted by relevance to the query with scores.
    """

    @property
    def model_name(self) -> str:
        """Return the model identifier for this reranker."""
        ...

    @property
    def requires_api_key(self) -> bool:
        """Whether this provider requires an API key."""
        ...

    @abstractmethod
    async def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int | None = None,
    ) -> RerankResult:
        """
        Rerank documents by relevance to the query.

        Args:
            query: The query to rank against
            documents: List of document texts to rerank
            top_k: Maximum number of results to return (None = all)

        Returns:
            RerankResult with sorted documents and scores
        """
        ...

    async def is_available(self) -> bool:
        """Check if the provider is available (API key set, model loaded, etc)."""
        ...
