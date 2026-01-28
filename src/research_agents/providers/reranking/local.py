"""Local reranker using sentence-transformers cross-encoder models."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from research_agents.providers.reranking.base import (
    RerankedDocument,
    RerankerProvider,
    RerankResult,
)

logger = logging.getLogger(__name__)


class LocalBGEReranker(RerankerProvider):
    """Reranker using local BGE cross-encoder models.

    Uses sentence-transformers CrossEncoder for local inference.
    No API key required.
    """

    # Available BGE reranker models
    MODELS = {
        "bge-reranker-large": "BAAI/bge-reranker-large",
        "bge-reranker-base": "BAAI/bge-reranker-base",
        "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
    }

    def __init__(self, model: str = "bge-reranker-large") -> None:
        """
        Initialize local BGE reranker.

        Args:
            model: Model name (bge-reranker-large, bge-reranker-base, etc)
        """
        if model not in self.MODELS:
            raise ValueError(f"Unknown model: {model}. Available: {list(self.MODELS.keys())}")

        self._model_name = model
        self._model_path = self.MODELS[model]
        self._cross_encoder: Any = None

    @property
    def model_name(self) -> str:
        """Return the model identifier."""
        return self._model_name

    @property
    def requires_api_key(self) -> bool:
        """Local models don't require API keys."""
        return False

    def _get_model(self) -> Any:
        """Lazy-load the cross-encoder model."""
        if self._cross_encoder is None:
            try:
                from sentence_transformers import CrossEncoder

                logger.info(f"Loading cross-encoder model: {self._model_path}")
                self._cross_encoder = CrossEncoder(
                    self._model_path,
                    max_length=512,  # BGE rerankers use 512 max length
                )
            except ImportError:
                raise ImportError(
                    "sentence-transformers package required for LocalBGEReranker. "
                    "Install with: pip install sentence-transformers"
                )
        return self._cross_encoder

    async def is_available(self) -> bool:
        """Check if sentence-transformers is available."""
        try:
            from sentence_transformers import CrossEncoder  # noqa: F401

            return True
        except ImportError:
            return False

    async def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int | None = None,
    ) -> RerankResult:
        """
        Rerank documents using local cross-encoder.

        Args:
            query: The query to rank against
            documents: List of document texts to rerank
            top_k: Maximum number of results to return

        Returns:
            RerankResult with sorted documents and scores
        """
        if not documents:
            return RerankResult(
                documents=[],
                model=self.model_name,
                query=query,
            )

        # Run inference in thread pool to avoid blocking
        def _score() -> list[float]:
            model = self._get_model()
            # CrossEncoder expects pairs of (query, document)
            pairs = [[query, doc] for doc in documents]
            scores = model.predict(pairs)
            return list(scores)

        scores = await asyncio.get_event_loop().run_in_executor(None, _score)

        # Create scored documents and sort by score descending
        scored = [
            RerankedDocument(
                index=i,
                content=doc,
                relevance_score=self._normalize_score(score),
            )
            for i, (doc, score) in enumerate(zip(documents, scores))
        ]

        # Sort by relevance score descending
        scored.sort(key=lambda x: x.relevance_score, reverse=True)

        # Apply top_k limit
        if top_k is not None:
            scored = scored[:top_k]

        return RerankResult(
            documents=scored,
            model=self.model_name,
            query=query,
        )

    @staticmethod
    def _normalize_score(score: float) -> float:
        """
        Normalize cross-encoder score to 0-1 range.

        BGE rerankers output logits that can be negative.
        We use sigmoid to normalize to [0, 1].
        """
        import math

        return 1 / (1 + math.exp(-score))
