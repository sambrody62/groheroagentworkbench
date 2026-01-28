"""Cohere reranker provider implementation."""

from __future__ import annotations

import logging
import os
from typing import Any

from research_agents.providers.reranking.base import (
    RerankedDocument,
    RerankerProvider,
    RerankResult,
)

logger = logging.getLogger(__name__)


class CohereReranker(RerankerProvider):
    """Reranker using Cohere's rerank API.

    Requires COHERE_API_KEY environment variable.
    """

    def __init__(self, model: str = "rerank-v3.5") -> None:
        """
        Initialize Cohere reranker.

        Args:
            model: Cohere rerank model name
        """
        self._model = model
        self._client: Any = None

    @property
    def model_name(self) -> str:
        """Return the model identifier."""
        return f"cohere-{self._model}"

    @property
    def requires_api_key(self) -> bool:
        """Cohere requires an API key."""
        return True

    def _get_client(self) -> Any:
        """Get or create Cohere client."""
        if self._client is None:
            try:
                import cohere  # type: ignore[import-not-found]

                api_key = os.getenv("COHERE_API_KEY")
                if not api_key:
                    raise ValueError("COHERE_API_KEY environment variable not set")
                self._client = cohere.ClientV2(api_key=api_key)
            except ImportError:
                raise ImportError(
                    "cohere package required for CohereReranker. Install with: pip install cohere"
                )
        return self._client

    async def is_available(self) -> bool:
        """Check if Cohere API is available."""
        api_key = os.getenv("COHERE_API_KEY")
        if not api_key:
            return False
        try:
            import cohere  # noqa: F401  # type: ignore[import-not-found]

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
        Rerank documents using Cohere API.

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

        client = self._get_client()

        # Cohere rerank is synchronous, run in thread pool
        import asyncio

        def _rerank() -> Any:
            return client.rerank(
                model=self._model,
                query=query,
                documents=documents,
                top_n=top_k or len(documents),
            )

        response = await asyncio.get_event_loop().run_in_executor(None, _rerank)

        # Parse response
        reranked = []
        for result in response.results:
            reranked.append(
                RerankedDocument(
                    index=result.index,
                    content=documents[result.index],
                    relevance_score=result.relevance_score,
                )
            )

        return RerankResult(
            documents=reranked,
            model=self.model_name,
            query=query,
            total_tokens=getattr(response, "total_tokens", None),
        )
