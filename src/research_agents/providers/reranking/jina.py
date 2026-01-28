"""Jina reranker provider implementation."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

from research_agents.providers.reranking.base import (
    RerankedDocument,
    RerankerProvider,
    RerankResult,
)

logger = logging.getLogger(__name__)

JINA_API_URL = "https://api.jina.ai/v1/rerank"


class JinaReranker(RerankerProvider):
    """Reranker using Jina AI's rerank API.

    Requires JINA_API_KEY environment variable.
    """

    def __init__(self, model: str = "jina-reranker-v2-base-multilingual") -> None:
        """
        Initialize Jina reranker.

        Args:
            model: Jina rerank model name
        """
        self._model = model

    @property
    def model_name(self) -> str:
        """Return the model identifier."""
        return f"jina-{self._model}"

    @property
    def requires_api_key(self) -> bool:
        """Jina requires an API key."""
        return True

    async def is_available(self) -> bool:
        """Check if Jina API is available."""
        api_key = os.getenv("JINA_API_KEY")
        return bool(api_key)

    async def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int | None = None,
    ) -> RerankResult:
        """
        Rerank documents using Jina API.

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

        api_key = os.getenv("JINA_API_KEY")
        if not api_key:
            raise ValueError("JINA_API_KEY environment variable not set")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        payload: dict[str, Any] = {
            "model": self._model,
            "query": query,
            "documents": documents,
            "return_documents": False,  # We already have the documents
        }

        if top_k is not None:
            payload["top_n"] = top_k

        async with httpx.AsyncClient() as client:
            response = await client.post(
                JINA_API_URL,
                json=payload,
                headers=headers,
                timeout=60.0,
            )
            response.raise_for_status()
            data = response.json()

        # Parse response
        reranked = []
        for result in data.get("results", []):
            idx = result["index"]
            reranked.append(
                RerankedDocument(
                    index=idx,
                    content=documents[idx],
                    relevance_score=result["relevance_score"],
                )
            )

        return RerankResult(
            documents=reranked,
            model=self.model_name,
            query=query,
            total_tokens=data.get("usage", {}).get("total_tokens"),
        )
