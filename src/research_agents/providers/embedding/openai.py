"""OpenAI embedding provider implementation."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

from openai import AsyncOpenAI

from research_agents.core.config import get_settings
from research_agents.core.exceptions import EmbeddingError
from research_agents.core.retry import retry_embedding

from ..base import EmbeddingModelInfo, EmbeddingResponse, is_retryable_api_error

logger = logging.getLogger(__name__)


# =============================================================================
# Model Registry
# =============================================================================

_OPENAI_EMBEDDING_MODELS: dict[str, EmbeddingModelInfo] = {
    "text-embedding-3-small": EmbeddingModelInfo(
        provider="openai",
        model="text-embedding-3-small",
        dimensions=1536,
        max_tokens=8191,
        supports_batching=True,
        cost_per_1k_tokens=0.00002,
    ),
    "text-embedding-3-large": EmbeddingModelInfo(
        provider="openai",
        model="text-embedding-3-large",
        dimensions=3072,
        max_tokens=8191,
        supports_batching=True,
        cost_per_1k_tokens=0.00013,
    ),
    "text-embedding-ada-002": EmbeddingModelInfo(
        provider="openai",
        model="text-embedding-ada-002",
        dimensions=1536,
        max_tokens=8191,
        supports_batching=True,
        cost_per_1k_tokens=0.0001,
    ),
}


def get_available_models() -> list[str]:
    """Return list of available OpenAI embedding model names."""
    return list(_OPENAI_EMBEDDING_MODELS.keys())


# =============================================================================
# Provider Implementation
# =============================================================================


class OpenAIEmbeddingProvider:
    """
    OpenAI embeddings provider.

    Implements the EmbeddingProvider protocol for OpenAI's embedding models.

    Example:
        provider = OpenAIEmbeddingProvider("text-embedding-3-small")
        embedding = await provider.embed("Hello, world!")
        print(f"Vector dimensions: {len(embedding)}")

        # Batch embedding
        response = await provider.embed_batch(["text1", "text2", "text3"])
        print(f"Generated {len(response.embeddings)} embeddings")
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        api_key: str | None = None,
    ) -> None:
        """
        Initialize OpenAI embedding provider.

        Args:
            model: Embedding model identifier
            api_key: Optional API key override (uses settings if not provided)

        Raises:
            ValueError: If model is not recognized
            EmbeddingError: If API key is not configured
        """
        if model not in _OPENAI_EMBEDDING_MODELS:
            raise ValueError(
                f"Unknown OpenAI embedding model: {model}. "
                f"Available: {list(_OPENAI_EMBEDDING_MODELS)}"
            )

        self._model = model
        self._info = _OPENAI_EMBEDDING_MODELS[model]

        key = api_key or get_settings().get_openai_key()
        if not key:
            raise EmbeddingError(
                "OpenAI API key not configured",
                provider="openai",
                model=model,
                is_retryable=False,
            )

        self._client = AsyncOpenAI(api_key=key)
        logger.debug(f"Initialized OpenAI embedding provider with model: {model}")

    @property
    def model_info(self) -> EmbeddingModelInfo:
        """Return embedding model metadata."""
        return self._info

    @property
    def dimensions(self) -> int:
        """Return embedding vector dimensions."""
        return self._info.dimensions

    @retry_embedding
    async def embed(self, text: str) -> list[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as list of floats

        Raises:
            EmbeddingError: On API errors
        """
        response = await self.embed_batch([text], batch_size=1)
        return response.embeddings[0]

    @retry_embedding
    async def embed_batch(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 100,
    ) -> EmbeddingResponse:
        """
        Generate embeddings for multiple texts with automatic batching.

        Args:
            texts: Texts to embed
            batch_size: Maximum texts per API call (default 100)

        Returns:
            EmbeddingResponse with all embeddings and metadata

        Raises:
            EmbeddingError: On API errors
        """
        if not texts:
            return EmbeddingResponse(
                embeddings=[],
                model=self._model,
                total_tokens=0,
                latency_ms=0.0,
            )

        start = time.perf_counter()
        all_embeddings: list[list[float]] = []
        total_tokens = 0

        # Process in batches
        texts_list = list(texts)
        for i in range(0, len(texts_list), batch_size):
            batch = texts_list[i : i + batch_size]

            try:
                response = await self._client.embeddings.create(
                    model=self._model,
                    input=batch,
                )
            except Exception as e:
                raise EmbeddingError(
                    f"OpenAI embedding error: {e}",
                    provider="openai",
                    model=self._model,
                    is_retryable=is_retryable_api_error(e),
                    details={"error_type": type(e).__name__, "batch_index": i},
                ) from e

            # Sort by index to maintain order (API may return out of order)
            sorted_data = sorted(response.data, key=lambda x: x.index)
            all_embeddings.extend([d.embedding for d in sorted_data])
            total_tokens += response.usage.total_tokens

        latency_ms = (time.perf_counter() - start) * 1000

        return EmbeddingResponse(
            embeddings=all_embeddings,
            model=self._model,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
        )
