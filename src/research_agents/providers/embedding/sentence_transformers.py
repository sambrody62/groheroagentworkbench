"""SentenceTransformers local embedding provider implementation."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

from ..base import EmbeddingModelInfo, EmbeddingResponse

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


# =============================================================================
# Model Registry
# =============================================================================

_SENTENCE_TRANSFORMER_MODELS: dict[str, EmbeddingModelInfo] = {
    "all-MiniLM-L6-v2": EmbeddingModelInfo(
        provider="sentence-transformers",
        model="all-MiniLM-L6-v2",
        dimensions=384,
        max_tokens=256,
        supports_batching=True,
        cost_per_1k_tokens=None,  # Local, no API cost
    ),
    "all-mpnet-base-v2": EmbeddingModelInfo(
        provider="sentence-transformers",
        model="all-mpnet-base-v2",
        dimensions=768,
        max_tokens=384,
        supports_batching=True,
        cost_per_1k_tokens=None,
    ),
    "paraphrase-MiniLM-L6-v2": EmbeddingModelInfo(
        provider="sentence-transformers",
        model="paraphrase-MiniLM-L6-v2",
        dimensions=384,
        max_tokens=128,
        supports_batching=True,
        cost_per_1k_tokens=None,
    ),
    "multi-qa-MiniLM-L6-cos-v1": EmbeddingModelInfo(
        provider="sentence-transformers",
        model="multi-qa-MiniLM-L6-cos-v1",
        dimensions=384,
        max_tokens=512,
        supports_batching=True,
        cost_per_1k_tokens=None,
    ),
    "all-distilroberta-v1": EmbeddingModelInfo(
        provider="sentence-transformers",
        model="all-distilroberta-v1",
        dimensions=768,
        max_tokens=512,
        supports_batching=True,
        cost_per_1k_tokens=None,
    ),
}


def get_available_models() -> list[str]:
    """Return list of available SentenceTransformer model names."""
    return list(_SENTENCE_TRANSFORMER_MODELS.keys())


@lru_cache(maxsize=4)
def _load_model(model_name: str) -> SentenceTransformer:
    """
    Load and cache a SentenceTransformer model.

    Models are cached to avoid reloading on repeated instantiation.

    Args:
        model_name: HuggingFace model name

    Returns:
        Loaded SentenceTransformer model
    """
    from sentence_transformers import SentenceTransformer

    logger.info(f"Loading SentenceTransformer model: {model_name}")
    return SentenceTransformer(model_name)


# =============================================================================
# Provider Implementation
# =============================================================================


class SentenceTransformersEmbeddingProvider:
    """
    Local embedding provider using SentenceTransformers.

    Implements the EmbeddingProvider protocol for local embedding models.
    Models run on CPU/GPU locally without API calls.

    Example:
        provider = SentenceTransformersEmbeddingProvider("all-MiniLM-L6-v2")
        embedding = await provider.embed("Hello, world!")
        print(f"Vector dimensions: {len(embedding)}")  # 384

    Note:
        First call will download the model if not cached locally.
        Models are cached in memory after first load.
    """

    def __init__(
        self,
        model: str = "all-MiniLM-L6-v2",
        *,
        device: str | None = None,
    ) -> None:
        """
        Initialize SentenceTransformers embedding provider.

        Args:
            model: Model name from HuggingFace or local path
            device: Device to run on ("cpu", "cuda", "mps", or None for auto)

        Raises:
            ValueError: If model is not in the known registry (warning only for unknown models)
        """
        self._model_name = model

        # Get model info from registry or create default
        if model in _SENTENCE_TRANSFORMER_MODELS:
            self._info = _SENTENCE_TRANSFORMER_MODELS[model]
        else:
            # Allow custom models with estimated defaults
            logger.warning(
                f"Model '{model}' not in registry. Using estimated dimensions. "
                "Consider adding to registry for accurate metadata."
            )
            self._info = EmbeddingModelInfo(
                provider="sentence-transformers",
                model=model,
                dimensions=384,  # Default estimate
                max_tokens=256,
                supports_batching=True,
                cost_per_1k_tokens=None,
            )

        # Lazy load model on first use
        self._model: SentenceTransformer | None = None
        self._device = device

        logger.debug(f"Initialized SentenceTransformers provider with model: {model}")

    def _get_model(self) -> SentenceTransformer:
        """Get or load the model lazily."""
        if self._model is None:
            self._model = _load_model(self._model_name)
            if self._device:
                self._model = self._model.to(self._device)

            # Update dimensions from actual model
            actual_dims = self._model.get_sentence_embedding_dimension()
            if actual_dims and actual_dims != self._info.dimensions:
                self._info = EmbeddingModelInfo(
                    provider=self._info.provider,
                    model=self._info.model,
                    dimensions=actual_dims,
                    max_tokens=self._info.max_tokens,
                    supports_batching=self._info.supports_batching,
                    cost_per_1k_tokens=self._info.cost_per_1k_tokens,
                )
        return self._model

    @property
    def model_info(self) -> EmbeddingModelInfo:
        """Return embedding model metadata."""
        return self._info

    @property
    def dimensions(self) -> int:
        """Return embedding vector dimensions."""
        return self._info.dimensions

    async def embed(self, text: str) -> list[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as list of floats
        """
        response = await self.embed_batch([text], batch_size=1)
        return response.embeddings[0]

    async def embed_batch(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
    ) -> EmbeddingResponse:
        """
        Generate embeddings for multiple texts.

        Note: SentenceTransformers handles batching internally,
        so batch_size is passed to the encode method.

        Args:
            texts: Texts to embed
            batch_size: Batch size for encoding (default 32 for local models)

        Returns:
            EmbeddingResponse with all embeddings and metadata
        """
        if not texts:
            return EmbeddingResponse(
                embeddings=[],
                model=self._model_name,
                total_tokens=0,
                latency_ms=0.0,
            )

        start = time.perf_counter()

        model = self._get_model()
        texts_list = list(texts)

        # SentenceTransformers encode is synchronous
        # In production, consider running in executor for true async
        embeddings_array = model.encode(
            texts_list,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        # Convert numpy array to list of lists
        embeddings = [embedding.tolist() for embedding in embeddings_array]

        latency_ms = (time.perf_counter() - start) * 1000

        # Estimate tokens (rough approximation: ~4 chars per token)
        total_chars = sum(len(t) for t in texts_list)
        estimated_tokens = max(1, total_chars // 4)

        return EmbeddingResponse(
            embeddings=embeddings,
            model=self._model_name,
            total_tokens=estimated_tokens,
            latency_ms=latency_ms,
        )
