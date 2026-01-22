"""Provider base types and protocols for LLM and embedding models."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Sequence


# =============================================================================
# Model Metadata
# =============================================================================


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Immutable metadata about an LLM model."""

    provider: str
    model: str
    context_window: int
    max_output_tokens: int | None = None
    supports_streaming: bool = True
    supports_tools: bool = False
    cost_per_1k_input: float | None = None
    cost_per_1k_output: float | None = None


@dataclass(frozen=True, slots=True)
class EmbeddingModelInfo:
    """Immutable metadata about an embedding model."""

    provider: str
    model: str
    dimensions: int
    max_tokens: int
    supports_batching: bool = True
    cost_per_1k_tokens: float | None = None


# =============================================================================
# Request/Response Types
# =============================================================================


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """A single message in a conversation."""

    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Response from an LLM generation call."""

    content: str
    model: str
    input_tokens: int
    output_tokens: int
    finish_reason: str  # "stop" | "length" | "tool_call"
    latency_ms: float


@dataclass(frozen=True, slots=True)
class EmbeddingResponse:
    """Response from an embedding call."""

    embeddings: list[list[float]]
    model: str
    total_tokens: int
    latency_ms: float


# =============================================================================
# Provider Protocols
# =============================================================================


@runtime_checkable
class LLMProvider(Protocol):
    """
    Protocol for LLM providers.

    Implementations must provide:
    - model_info: Metadata about the model
    - generate(): Async completion generation
    - generate_stream(): Async streaming completion
    - count_tokens(): Token counting for the model

    Example:
        class MyLLMProvider:
            @property
            def model_info(self) -> ModelInfo:
                return ModelInfo(provider="my", model="v1", context_window=4096)

            async def generate(self, messages, **kwargs) -> LLMResponse:
                ...
    """

    @property
    def model_info(self) -> ModelInfo:
        """Return model metadata."""
        ...

    @abstractmethod
    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        """
        Generate a completion for the given messages.

        Args:
            messages: Conversation history as a sequence of LLMMessage
            temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative)
            max_tokens: Maximum tokens to generate (None = model default)
            stop: Optional stop sequences

        Returns:
            LLMResponse with content, token counts, and metadata

        Raises:
            LLMError: On API errors (retryable errors will be retried by decorator)
        """
        ...

    @abstractmethod
    async def generate_stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
    ) -> AsyncIterator[str]:
        """
        Stream completion tokens.

        Args:
            messages: Conversation history as a sequence of LLMMessage
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stop: Optional stop sequences

        Yields:
            String chunks as they are generated

        Raises:
            LLMError: On API errors
        """
        ...

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text for this model.

        Args:
            text: Text to tokenize

        Returns:
            Number of tokens
        """
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """
    Protocol for embedding providers.

    Implementations must provide:
    - model_info: Metadata about the embedding model
    - dimensions: Vector dimensions
    - embed(): Single text embedding
    - embed_batch(): Batch embedding with automatic chunking

    Example:
        class MyEmbeddingProvider:
            @property
            def model_info(self) -> EmbeddingModelInfo:
                return EmbeddingModelInfo(provider="my", model="v1", dimensions=768, max_tokens=512)

            @property
            def dimensions(self) -> int:
                return 768

            async def embed(self, text: str) -> list[float]:
                ...
    """

    @property
    def model_info(self) -> EmbeddingModelInfo:
        """Return embedding model metadata."""
        ...

    @property
    def dimensions(self) -> int:
        """Return embedding vector dimensions."""
        ...

    @abstractmethod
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
        ...

    @abstractmethod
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
            batch_size: Maximum texts per API call

        Returns:
            EmbeddingResponse with all embeddings and metadata

        Raises:
            EmbeddingError: On API errors
        """
        ...


# =============================================================================
# Utility Functions
# =============================================================================


def is_retryable_api_error(error: Exception) -> bool:
    """
    Determine if an API error is retryable.

    Checks for common transient error indicators in the error message.

    Args:
        error: The exception to check

    Returns:
        True if the error is likely transient and worth retrying
    """
    error_str = str(error).lower()
    retryable_indicators = [
        "rate limit",
        "timeout",
        "connection",
        "502",
        "503",
        "504",
        "529",
        "overloaded",
        "temporarily unavailable",
    ]
    return any(indicator in error_str for indicator in retryable_indicators)
