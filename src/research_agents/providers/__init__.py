"""Provider interfaces for LLM and embedding models."""

from __future__ import annotations

from .base import (
    EmbeddingModelInfo,
    EmbeddingProvider,
    EmbeddingResponse,
    LLMMessage,
    LLMProvider,
    LLMResponse,
    ModelInfo,
    is_retryable_api_error,
)
from .embedding.openai import OpenAIEmbeddingProvider
from .embedding.sentence_transformers import SentenceTransformersEmbeddingProvider
from .llm.anthropic import AnthropicLLMProvider
from .llm.openai import OpenAILLMProvider
from .registry import ProviderRegistry, register_default_providers

__all__ = [
    # Protocols
    "LLMProvider",
    "EmbeddingProvider",
    # Data types
    "ModelInfo",
    "EmbeddingModelInfo",
    "LLMMessage",
    "LLMResponse",
    "EmbeddingResponse",
    # LLM Providers
    "OpenAILLMProvider",
    "AnthropicLLMProvider",
    # Embedding Providers
    "OpenAIEmbeddingProvider",
    "SentenceTransformersEmbeddingProvider",
    # Registry
    "ProviderRegistry",
    "register_default_providers",
    # Utilities
    "is_retryable_api_error",
]
