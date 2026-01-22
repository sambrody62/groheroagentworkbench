"""Tests for embedding provider implementations."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from research_agents.core.exceptions import EmbeddingError
from research_agents.providers import (
    EmbeddingModelInfo,
    EmbeddingProvider,
    EmbeddingResponse,
    OpenAIEmbeddingProvider,
)
from research_agents.providers.embedding.openai import (
    _OPENAI_EMBEDDING_MODELS,
    get_available_models,
)

# =============================================================================
# OpenAI Embedding Provider Tests
# =============================================================================


class TestOpenAIEmbeddingProvider:
    """Tests for OpenAIEmbeddingProvider."""

    @patch("research_agents.providers.embedding.openai.get_settings")
    @patch("research_agents.providers.embedding.openai.AsyncOpenAI")
    def test_init_with_valid_model(self, mock_client: MagicMock, mock_settings: MagicMock) -> None:
        """Provider initializes with valid model."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test-key"

        provider = OpenAIEmbeddingProvider("text-embedding-3-small")

        assert provider.model_info.model == "text-embedding-3-small"
        assert provider.model_info.provider == "openai"
        assert provider.dimensions == 1536
        mock_client.assert_called_once_with(api_key="sk-test-key")

    @patch("research_agents.providers.embedding.openai.get_settings")
    def test_init_with_invalid_model(self, mock_settings: MagicMock) -> None:
        """Provider raises ValueError for unknown model."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test-key"

        with pytest.raises(ValueError, match="Unknown OpenAI embedding model"):
            OpenAIEmbeddingProvider("unknown-embedding-model")

    @patch("research_agents.providers.embedding.openai.get_settings")
    def test_init_without_api_key(self, mock_settings: MagicMock) -> None:
        """Provider raises EmbeddingError when API key is missing."""
        mock_settings.return_value.get_openai_key.return_value = None

        with pytest.raises(EmbeddingError, match="API key not configured"):
            OpenAIEmbeddingProvider("text-embedding-3-small")

    @patch("research_agents.providers.embedding.openai.get_settings")
    @patch("research_agents.providers.embedding.openai.AsyncOpenAI")
    def test_init_with_explicit_api_key(
        self, mock_client: MagicMock, mock_settings: MagicMock
    ) -> None:
        """Provider uses explicit API key over settings."""
        mock_settings.return_value.get_openai_key.return_value = "settings-key"

        OpenAIEmbeddingProvider("text-embedding-3-small", api_key="explicit-key")

        mock_client.assert_called_once_with(api_key="explicit-key")

    @patch("research_agents.providers.embedding.openai.get_settings")
    @patch("research_agents.providers.embedding.openai.AsyncOpenAI")
    def test_model_info_property(self, mock_client: MagicMock, mock_settings: MagicMock) -> None:
        """model_info returns correct metadata."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test"

        provider = OpenAIEmbeddingProvider("text-embedding-3-large")
        info = provider.model_info

        assert isinstance(info, EmbeddingModelInfo)
        assert info.model == "text-embedding-3-large"
        assert info.provider == "openai"
        assert info.dimensions == 3072
        assert info.max_tokens == 8191
        assert info.supports_batching is True

    @patch("research_agents.providers.embedding.openai.get_settings")
    @patch("research_agents.providers.embedding.openai.AsyncOpenAI")
    def test_dimensions_property(self, mock_client: MagicMock, mock_settings: MagicMock) -> None:
        """dimensions property returns correct value."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test"

        provider = OpenAIEmbeddingProvider("text-embedding-3-small")
        assert provider.dimensions == 1536

        provider_large = OpenAIEmbeddingProvider("text-embedding-3-large")
        assert provider_large.dimensions == 3072

    @patch("research_agents.providers.embedding.openai.get_settings")
    @patch("research_agents.providers.embedding.openai.AsyncOpenAI")
    def test_implements_protocol(self, mock_client: MagicMock, mock_settings: MagicMock) -> None:
        """Provider implements EmbeddingProvider protocol."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test"

        provider = OpenAIEmbeddingProvider("text-embedding-3-small")

        assert isinstance(provider, EmbeddingProvider)

    @pytest.mark.asyncio
    @patch("research_agents.providers.embedding.openai.get_settings")
    @patch("research_agents.providers.embedding.openai.AsyncOpenAI")
    async def test_embed_single_text(
        self, mock_client_class: MagicMock, mock_settings: MagicMock
    ) -> None:
        """embed returns embedding vector for single text."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test"

        # Mock the response
        mock_embedding_data = MagicMock()
        mock_embedding_data.index = 0
        mock_embedding_data.embedding = [0.1, 0.2, 0.3] * 512  # 1536 dims

        mock_response = MagicMock()
        mock_response.data = [mock_embedding_data]
        mock_response.usage = MagicMock(total_tokens=10)

        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)
        mock_client_class.return_value = mock_client

        provider = OpenAIEmbeddingProvider("text-embedding-3-small")
        embedding = await provider.embed("Hello, world!")

        assert isinstance(embedding, list)
        assert len(embedding) == 1536
        assert all(isinstance(x, float) for x in embedding)

    @pytest.mark.asyncio
    @patch("research_agents.providers.embedding.openai.get_settings")
    @patch("research_agents.providers.embedding.openai.AsyncOpenAI")
    async def test_embed_batch_success(
        self, mock_client_class: MagicMock, mock_settings: MagicMock
    ) -> None:
        """embed_batch returns embeddings for multiple texts."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test"

        # Mock the response with multiple embeddings
        mock_embeddings = []
        for i in range(3):
            mock_data = MagicMock()
            mock_data.index = i
            mock_data.embedding = [0.1 * (i + 1)] * 1536
            mock_embeddings.append(mock_data)

        mock_response = MagicMock()
        mock_response.data = mock_embeddings
        mock_response.usage = MagicMock(total_tokens=30)

        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)
        mock_client_class.return_value = mock_client

        provider = OpenAIEmbeddingProvider("text-embedding-3-small")
        response = await provider.embed_batch(["text1", "text2", "text3"])

        assert isinstance(response, EmbeddingResponse)
        assert len(response.embeddings) == 3
        assert response.total_tokens == 30
        assert response.model == "text-embedding-3-small"
        assert response.latency_ms > 0

    @pytest.mark.asyncio
    @patch("research_agents.providers.embedding.openai.get_settings")
    @patch("research_agents.providers.embedding.openai.AsyncOpenAI")
    async def test_embed_batch_empty_list(
        self, mock_client_class: MagicMock, mock_settings: MagicMock
    ) -> None:
        """embed_batch returns empty response for empty input."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test"

        mock_client = MagicMock()
        mock_client_class.return_value = mock_client

        provider = OpenAIEmbeddingProvider("text-embedding-3-small")
        response = await provider.embed_batch([])

        assert isinstance(response, EmbeddingResponse)
        assert response.embeddings == []
        assert response.total_tokens == 0
        assert response.latency_ms == 0.0
        # Verify API was not called
        mock_client.embeddings.create.assert_not_called()

    @pytest.mark.asyncio
    @patch("research_agents.providers.embedding.openai.get_settings")
    @patch("research_agents.providers.embedding.openai.AsyncOpenAI")
    async def test_embed_batch_with_batching(
        self, mock_client_class: MagicMock, mock_settings: MagicMock
    ) -> None:
        """embed_batch handles large inputs with batching."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test"

        # Create mock responses for 2 batches
        def create_batch_response(batch_size: int, start_idx: int) -> MagicMock:
            mock_embeddings = []
            for i in range(batch_size):
                mock_data = MagicMock()
                mock_data.index = i
                mock_data.embedding = [0.1] * 1536
                mock_embeddings.append(mock_data)
            mock_response = MagicMock()
            mock_response.data = mock_embeddings
            mock_response.usage = MagicMock(total_tokens=batch_size * 10)
            return mock_response

        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(
            side_effect=[
                create_batch_response(3, 0),  # First batch
                create_batch_response(2, 3),  # Second batch
            ]
        )
        mock_client_class.return_value = mock_client

        provider = OpenAIEmbeddingProvider("text-embedding-3-small")
        texts = [f"text{i}" for i in range(5)]
        response = await provider.embed_batch(texts, batch_size=3)

        assert len(response.embeddings) == 5
        assert response.total_tokens == 50  # 30 + 20
        assert mock_client.embeddings.create.call_count == 2

    @pytest.mark.asyncio
    @patch("research_agents.providers.embedding.openai.get_settings")
    @patch("research_agents.providers.embedding.openai.AsyncOpenAI")
    async def test_embed_batch_maintains_order(
        self, mock_client_class: MagicMock, mock_settings: MagicMock
    ) -> None:
        """embed_batch maintains order even if API returns out of order."""
        mock_settings.return_value.get_openai_key.return_value = "sk-test"

        # Return embeddings out of order
        mock_embeddings = [
            MagicMock(index=2, embedding=[0.3] * 1536),
            MagicMock(index=0, embedding=[0.1] * 1536),
            MagicMock(index=1, embedding=[0.2] * 1536),
        ]

        mock_response = MagicMock()
        mock_response.data = mock_embeddings
        mock_response.usage = MagicMock(total_tokens=30)

        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)
        mock_client_class.return_value = mock_client

        provider = OpenAIEmbeddingProvider("text-embedding-3-small")
        response = await provider.embed_batch(["a", "b", "c"])

        # Verify order is correct (sorted by index)
        assert response.embeddings[0][0] == 0.1  # index 0
        assert response.embeddings[1][0] == 0.2  # index 1
        assert response.embeddings[2][0] == 0.3  # index 2


class TestOpenAIEmbeddingModels:
    """Tests for OpenAI embedding model registry."""

    def test_available_models_not_empty(self) -> None:
        """get_available_models returns non-empty list."""
        models = get_available_models()
        assert len(models) > 0
        assert "text-embedding-3-small" in models
        assert "text-embedding-3-large" in models
        assert "text-embedding-ada-002" in models

    def test_model_info_has_required_fields(self) -> None:
        """All registered models have required fields."""
        for model_name, info in _OPENAI_EMBEDDING_MODELS.items():
            assert info.provider == "openai"
            assert info.model == model_name
            assert info.dimensions > 0
            assert info.max_tokens > 0
            assert info.supports_batching is True

    def test_text_embedding_3_small_dimensions(self) -> None:
        """text-embedding-3-small has correct dimensions."""
        info = _OPENAI_EMBEDDING_MODELS["text-embedding-3-small"]
        assert info.dimensions == 1536

    def test_text_embedding_3_large_dimensions(self) -> None:
        """text-embedding-3-large has correct dimensions."""
        info = _OPENAI_EMBEDDING_MODELS["text-embedding-3-large"]
        assert info.dimensions == 3072


# =============================================================================
# SentenceTransformers Embedding Provider Tests
# =============================================================================


class TestSentenceTransformersEmbeddingProvider:
    """Tests for SentenceTransformersEmbeddingProvider."""

    @patch("research_agents.providers.embedding.sentence_transformers._load_model")
    def test_init_with_known_model(self, mock_load: MagicMock) -> None:
        """Provider initializes with known model from registry."""
        from research_agents.providers import SentenceTransformersEmbeddingProvider

        provider = SentenceTransformersEmbeddingProvider("all-MiniLM-L6-v2")

        assert provider.model_info.model == "all-MiniLM-L6-v2"
        assert provider.model_info.provider == "sentence-transformers"
        assert provider.dimensions == 384
        # Model should not be loaded until first use
        mock_load.assert_not_called()

    @patch("research_agents.providers.embedding.sentence_transformers._load_model")
    def test_init_with_unknown_model_warns(self, mock_load: MagicMock) -> None:
        """Provider logs warning for unknown model but still works."""
        from research_agents.providers import SentenceTransformersEmbeddingProvider

        with patch(
            "research_agents.providers.embedding.sentence_transformers.logger"
        ) as mock_logger:
            provider = SentenceTransformersEmbeddingProvider("custom/my-model")

            mock_logger.warning.assert_called_once()
            assert "not in registry" in str(mock_logger.warning.call_args)

        assert provider.model_info.model == "custom/my-model"
        assert provider.dimensions == 384  # Default

    @patch("research_agents.providers.embedding.sentence_transformers._load_model")
    def test_model_info_property(self, mock_load: MagicMock) -> None:
        """model_info returns correct metadata."""
        from research_agents.providers import SentenceTransformersEmbeddingProvider

        provider = SentenceTransformersEmbeddingProvider("all-mpnet-base-v2")
        info = provider.model_info

        assert info.model == "all-mpnet-base-v2"
        assert info.provider == "sentence-transformers"
        assert info.dimensions == 768
        assert info.max_tokens == 384
        assert info.cost_per_1k_tokens is None  # Local, no cost

    @patch("research_agents.providers.embedding.sentence_transformers._load_model")
    def test_implements_protocol(self, mock_load: MagicMock) -> None:
        """Provider implements EmbeddingProvider protocol."""
        from research_agents.providers import (
            EmbeddingProvider,
            SentenceTransformersEmbeddingProvider,
        )

        provider = SentenceTransformersEmbeddingProvider("all-MiniLM-L6-v2")
        assert isinstance(provider, EmbeddingProvider)

    @pytest.mark.asyncio
    @patch("research_agents.providers.embedding.sentence_transformers._load_model")
    async def test_embed_single_text(self, mock_load: MagicMock) -> None:
        """embed returns embedding vector for single text."""
        import numpy as np

        from research_agents.providers import SentenceTransformersEmbeddingProvider

        # Mock the model's encode method
        mock_model = MagicMock()
        mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3] * 128])  # 384 dims
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_load.return_value = mock_model

        provider = SentenceTransformersEmbeddingProvider("all-MiniLM-L6-v2")
        embedding = await provider.embed("Hello, world!")

        assert isinstance(embedding, list)
        assert len(embedding) == 384
        mock_model.encode.assert_called_once()

    @pytest.mark.asyncio
    @patch("research_agents.providers.embedding.sentence_transformers._load_model")
    async def test_embed_batch_success(self, mock_load: MagicMock) -> None:
        """embed_batch returns embeddings for multiple texts."""
        import numpy as np

        from research_agents.providers import SentenceTransformersEmbeddingProvider

        mock_model = MagicMock()
        mock_model.encode.return_value = np.array(
            [
                [0.1] * 384,
                [0.2] * 384,
                [0.3] * 384,
            ]
        )
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_load.return_value = mock_model

        provider = SentenceTransformersEmbeddingProvider("all-MiniLM-L6-v2")
        response = await provider.embed_batch(["text1", "text2", "text3"])

        assert len(response.embeddings) == 3
        assert response.model == "all-MiniLM-L6-v2"
        assert response.latency_ms > 0

    @pytest.mark.asyncio
    @patch("research_agents.providers.embedding.sentence_transformers._load_model")
    async def test_embed_batch_empty_list(self, mock_load: MagicMock) -> None:
        """embed_batch returns empty response for empty input."""
        from research_agents.providers import SentenceTransformersEmbeddingProvider

        provider = SentenceTransformersEmbeddingProvider("all-MiniLM-L6-v2")
        response = await provider.embed_batch([])

        assert response.embeddings == []
        assert response.total_tokens == 0
        mock_load.assert_not_called()

    @patch("research_agents.providers.embedding.sentence_transformers._load_model")
    def test_lazy_model_loading(self, mock_load: MagicMock) -> None:
        """Model is only loaded on first embed call."""
        from research_agents.providers import SentenceTransformersEmbeddingProvider

        provider = SentenceTransformersEmbeddingProvider("all-MiniLM-L6-v2")

        # Model not loaded yet
        mock_load.assert_not_called()

        # Access internal method to trigger load
        mock_model = MagicMock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_load.return_value = mock_model

        _ = provider._get_model()

        # Now model is loaded
        mock_load.assert_called_once_with("all-MiniLM-L6-v2")


class TestSentenceTransformersModels:
    """Tests for SentenceTransformers model registry."""

    def test_available_models_not_empty(self) -> None:
        """get_available_models returns non-empty list."""
        from research_agents.providers.embedding.sentence_transformers import (
            get_available_models,
        )

        models = get_available_models()
        assert len(models) > 0
        assert "all-MiniLM-L6-v2" in models
        assert "all-mpnet-base-v2" in models

    def test_model_info_has_required_fields(self) -> None:
        """All registered models have required fields."""
        from research_agents.providers.embedding.sentence_transformers import (
            _SENTENCE_TRANSFORMER_MODELS,
        )

        for model_name, info in _SENTENCE_TRANSFORMER_MODELS.items():
            assert info.provider == "sentence-transformers"
            assert info.model == model_name
            assert info.dimensions > 0
            assert info.max_tokens > 0
            assert info.cost_per_1k_tokens is None  # Local models have no API cost
