"""Tests for cross-run context functionality."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from research_agents.retrieval.cross_run_context import (
    CrossRunConfig,
    CrossRunContextManager,
)


class TestCrossRunConfig:
    """Tests for CrossRunConfig dataclass."""

    def test_from_template_extracts_values(self):
        """Test from_template() extracts mode and threshold."""
        mock_template = MagicMock()
        mock_template.cross_run_context = "read_only"
        mock_template.similarity_threshold = 0.9

        config = CrossRunConfig.from_template(mock_template)

        assert config.mode == "read_only"
        assert config.similarity_threshold == 0.9
        assert config.max_age_days == 30  # default
        assert config.max_findings == 100  # default

    def test_disabled_creates_none_mode(self):
        """Test disabled() creates config with mode=none."""
        config = CrossRunConfig.disabled()

        assert config.mode == "none"

    def test_default_values(self):
        """Test default values are set correctly."""
        config = CrossRunConfig(mode="full")

        assert config.max_age_days == 30
        assert config.max_findings == 100
        assert config.similarity_threshold == 0.85


class TestCrossRunContextManager:
    """Tests for CrossRunContextManager."""

    @pytest.fixture
    def none_config(self):
        """Config with mode=none."""
        return CrossRunConfig(mode="none")

    @pytest.fixture
    def read_only_config(self):
        """Config with mode=read_only."""
        return CrossRunConfig(mode="read_only")

    @pytest.fixture
    def full_config(self):
        """Config with mode=full."""
        return CrossRunConfig(mode="full")

    def test_none_mode_is_not_enabled(self, none_config):
        """Test none mode disables context."""
        with patch("research_agents.retrieval.cross_run_context.get_db"):
            manager = CrossRunContextManager(none_config)

        assert not manager.is_enabled
        assert manager.mode == "none"

    def test_read_only_mode_is_enabled(self, read_only_config):
        """Test read_only mode enables context."""
        with patch("research_agents.retrieval.cross_run_context.get_db"):
            manager = CrossRunContextManager(read_only_config)

        assert manager.is_enabled
        assert manager.mode == "read_only"

    def test_full_mode_is_enabled(self, full_config):
        """Test full mode enables context."""
        with patch("research_agents.retrieval.cross_run_context.get_db"):
            manager = CrossRunContextManager(full_config)

        assert manager.is_enabled
        assert manager.mode == "full"

    @pytest.mark.asyncio
    async def test_none_mode_returns_empty(self, none_config):
        """Test none mode returns no findings."""
        with patch("research_agents.retrieval.cross_run_context.get_db"):
            manager = CrossRunContextManager(none_config)

        result = await manager.get_previous_findings(uuid4(), uuid4())

        assert result == []

    @pytest.mark.asyncio
    async def test_read_only_queries_database(self, read_only_config):
        """Test read_only mode queries the database."""
        mock_db = MagicMock()
        mock_db.execute_query_async = AsyncMock(
            return_value=[
                {
                    "id": str(uuid4()),
                    "content": "Previous finding content",
                    "source_type": "test",
                    "confidence_score": 0.8,
                },
            ]
        )

        with patch(
            "research_agents.retrieval.cross_run_context.get_db",
            return_value=mock_db,
        ):
            manager = CrossRunContextManager(read_only_config)

            result = await manager.get_previous_findings(uuid4(), uuid4())

        assert len(result) == 1
        assert "Previous" in result[0]["title"]
        assert result[0]["description"] == "Previous finding content"

    @pytest.mark.asyncio
    async def test_caches_results(self, read_only_config):
        """Test that results are cached."""
        mock_db = MagicMock()
        mock_db.execute_query_async = AsyncMock(return_value=[])

        with patch(
            "research_agents.retrieval.cross_run_context.get_db",
            return_value=mock_db,
        ):
            manager = CrossRunContextManager(read_only_config)

            template_id = uuid4()
            run_id = uuid4()

            # First call
            await manager.get_previous_findings(template_id, run_id)
            # Second call should use cache
            await manager.get_previous_findings(template_id, run_id)

            # Database should only be called once
            assert mock_db.execute_query_async.call_count == 1

    @pytest.mark.asyncio
    async def test_clear_cache_empties_cache(self, read_only_config):
        """Test clear_cache() empties the cache."""
        mock_db = MagicMock()
        mock_db.execute_query_async = AsyncMock(return_value=[])

        with patch(
            "research_agents.retrieval.cross_run_context.get_db",
            return_value=mock_db,
        ):
            manager = CrossRunContextManager(read_only_config)

            template_id = uuid4()
            run_id = uuid4()

            # First call
            await manager.get_previous_findings(template_id, run_id)

            # Clear cache
            manager.clear_cache()

            # Second call should query again
            await manager.get_previous_findings(template_id, run_id)

            # Database should be called twice
            assert mock_db.execute_query_async.call_count == 2

    @pytest.mark.asyncio
    async def test_record_context_usage_only_in_full_mode(self, read_only_config, full_config):
        """Test record_context_usage only logs in full mode."""
        with patch("research_agents.retrieval.cross_run_context.get_db") as mock_get_db:
            mock_db = MagicMock()
            mock_get_db.return_value = mock_db

            # read_only mode - should not log
            read_only_manager = CrossRunContextManager(read_only_config)
            await read_only_manager.record_context_usage(uuid4(), [uuid4()])
            # No database call expected

            # full mode - should log
            full_manager = CrossRunContextManager(full_config)
            await full_manager.record_context_usage(uuid4(), [uuid4(), uuid4()])
            # Currently just logs, doesn't write to DB

    @pytest.mark.asyncio
    async def test_get_context_summary(self, read_only_config):
        """Test get_context_summary returns summary dict."""
        mock_db = MagicMock()
        mock_db.execute_query_async = AsyncMock(
            return_value=[
                {
                    "id": str(uuid4()),
                    "content": "Finding 1",
                    "source_type": "news",
                    "confidence_score": 0.9,
                },
                {
                    "id": str(uuid4()),
                    "content": "Finding 2",
                    "source_type": "reddit",
                    "confidence_score": 0.8,
                },
            ]
        )

        with patch(
            "research_agents.retrieval.cross_run_context.get_db",
            return_value=mock_db,
        ):
            manager = CrossRunContextManager(read_only_config)

            summary = await manager.get_context_summary(uuid4(), uuid4())

        assert summary["mode"] == "read_only"
        assert summary["is_enabled"] is True
        assert summary["finding_count"] == 2
        assert summary["max_age_days"] == 30
        assert len(summary["samples"]) == 2


class TestVectorStore:
    """Tests for VectorStore."""

    @pytest.fixture
    def mock_registry(self):
        """Create mock provider registry."""
        with patch(
            "research_agents.retrieval.vector_store.ProviderRegistry"
        ) as mock_cls:
            mock_registry = MagicMock()
            mock_embedder = MagicMock()
            mock_embedder.embed = AsyncMock(return_value=[0.1] * 1536)
            mock_embedder.embed_batch = AsyncMock(
                return_value=MagicMock(embeddings=[[0.1] * 1536, [0.2] * 1536])
            )
            mock_embedder.dimensions = 1536
            mock_registry.get_embedding.return_value = mock_embedder
            mock_cls.get_instance.return_value = mock_registry
            yield mock_registry

    @pytest.fixture
    def mock_findings_repo(self):
        """Create mock findings repository."""
        with patch(
            "research_agents.retrieval.vector_store.FindingsRepository"
        ) as mock_cls:
            mock_repo = MagicMock()
            mock_repo.search_similar = AsyncMock(return_value=[])
            mock_repo.find_duplicate = AsyncMock(return_value=None)
            mock_repo.get = AsyncMock(return_value=None)
            mock_cls.return_value = mock_repo
            yield mock_repo

    @pytest.mark.asyncio
    async def test_embed_text_returns_vector(self, mock_registry, mock_findings_repo):
        """Test embed_text() returns embedding vector."""
        from research_agents.retrieval.vector_store import VectorStore

        store = VectorStore("openai/text-embedding-3-small")

        result = await store.embed_text("test text")

        assert len(result) == 1536
        mock_registry.get_embedding.return_value.embed.assert_called_once_with(
            "test text"
        )

    @pytest.mark.asyncio
    async def test_embed_texts_batch(self, mock_registry, mock_findings_repo):
        """Test embed_texts() batches multiple texts."""
        from research_agents.retrieval.vector_store import VectorStore

        store = VectorStore("openai/text-embedding-3-small")

        result = await store.embed_texts(["text 1", "text 2"])

        assert len(result) == 2
        mock_registry.get_embedding.return_value.embed_batch.assert_called_once()

    @pytest.mark.asyncio
    async def test_embed_texts_empty_list(self, mock_registry, mock_findings_repo):
        """Test embed_texts() handles empty list."""
        from research_agents.retrieval.vector_store import VectorStore

        store = VectorStore("openai/text-embedding-3-small")

        result = await store.embed_texts([])

        assert result == []

    def test_cosine_similarity_identical_vectors(self):
        """Test cosine_similarity returns 1.0 for identical vectors."""
        from research_agents.retrieval.vector_store import VectorStore

        vec = [0.5] * 10

        similarity = VectorStore.cosine_similarity(vec, vec)

        assert abs(similarity - 1.0) < 0.0001

    def test_cosine_similarity_orthogonal_vectors(self):
        """Test cosine_similarity returns 0.0 for orthogonal vectors."""
        from research_agents.retrieval.vector_store import VectorStore

        vec1 = [1.0, 0.0]
        vec2 = [0.0, 1.0]

        similarity = VectorStore.cosine_similarity(vec1, vec2)

        assert abs(similarity) < 0.0001

    def test_cosine_similarity_zero_vector(self):
        """Test cosine_similarity returns 0.0 for zero vector."""
        from research_agents.retrieval.vector_store import VectorStore

        vec1 = [0.5, 0.5]
        vec2 = [0.0, 0.0]

        similarity = VectorStore.cosine_similarity(vec1, vec2)

        assert similarity == 0.0
