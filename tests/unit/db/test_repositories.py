"""Unit tests for repository implementations."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from research_agents.db.models import (
    AgentRunCreate,
    AgentTemplateUpdate,
)


class TestBaseRepository:
    """Tests for BaseRepository common functionality."""

    @pytest.fixture
    def mock_db(self):
        """Create mock database client."""
        with patch("research_agents.db.client.get_db") as mock:
            client = MagicMock()
            client.execute_query_async = AsyncMock()
            mock.return_value = client
            yield client

    def test_serialize_for_db_converts_uuids(self):
        """Test that UUIDs are converted to strings."""
        from research_agents.db.repositories.base import BaseRepository

        test_uuid = uuid4()
        data = {"id": test_uuid, "name": "test"}

        result = BaseRepository._serialize_for_db(data)

        assert result["id"] == str(test_uuid)
        assert result["name"] == "test"

    def test_serialize_for_db_handles_uuid_lists(self):
        """Test that UUID lists are properly converted."""
        from research_agents.db.repositories.base import BaseRepository

        uuid1, uuid2 = uuid4(), uuid4()
        data = {"ids": [uuid1, uuid2], "strings": ["a", "b"]}

        result = BaseRepository._serialize_for_db(data)

        assert result["ids"] == [str(uuid1), str(uuid2)]
        assert result["strings"] == ["a", "b"]

    def test_serialize_for_db_handles_nested_dicts(self):
        """Test that nested dicts are recursively processed."""
        from research_agents.db.repositories.base import BaseRepository

        nested_uuid = uuid4()
        data = {"outer": {"inner": nested_uuid}}

        result = BaseRepository._serialize_for_db(data)

        assert result["outer"]["inner"] == str(nested_uuid)


class TestTemplateRepository:
    """Tests for TemplateRepository."""

    @pytest.fixture
    def mock_db(self):
        """Create mock database client."""
        with patch("research_agents.db.client.get_db") as mock:
            client = MagicMock()
            client.execute_query_async = AsyncMock()
            mock.return_value = client
            yield client

    @pytest.fixture
    def repo(self, mock_db):
        """Create repository with mocked DB."""
        from research_agents.db.repositories.templates import TemplateRepository

        return TemplateRepository()

    @pytest.fixture
    def sample_template_data(self):
        """Create sample template data for tests."""
        template_id = uuid4()
        return {
            "id": str(template_id),
            "name": "Test Template",
            "description": "Test description",
            "instruction_prompt": "Test prompt",
            "target_persona": None,
            "enabled_tools": ["tavily_search"],
            "negative_constraints": [],
            "embedding_model": "openai/text-embedding-3-small",
            "llm_provider": "openai",
            "llm_model": "gpt-4o",
            "similarity_threshold": 0.85,
            "source_weights": {},
            "max_iterations": 10,
            "cross_run_context": "none",
            "is_active": True,
            "version": 1,
            "created_at": "2024-01-01T00:00:00Z",
            "updated_at": "2024-01-01T00:00:00Z",
        }

    @pytest.mark.asyncio
    async def test_get_returns_template(self, repo, mock_db, sample_template_data):
        """Test get() returns deserialized template."""
        mock_db.execute_query_async.return_value = [sample_template_data]

        result = await repo.get(uuid4())

        assert result is not None
        assert result.name == "Test Template"
        assert result.instruction_prompt == "Test prompt"
        assert result.version == 1

    @pytest.mark.asyncio
    async def test_get_returns_none_when_not_found(self, repo, mock_db):
        """Test get() returns None for missing template."""
        mock_db.execute_query_async.return_value = []

        result = await repo.get(uuid4())

        assert result is None

    @pytest.mark.asyncio
    async def test_update_increments_version(self, repo, mock_db, sample_template_data):
        """Test update() increments version number."""
        template_id = uuid4()
        sample_template_data["id"] = str(template_id)

        # First call returns current template (version 1)
        # Second call returns updated template (version 2)
        updated_data = sample_template_data.copy()
        updated_data["version"] = 2
        updated_data["name"] = "Updated Name"

        mock_db.execute_query_async.side_effect = [
            [sample_template_data],  # get() call
            [updated_data],  # update() call
        ]

        result = await repo.update(
            template_id,
            AgentTemplateUpdate(name="Updated Name"),
        )

        assert result is not None
        assert result.version == 2
        assert result.name == "Updated Name"

    @pytest.mark.asyncio
    async def test_get_active_returns_only_active(self, repo, mock_db, sample_template_data):
        """Test get_active() returns only active templates."""
        mock_db.execute_query_async.return_value = [sample_template_data]

        result = await repo.get_active()

        assert len(result) == 1
        assert result[0].is_active is True

        # Verify the query filtered by is_active
        call_args = mock_db.execute_query_async.call_args
        assert call_args[0][0] == "agent_templates"

    @pytest.mark.asyncio
    async def test_duplicate_creates_new_template(self, repo, mock_db, sample_template_data):
        """Test duplicate() creates a new template from source."""
        source_id = uuid4()
        sample_template_data["id"] = str(source_id)

        new_template_data = sample_template_data.copy()
        new_template_data["id"] = str(uuid4())
        new_template_data["name"] = "Duplicated Template"
        new_template_data["version"] = 1

        mock_db.execute_query_async.side_effect = [
            [sample_template_data],  # get source
            [new_template_data],  # create duplicate
        ]

        result = await repo.duplicate(source_id, "Duplicated Template")

        assert result is not None
        assert result.name == "Duplicated Template"
        assert result.version == 1


class TestRunRepository:
    """Tests for RunRepository."""

    @pytest.fixture
    def mock_db(self):
        """Create mock database client."""
        with patch("research_agents.db.client.get_db") as mock:
            client = MagicMock()
            client.execute_query_async = AsyncMock()
            mock.return_value = client
            yield client

    @pytest.fixture
    def repo(self, mock_db):
        """Create repository with mocked DB."""
        from research_agents.db.repositories.runs import RunRepository

        return RunRepository()

    @pytest.fixture
    def sample_run_data(self):
        """Create sample run data for tests."""
        return {
            "id": str(uuid4()),
            "template_id": str(uuid4()),
            "input_query": "Test query",
            "status": "running",
            "is_test_mode": False,
            "golden_scenario_id": None,
            "cross_run_context": None,
            "parent_run_id": None,
            "error_log": [],
            "total_tokens_used": 0,
            "total_execution_time_ms": None,
            "created_at": "2024-01-01T00:00:00Z",
            "started_at": "2024-01-01T00:00:00Z",
            "completed_at": None,
        }

    @pytest.mark.asyncio
    async def test_create_sets_started_at(self, repo, mock_db, sample_run_data):
        """Test create() sets started_at timestamp."""
        mock_db.execute_query_async.return_value = [sample_run_data]

        create_data = AgentRunCreate(
            template_id=uuid4(),
            input_query="Test query",
        )

        result = await repo.create(create_data)

        assert result is not None
        assert result.started_at is not None

    @pytest.mark.asyncio
    async def test_update_status_sets_completed_at(self, repo, mock_db, sample_run_data):
        """Test update_status() sets completed_at for terminal statuses."""
        run_id = uuid4()
        sample_run_data["id"] = str(run_id)
        sample_run_data["status"] = "completed"
        sample_run_data["completed_at"] = "2024-01-01T01:00:00Z"

        mock_db.execute_query_async.return_value = [sample_run_data]

        result = await repo.update_status(run_id, "completed")

        assert result is not None
        assert result.status == "completed"
        assert result.completed_at is not None

    @pytest.mark.asyncio
    async def test_append_error_adds_to_log(self, repo, mock_db, sample_run_data):
        """Test append_error() adds entry to error_log."""
        run_id = uuid4()
        sample_run_data["id"] = str(run_id)

        # First call: get current run
        # Second call: update with new error
        updated_data = sample_run_data.copy()
        updated_data["error_log"] = [
            {
                "timestamp": "2024-01-01T00:30:00Z",
                "type": "test_error",
                "message": "Test error message",
            }
        ]

        mock_db.execute_query_async.side_effect = [
            [sample_run_data],  # get() call
            [updated_data],  # update() call
        ]

        result = await repo.append_error(
            run_id,
            "test_error",
            "Test error message",
        )

        assert result is not None
        assert len(result.error_log) == 1
        assert result.error_log[0]["type"] == "test_error"


class TestFindingsRepository:
    """Tests for FindingsRepository."""

    @pytest.fixture
    def mock_db(self):
        """Create mock database client."""
        with patch("research_agents.db.client.get_db") as mock:
            client = MagicMock()
            client.execute_query_async = AsyncMock()
            mock.return_value = client
            yield client

    @pytest.fixture
    def repo(self, mock_db):
        """Create repository with mocked DB."""
        from research_agents.db.repositories.findings import FindingsRepository

        return FindingsRepository()

    @pytest.fixture
    def sample_finding_data(self):
        """Create sample finding data for tests."""
        return {
            "id": str(uuid4()),
            "run_id": str(uuid4()),
            "content": "Test finding content",
            "content_hash": "abc123",
            "source_url": "https://example.com",
            "source_type": "news",
            "source_metadata": {},
            "embedding": [0.1] * 1536,
            "embedding_model": "openai/text-embedding-3-small",
            "confidence_score": 0.9,
            "relevance_score": 0.85,
            "is_duplicate": False,
            "duplicate_of": None,
            "extracted_at": "2024-01-01T00:00:00Z",
        }

    @pytest.mark.asyncio
    async def test_create_with_embedding(self, repo, mock_db, sample_finding_data):
        """Test create_with_embedding() includes embedding data."""
        from research_agents.db.repositories.findings import AtomicFindingCreate

        mock_db.execute_query_async.return_value = [sample_finding_data]

        create_data = AtomicFindingCreate(
            run_id=uuid4(),
            content="Test content",
            source_type="news",
        )
        embedding = [0.1] * 1536

        result = await repo.create_with_embedding(
            create_data,
            embedding,
            "openai/text-embedding-3-small",
        )

        assert result is not None
        assert result.embedding_model == "openai/text-embedding-3-small"

    @pytest.mark.asyncio
    async def test_get_by_run_excludes_duplicates(self, repo, mock_db, sample_finding_data):
        """Test get_by_run() excludes duplicates by default."""
        mock_db.execute_query_async.return_value = [sample_finding_data]

        result = await repo.get_by_run(uuid4())

        assert len(result) == 1
        assert result[0].is_duplicate is False


class TestInsightsRepository:
    """Tests for InsightsRepository."""

    @pytest.fixture
    def mock_db(self):
        """Create mock database client."""
        with patch("research_agents.db.client.get_db") as mock:
            client = MagicMock()
            client.execute_query_async = AsyncMock()
            mock.return_value = client
            yield client

    @pytest.fixture
    def repo(self, mock_db):
        """Create repository with mocked DB."""
        from research_agents.db.repositories.insights import InsightsRepository

        return InsightsRepository()

    @pytest.fixture
    def sample_insight_data(self):
        """Create sample insight data for tests."""
        return {
            "id": str(uuid4()),
            "run_id": str(uuid4()),
            "title": "Test Insight",
            "description": "Test description",
            "frequency_score": 1.5,
            "severity": "high",
            "confidence_score": 0.9,
            "evidence_finding_ids": [],
            "evidence_sources": [],
            "embedding": [0.1] * 1536,
            "cluster_id": "cluster_1",
            "created_at": "2024-01-01T00:00:00Z",
        }

    @pytest.mark.asyncio
    async def test_get_high_severity(self, repo, mock_db, sample_insight_data):
        """Test get_high_severity() returns critical and high severity."""
        mock_db.execute_query_async.return_value = [sample_insight_data]

        result = await repo.get_high_severity(uuid4())

        assert len(result) == 1
        assert result[0].severity == "high"

    @pytest.mark.asyncio
    async def test_count_by_severity(self, repo, mock_db):
        """Test count_by_severity() returns severity breakdown."""
        mock_db.execute_query_async.return_value = [
            {"severity": "critical"},
            {"severity": "high"},
            {"severity": "high"},
            {"severity": "medium"},
        ]

        result = await repo.count_by_severity(uuid4())

        assert result["critical"] == 1
        assert result["high"] == 2
        assert result["medium"] == 1
        assert result["low"] == 0


class TestExecutionsRepository:
    """Tests for ExecutionsRepository."""

    @pytest.fixture
    def mock_db(self):
        """Create mock database client."""
        with patch("research_agents.db.client.get_db") as mock:
            client = MagicMock()
            client.execute_query_async = AsyncMock()
            mock.return_value = client
            yield client

    @pytest.fixture
    def repo(self, mock_db):
        """Create repository with mocked DB."""
        from research_agents.db.repositories.executions import ExecutionsRepository

        return ExecutionsRepository()

    @pytest.fixture
    def sample_execution_data(self):
        """Create sample execution data for tests."""
        return {
            "id": str(uuid4()),
            "run_id": str(uuid4()),
            "tool_name": "tavily_search",
            "status": "success",
            "input_params": {"query": "test"},
            "output_data": {"results": []},
            "error_message": None,
            "retry_count": 0,
            "started_at": "2024-01-01T00:00:00Z",
            "completed_at": "2024-01-01T00:00:01Z",
            "duration_ms": 1000,
        }

    @pytest.mark.asyncio
    async def test_create_many_from_results(self, repo, mock_db, sample_execution_data):
        """Test create_many_from_results() creates from ToolResult list."""
        mock_db.execute_query_async.return_value = [sample_execution_data]

        tool_results = [
            {
                "tool_name": "tavily_search",
                "status": "success",
                "data": {"results": []},
                "duration_ms": 1000,
            }
        ]

        result = await repo.create_many_from_results(uuid4(), tool_results)

        assert len(result) == 1
        assert result[0].tool_name == "tavily_search"
        assert result[0].status == "success"

    @pytest.mark.asyncio
    async def test_get_summary(self, repo, mock_db, sample_execution_data):
        """Test get_summary() aggregates execution data."""
        mock_db.execute_query_async.return_value = [
            sample_execution_data,
            {
                **sample_execution_data,
                "id": str(uuid4()),
                "tool_name": "firecrawl_scrape",
                "status": "failed",
                "duration_ms": 500,
            },
        ]

        result = await repo.get_summary(uuid4())

        assert result["total_executions"] == 2
        assert result["status_counts"]["success"] == 1
        assert result["status_counts"]["failed"] == 1
        assert result["total_duration_ms"] == 1500
