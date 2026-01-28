"""Unit tests for ExperimentRepository and ExperimentVariantRepository."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from research_agents.db.models import (
    ExperimentCreate,
    ExperimentVariantCreate,
    WinnerRatings,
)


class TestExperimentRepository:
    """Tests for ExperimentRepository."""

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
        from research_agents.db.repositories.experiments import ExperimentRepository

        return ExperimentRepository()

    @pytest.fixture
    def sample_experiment_data(self):
        """Create sample experiment data for tests."""
        experiment_id = uuid4()
        template_id = uuid4()
        return {
            "id": str(experiment_id),
            "name": "Test Experiment",
            "description": "Test description",
            "status": "draft",
            "base_template_id": str(template_id),
            "varied_axis": "M",
            "input_query": "Test research query",
            "golden_scenario_id": None,
            "winner_variant_id": None,
            "winner_ratings": None,
            "created_at": "2024-01-01T00:00:00Z",
            "completed_at": None,
        }

    @pytest.mark.asyncio
    async def test_get_returns_experiment(self, repo, mock_db, sample_experiment_data):
        """Test get() returns deserialized experiment."""
        mock_db.execute_query_async.return_value = [sample_experiment_data]

        result = await repo.get(uuid4())

        assert result is not None
        assert result.name == "Test Experiment"
        assert result.varied_axis == "M"
        assert result.status == "draft"

    @pytest.mark.asyncio
    async def test_get_returns_none_when_not_found(self, repo, mock_db):
        """Test get() returns None for missing experiment."""
        mock_db.execute_query_async.return_value = []

        result = await repo.get(uuid4())

        assert result is None

    @pytest.mark.asyncio
    async def test_create_experiment(self, repo, mock_db, sample_experiment_data):
        """Test create() creates a new experiment."""
        mock_db.execute_query_async.return_value = [sample_experiment_data]

        create_data = ExperimentCreate(
            name="Test Experiment",
            description="Test description",
            base_template_id=uuid4(),
            varied_axis="M",
            input_query="Test research query",
        )

        result = await repo.create(create_data)

        assert result is not None
        assert result.name == "Test Experiment"
        assert result.status == "draft"

    @pytest.mark.asyncio
    async def test_list_experiments_returns_all(self, repo, mock_db, sample_experiment_data):
        """Test list_experiments() returns all experiments when no filter."""
        mock_db.execute_query_async.return_value = [sample_experiment_data]

        result = await repo.list_experiments()

        assert len(result) == 1
        assert result[0].name == "Test Experiment"

    @pytest.mark.asyncio
    async def test_list_experiments_with_status_filter(
        self, repo, mock_db, sample_experiment_data
    ):
        """Test list_experiments() filters by status."""
        sample_experiment_data["status"] = "completed"
        mock_db.execute_query_async.return_value = [sample_experiment_data]

        result = await repo.list_experiments(status="completed")

        assert len(result) == 1
        assert result[0].status == "completed"

    @pytest.mark.asyncio
    async def test_list_experiments_with_axis_filter(
        self, repo, mock_db, sample_experiment_data
    ):
        """Test list_experiments() filters by varied_axis."""
        mock_db.execute_query_async.return_value = [sample_experiment_data]

        result = await repo.list_experiments(varied_axis="M")

        assert len(result) == 1
        assert result[0].varied_axis == "M"

    @pytest.mark.asyncio
    async def test_update_status_sets_status(self, repo, mock_db, sample_experiment_data):
        """Test update_status() changes experiment status."""
        experiment_id = uuid4()
        sample_experiment_data["id"] = str(experiment_id)
        sample_experiment_data["status"] = "running"

        mock_db.execute_query_async.return_value = [sample_experiment_data]

        result = await repo.update_status(experiment_id, "running")

        assert result is not None
        assert result.status == "running"

    @pytest.mark.asyncio
    async def test_update_status_completed_sets_completed_at(
        self, repo, mock_db, sample_experiment_data
    ):
        """Test update_status() sets completed_at when status is 'completed'."""
        experiment_id = uuid4()
        sample_experiment_data["id"] = str(experiment_id)
        sample_experiment_data["status"] = "completed"
        sample_experiment_data["completed_at"] = "2024-01-02T00:00:00Z"

        mock_db.execute_query_async.return_value = [sample_experiment_data]

        result = await repo.update_status(experiment_id, "completed")

        assert result is not None
        assert result.status == "completed"
        assert result.completed_at is not None

    @pytest.mark.asyncio
    async def test_set_winner(self, repo, mock_db, sample_experiment_data):
        """Test set_winner() sets winner_variant_id and ratings."""
        experiment_id = uuid4()
        variant_id = uuid4()
        sample_experiment_data["id"] = str(experiment_id)
        sample_experiment_data["winner_variant_id"] = str(variant_id)
        sample_experiment_data["winner_ratings"] = {
            "actionability": 4,
            "novelty": 3,
            "accuracy": 5,
            "relevance": 4,
            "efficiency": 3,
            "notes": "Good results",
        }
        sample_experiment_data["status"] = "completed"
        sample_experiment_data["completed_at"] = "2024-01-02T00:00:00Z"

        mock_db.execute_query_async.return_value = [sample_experiment_data]

        ratings = WinnerRatings(
            actionability=4,
            novelty=3,
            accuracy=5,
            relevance=4,
            efficiency=3,
            notes="Good results",
        )

        result = await repo.set_winner(experiment_id, variant_id, ratings)

        assert result is not None
        assert result.winner_variant_id == variant_id
        assert result.winner_ratings is not None
        assert result.winner_ratings.actionability == 4
        assert result.status == "completed"

    @pytest.mark.asyncio
    async def test_get_by_name(self, repo, mock_db, sample_experiment_data):
        """Test get_by_name() returns experiment by unique name."""
        mock_db.execute_query_async.return_value = [sample_experiment_data]

        result = await repo.get_by_name("Test Experiment")

        assert result is not None
        assert result.name == "Test Experiment"

    @pytest.mark.asyncio
    async def test_get_by_name_returns_none_when_not_found(self, repo, mock_db):
        """Test get_by_name() returns None for missing name."""
        mock_db.execute_query_async.return_value = []

        result = await repo.get_by_name("Nonexistent")

        assert result is None


class TestExperimentVariantRepository:
    """Tests for ExperimentVariantRepository."""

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
        from research_agents.db.repositories.experiments import ExperimentVariantRepository

        return ExperimentVariantRepository()

    @pytest.fixture
    def sample_variant_data(self):
        """Create sample variant data for tests."""
        variant_id = uuid4()
        experiment_id = uuid4()
        return {
            "id": str(variant_id),
            "experiment_id": str(experiment_id),
            "name": "Control Variant",
            "axis_value": {"model": "gpt-4o"},
            "run_id": None,
            "is_control": True,
            "created_at": "2024-01-01T00:00:00Z",
        }

    @pytest.mark.asyncio
    async def test_get_returns_variant(self, repo, mock_db, sample_variant_data):
        """Test get() returns deserialized variant."""
        mock_db.execute_query_async.return_value = [sample_variant_data]

        result = await repo.get(uuid4())

        assert result is not None
        assert result.name == "Control Variant"
        assert result.is_control is True

    @pytest.mark.asyncio
    async def test_create_variant(self, repo, mock_db, sample_variant_data):
        """Test create() creates a new variant."""
        mock_db.execute_query_async.return_value = [sample_variant_data]

        create_data = ExperimentVariantCreate(
            experiment_id=uuid4(),
            name="Control Variant",
            axis_value={"model": "gpt-4o"},
            is_control=True,
        )

        result = await repo.create(create_data)

        assert result is not None
        assert result.name == "Control Variant"
        assert result.is_control is True

    @pytest.mark.asyncio
    async def test_get_variants_for_experiment(self, repo, mock_db, sample_variant_data):
        """Test get_variants_for_experiment() returns all variants."""
        experiment_id = uuid4()
        sample_variant_data["experiment_id"] = str(experiment_id)

        variant2_data = sample_variant_data.copy()
        variant2_data["id"] = str(uuid4())
        variant2_data["name"] = "Test Variant"
        variant2_data["is_control"] = False

        mock_db.execute_query_async.return_value = [sample_variant_data, variant2_data]

        result = await repo.get_variants_for_experiment(experiment_id)

        assert len(result) == 2
        assert result[0].name == "Control Variant"
        assert result[1].name == "Test Variant"

    @pytest.mark.asyncio
    async def test_get_variants_for_experiment_exclude_control(
        self, repo, mock_db, sample_variant_data
    ):
        """Test get_variants_for_experiment() can exclude control variant."""
        experiment_id = uuid4()
        sample_variant_data["experiment_id"] = str(experiment_id)
        sample_variant_data["is_control"] = False
        sample_variant_data["name"] = "Test Variant"

        mock_db.execute_query_async.return_value = [sample_variant_data]

        result = await repo.get_variants_for_experiment(
            experiment_id, include_control=False
        )

        assert len(result) == 1
        assert result[0].is_control is False

    @pytest.mark.asyncio
    async def test_get_control_variant(self, repo, mock_db, sample_variant_data):
        """Test get_control_variant() returns the control variant."""
        mock_db.execute_query_async.return_value = [sample_variant_data]

        result = await repo.get_control_variant(uuid4())

        assert result is not None
        assert result.is_control is True
        assert result.name == "Control Variant"

    @pytest.mark.asyncio
    async def test_get_control_variant_returns_none_when_not_found(self, repo, mock_db):
        """Test get_control_variant() returns None when no control exists."""
        mock_db.execute_query_async.return_value = []

        result = await repo.get_control_variant(uuid4())

        assert result is None

    @pytest.mark.asyncio
    async def test_link_run(self, repo, mock_db, sample_variant_data):
        """Test link_run() associates a run with a variant."""
        variant_id = uuid4()
        run_id = uuid4()
        sample_variant_data["id"] = str(variant_id)
        sample_variant_data["run_id"] = str(run_id)

        mock_db.execute_query_async.return_value = [sample_variant_data]

        result = await repo.link_run(variant_id, run_id)

        assert result is not None
        assert result.run_id == run_id

    @pytest.mark.asyncio
    async def test_link_run_returns_none_when_not_found(self, repo, mock_db):
        """Test link_run() returns None when variant not found."""
        mock_db.execute_query_async.return_value = []

        result = await repo.link_run(uuid4(), uuid4())

        assert result is None

    @pytest.mark.asyncio
    async def test_get_by_run_id(self, repo, mock_db, sample_variant_data):
        """Test get_by_run_id() returns variant by linked run."""
        run_id = uuid4()
        sample_variant_data["run_id"] = str(run_id)

        mock_db.execute_query_async.return_value = [sample_variant_data]

        result = await repo.get_by_run_id(run_id)

        assert result is not None
        assert result.run_id == run_id

    @pytest.mark.asyncio
    async def test_get_by_run_id_returns_none_when_not_found(self, repo, mock_db):
        """Test get_by_run_id() returns None when no variant found."""
        mock_db.execute_query_async.return_value = []

        result = await repo.get_by_run_id(uuid4())

        assert result is None

    @pytest.mark.asyncio
    async def test_create_many_for_experiment(self, repo, mock_db, sample_variant_data):
        """Test create_many_for_experiment() batch creates variants."""
        experiment_id = uuid4()
        sample_variant_data["experiment_id"] = str(experiment_id)

        variant2_data = sample_variant_data.copy()
        variant2_data["id"] = str(uuid4())
        variant2_data["name"] = "Test Variant"
        variant2_data["is_control"] = False

        mock_db.execute_query_async.return_value = [sample_variant_data, variant2_data]

        variants = [
            ExperimentVariantCreate(
                experiment_id=experiment_id,
                name="Control Variant",
                axis_value={"model": "gpt-4o"},
                is_control=True,
            ),
            ExperimentVariantCreate(
                experiment_id=experiment_id,
                name="Test Variant",
                axis_value={"model": "claude-3-opus"},
                is_control=False,
            ),
        ]

        result = await repo.create_many_for_experiment(variants)

        assert len(result) == 2
