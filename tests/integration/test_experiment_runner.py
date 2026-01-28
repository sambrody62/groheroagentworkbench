"""Integration tests for experiment runner.

Tests the full experiment execution flow with mocked external dependencies.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from research_agents.db.models import (
    Experiment,
    ExperimentVariant,
)
from research_agents.experiments.runner import (
    AXIS_TO_FIELDS,
    ExperimentRunner,
    apply_axis_override,
    execute_experiment,
)


class TestApplyAxisOverride:
    """Unit tests for the axis override helper function."""

    @pytest.fixture
    def sample_template(self) -> MagicMock:
        """Create a mock template with all axis fields."""
        template = MagicMock()
        template.model_dump.return_value = {
            "name": "Test Template",
            "instruction_prompt": "Original prompt",
            "target_persona": "Original persona",
            "enabled_tools": ["tavily_search"],
            "negative_constraints": [],
            "cross_run_context": "none",
            "embedding_model": "openai/text-embedding-3-small",
            "similarity_threshold": 0.85,
            "source_weights": {},
            "llm_provider": "openai",
            "llm_model": "gpt-4o",
            "reranker_model": None,
            "analysis_models": None,
            "finetune_datasets": None,
        }
        return template

    def test_apply_prompt_axis(self, sample_template: MagicMock) -> None:
        """Test applying P (Prompt) axis override."""
        result = apply_axis_override(
            sample_template,
            "P",
            {"instruction_prompt": "New custom prompt"},
        )

        assert result["instruction_prompt"] == "New custom prompt"
        assert result["llm_model"] == "gpt-4o"  # Unchanged

    def test_apply_model_axis(self, sample_template: MagicMock) -> None:
        """Test applying M (Model) axis override."""
        result = apply_axis_override(
            sample_template,
            "M",
            {"llm_provider": "anthropic", "llm_model": "claude-3-5-sonnet"},
        )

        assert result["llm_provider"] == "anthropic"
        assert result["llm_model"] == "claude-3-5-sonnet"
        assert result["instruction_prompt"] == "Original prompt"  # Unchanged

    def test_apply_tools_axis(self, sample_template: MagicMock) -> None:
        """Test applying T (Tools) axis override."""
        result = apply_axis_override(
            sample_template,
            "T",
            {"enabled_tools": ["tavily_search", "firecrawl_scrape"]},
        )

        assert result["enabled_tools"] == ["tavily_search", "firecrawl_scrape"]

    def test_apply_embedding_axis(self, sample_template: MagicMock) -> None:
        """Test applying E (Embedding) axis override."""
        result = apply_axis_override(
            sample_template,
            "E",
            {"embedding_model": "openai/text-embedding-3-large"},
        )

        assert result["embedding_model"] == "openai/text-embedding-3-large"

    def test_axis_to_fields_mapping_complete(self) -> None:
        """Verify all 10 axes have field mappings."""
        expected_axes = {"P", "C", "T", "X", "E", "S", "M", "R", "A", "F"}
        assert set(AXIS_TO_FIELDS.keys()) == expected_axes


class TestExperimentRunner:
    """Integration tests for ExperimentRunner."""

    @pytest.fixture
    def mock_repos(self) -> dict[str, MagicMock]:
        """Create mock repositories for experiment runner."""
        experiments_repo = MagicMock()
        variants_repo = MagicMock()
        templates_repo = MagicMock()
        runs_repo = MagicMock()

        return {
            "experiments": experiments_repo,
            "variants": variants_repo,
            "templates": templates_repo,
            "runs": runs_repo,
        }

    @pytest.fixture
    def sample_experiment(self) -> Experiment:
        """Create a sample experiment."""
        return Experiment(
            id=uuid4(),
            name="Model Comparison Experiment",
            description="Compare GPT-4 vs Claude performance",
            status="draft",
            base_template_id=uuid4(),
            varied_axis="M",
            input_query="Analyze market trends in AI",
            golden_scenario_id=None,
            winner_variant_id=None,
            winner_ratings=None,
            created_at=datetime.now(UTC),
            completed_at=None,
        )

    @pytest.fixture
    def sample_variants(self, sample_experiment: Experiment) -> list[ExperimentVariant]:
        """Create sample variants for the experiment."""
        return [
            ExperimentVariant(
                id=uuid4(),
                experiment_id=sample_experiment.id,
                name="Control (GPT-4o)",
                axis_value={"llm_provider": "openai", "llm_model": "gpt-4o"},
                run_id=None,
                is_control=True,
                created_at=datetime.now(UTC),
            ),
            ExperimentVariant(
                id=uuid4(),
                experiment_id=sample_experiment.id,
                name="Test (Claude)",
                axis_value={"llm_provider": "anthropic", "llm_model": "claude-3-5-sonnet"},
                run_id=None,
                is_control=False,
                created_at=datetime.now(UTC),
            ),
        ]

    @pytest.fixture
    def sample_template(self) -> MagicMock:
        """Create a mock agent template."""
        template = MagicMock()
        template.id = uuid4()
        template.name = "Base Template"
        template.model_dump.return_value = {
            "name": "Base Template",
            "instruction_prompt": "Extract key facts",
            "target_persona": None,
            "enabled_tools": ["mock_search"],
            "negative_constraints": [],
            "cross_run_context": "none",
            "embedding_model": "openai/text-embedding-3-small",
            "similarity_threshold": 0.85,
            "source_weights": {},
            "llm_provider": "openai",
            "llm_model": "gpt-4o",
            "reranker_model": None,
            "analysis_models": None,
            "finetune_datasets": None,
        }
        return template

    @pytest.mark.asyncio
    async def test_execute_experiment_validates_experiment_exists(
        self,
        mock_repos: dict[str, MagicMock],
    ) -> None:
        """Runner should raise ValueError if experiment not found."""
        with (
            patch(
                "research_agents.experiments.runner.get_experiments_repo",
                return_value=mock_repos["experiments"],
            ),
            patch(
                "research_agents.experiments.runner.get_experiment_variants_repo",
                return_value=mock_repos["variants"],
            ),
            patch(
                "research_agents.experiments.runner.get_templates_repo",
                return_value=mock_repos["templates"],
            ),
            patch(
                "research_agents.experiments.runner.get_runs_repo",
                return_value=mock_repos["runs"],
            ),
        ):
            mock_repos["experiments"].get = AsyncMock(return_value=None)

            runner = ExperimentRunner()

            with pytest.raises(ValueError, match="not found"):
                await runner.execute_experiment(uuid4())

    @pytest.mark.asyncio
    async def test_execute_experiment_validates_base_template(
        self,
        mock_repos: dict[str, MagicMock],
        sample_experiment: Experiment,
    ) -> None:
        """Runner should raise ValueError if base template is missing."""
        sample_experiment.base_template_id = None

        with (
            patch(
                "research_agents.experiments.runner.get_experiments_repo",
                return_value=mock_repos["experiments"],
            ),
            patch(
                "research_agents.experiments.runner.get_experiment_variants_repo",
                return_value=mock_repos["variants"],
            ),
            patch(
                "research_agents.experiments.runner.get_templates_repo",
                return_value=mock_repos["templates"],
            ),
            patch(
                "research_agents.experiments.runner.get_runs_repo",
                return_value=mock_repos["runs"],
            ),
        ):
            mock_repos["experiments"].get = AsyncMock(return_value=sample_experiment)

            runner = ExperimentRunner()

            with pytest.raises(ValueError, match="no base template"):
                await runner.execute_experiment(sample_experiment.id)

    @pytest.mark.asyncio
    async def test_execute_experiment_validates_variants_exist(
        self,
        mock_repos: dict[str, MagicMock],
        sample_experiment: Experiment,
        sample_template: MagicMock,
    ) -> None:
        """Runner should raise ValueError if no variants exist."""
        with (
            patch(
                "research_agents.experiments.runner.get_experiments_repo",
                return_value=mock_repos["experiments"],
            ),
            patch(
                "research_agents.experiments.runner.get_experiment_variants_repo",
                return_value=mock_repos["variants"],
            ),
            patch(
                "research_agents.experiments.runner.get_templates_repo",
                return_value=mock_repos["templates"],
            ),
            patch(
                "research_agents.experiments.runner.get_runs_repo",
                return_value=mock_repos["runs"],
            ),
        ):
            mock_repos["experiments"].get = AsyncMock(return_value=sample_experiment)
            mock_repos["templates"].get = AsyncMock(return_value=sample_template)
            mock_repos["variants"].get_variants_for_experiment = AsyncMock(
                return_value=[]
            )

            runner = ExperimentRunner()

            with pytest.raises(ValueError, match="no variants"):
                await runner.execute_experiment(sample_experiment.id)

    @pytest.mark.asyncio
    async def test_execute_experiment_runs_control_first(
        self,
        mock_repos: dict[str, MagicMock],
        sample_experiment: Experiment,
        sample_variants: list[ExperimentVariant],
        sample_template: MagicMock,
        mock_tools_registered: None,
    ) -> None:
        """Runner should execute control variant before test variants."""
        # Reverse order to ensure sorting works
        reversed_variants = list(reversed(sample_variants))

        # Track execution order
        execution_order: list[str] = []

        def track_variant_start(variant: Any) -> None:
            execution_order.append(variant.name)

        # Mock graph that just tracks calls
        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={"status": "completed"})

        with (
            patch(
                "research_agents.experiments.runner.get_experiments_repo",
                return_value=mock_repos["experiments"],
            ),
            patch(
                "research_agents.experiments.runner.get_experiment_variants_repo",
                return_value=mock_repos["variants"],
            ),
            patch(
                "research_agents.experiments.runner.get_templates_repo",
                return_value=mock_repos["templates"],
            ),
            patch(
                "research_agents.experiments.runner.get_runs_repo",
                return_value=mock_repos["runs"],
            ),
            patch(
                "research_agents.experiments.runner.build_research_graph",
                return_value=mock_graph,
            ),
        ):
            mock_repos["experiments"].get = AsyncMock(return_value=sample_experiment)
            mock_repos["experiments"].update_status = AsyncMock(
                return_value=sample_experiment
            )
            mock_repos["templates"].get = AsyncMock(return_value=sample_template)
            mock_repos["variants"].get_variants_for_experiment = AsyncMock(
                return_value=reversed_variants
            )
            mock_repos["variants"].link_run = AsyncMock(return_value=None)
            mock_repos["runs"].create = AsyncMock(
                return_value=MagicMock(id=uuid4())
            )

            runner = ExperimentRunner()
            await runner.execute_experiment(
                sample_experiment.id,
                on_variant_start=track_variant_start,
            )

            # Control variant should be first
            assert execution_order[0] == "Control (GPT-4o)"
            assert execution_order[1] == "Test (Claude)"

    @pytest.mark.asyncio
    async def test_execute_experiment_links_runs_to_variants(
        self,
        mock_repos: dict[str, MagicMock],
        sample_experiment: Experiment,
        sample_variants: list[ExperimentVariant],
        sample_template: MagicMock,
        mock_tools_registered: None,
    ) -> None:
        """Runner should link created runs back to variants."""
        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={"status": "completed"})

        run_ids = [uuid4(), uuid4()]
        run_id_iter = iter(run_ids)

        def create_run_mock(*args: Any, **kwargs: Any) -> MagicMock:
            run = MagicMock()
            run.id = next(run_id_iter)
            return run

        with (
            patch(
                "research_agents.experiments.runner.get_experiments_repo",
                return_value=mock_repos["experiments"],
            ),
            patch(
                "research_agents.experiments.runner.get_experiment_variants_repo",
                return_value=mock_repos["variants"],
            ),
            patch(
                "research_agents.experiments.runner.get_templates_repo",
                return_value=mock_repos["templates"],
            ),
            patch(
                "research_agents.experiments.runner.get_runs_repo",
                return_value=mock_repos["runs"],
            ),
            patch(
                "research_agents.experiments.runner.build_research_graph",
                return_value=mock_graph,
            ),
        ):
            mock_repos["experiments"].get = AsyncMock(return_value=sample_experiment)
            mock_repos["experiments"].update_status = AsyncMock(
                return_value=sample_experiment
            )
            mock_repos["templates"].get = AsyncMock(return_value=sample_template)
            mock_repos["variants"].get_variants_for_experiment = AsyncMock(
                return_value=sample_variants
            )
            mock_repos["variants"].link_run = AsyncMock(return_value=None)
            mock_repos["runs"].create = AsyncMock(side_effect=create_run_mock)

            runner = ExperimentRunner()
            await runner.execute_experiment(sample_experiment.id)

            # Verify link_run was called for each variant
            assert mock_repos["variants"].link_run.call_count == 2

            # Verify run IDs were linked correctly
            link_calls = mock_repos["variants"].link_run.call_args_list
            linked_run_ids = [call[0][1] for call in link_calls]
            assert linked_run_ids == run_ids

    @pytest.mark.asyncio
    async def test_execute_experiment_updates_status_to_running(
        self,
        mock_repos: dict[str, MagicMock],
        sample_experiment: Experiment,
        sample_variants: list[ExperimentVariant],
        sample_template: MagicMock,
        mock_tools_registered: None,
    ) -> None:
        """Runner should update experiment status to 'running' at start."""
        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={"status": "completed"})

        with (
            patch(
                "research_agents.experiments.runner.get_experiments_repo",
                return_value=mock_repos["experiments"],
            ),
            patch(
                "research_agents.experiments.runner.get_experiment_variants_repo",
                return_value=mock_repos["variants"],
            ),
            patch(
                "research_agents.experiments.runner.get_templates_repo",
                return_value=mock_repos["templates"],
            ),
            patch(
                "research_agents.experiments.runner.get_runs_repo",
                return_value=mock_repos["runs"],
            ),
            patch(
                "research_agents.experiments.runner.build_research_graph",
                return_value=mock_graph,
            ),
        ):
            mock_repos["experiments"].get = AsyncMock(return_value=sample_experiment)
            mock_repos["experiments"].update_status = AsyncMock(
                return_value=sample_experiment
            )
            mock_repos["templates"].get = AsyncMock(return_value=sample_template)
            mock_repos["variants"].get_variants_for_experiment = AsyncMock(
                return_value=sample_variants
            )
            mock_repos["variants"].link_run = AsyncMock(return_value=None)
            mock_repos["runs"].create = AsyncMock(
                return_value=MagicMock(id=uuid4())
            )

            runner = ExperimentRunner()
            await runner.execute_experiment(sample_experiment.id)

            # First call should be to set status to "running"
            first_call = mock_repos["experiments"].update_status.call_args_list[0]
            assert first_call[0][1] == "running"

    @pytest.mark.asyncio
    async def test_execute_experiment_continues_on_variant_failure(
        self,
        mock_repos: dict[str, MagicMock],
        sample_experiment: Experiment,
        sample_variants: list[ExperimentVariant],
        sample_template: MagicMock,
        mock_tools_registered: None,
    ) -> None:
        """Runner should continue with other variants if one fails."""
        mock_graph = MagicMock()

        # First call fails, second succeeds
        call_count = [0]

        async def mock_invoke(state: Any) -> dict[str, Any]:
            call_count[0] += 1
            if call_count[0] == 1:
                raise RuntimeError("Simulated variant failure")
            return {"status": "completed"}

        mock_graph.ainvoke = mock_invoke

        completed_variants: list[str] = []

        def on_complete(variant: Any, run: Any) -> None:
            completed_variants.append(variant.name)

        with (
            patch(
                "research_agents.experiments.runner.get_experiments_repo",
                return_value=mock_repos["experiments"],
            ),
            patch(
                "research_agents.experiments.runner.get_experiment_variants_repo",
                return_value=mock_repos["variants"],
            ),
            patch(
                "research_agents.experiments.runner.get_templates_repo",
                return_value=mock_repos["templates"],
            ),
            patch(
                "research_agents.experiments.runner.get_runs_repo",
                return_value=mock_repos["runs"],
            ),
            patch(
                "research_agents.experiments.runner.build_research_graph",
                return_value=mock_graph,
            ),
        ):
            mock_repos["experiments"].get = AsyncMock(return_value=sample_experiment)
            mock_repos["experiments"].update_status = AsyncMock(
                return_value=sample_experiment
            )
            mock_repos["templates"].get = AsyncMock(return_value=sample_template)
            mock_repos["variants"].get_variants_for_experiment = AsyncMock(
                return_value=sample_variants
            )
            mock_repos["variants"].link_run = AsyncMock(return_value=None)
            mock_repos["runs"].create = AsyncMock(
                return_value=MagicMock(id=uuid4())
            )

            runner = ExperimentRunner()
            await runner.execute_experiment(
                sample_experiment.id,
                on_variant_complete=on_complete,
            )

            # Only the second variant should have completed successfully
            assert len(completed_variants) == 1
            assert completed_variants[0] == "Test (Claude)"

    @pytest.mark.asyncio
    async def test_execute_experiment_calls_callbacks(
        self,
        mock_repos: dict[str, MagicMock],
        sample_experiment: Experiment,
        sample_variants: list[ExperimentVariant],
        sample_template: MagicMock,
        mock_tools_registered: None,
    ) -> None:
        """Runner should call start and complete callbacks for each variant."""
        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={"status": "completed"})

        start_calls: list[str] = []
        complete_calls: list[str] = []

        def on_start(variant: Any) -> None:
            start_calls.append(variant.name)

        def on_complete(variant: Any, run: Any) -> None:
            complete_calls.append(variant.name)

        with (
            patch(
                "research_agents.experiments.runner.get_experiments_repo",
                return_value=mock_repos["experiments"],
            ),
            patch(
                "research_agents.experiments.runner.get_experiment_variants_repo",
                return_value=mock_repos["variants"],
            ),
            patch(
                "research_agents.experiments.runner.get_templates_repo",
                return_value=mock_repos["templates"],
            ),
            patch(
                "research_agents.experiments.runner.get_runs_repo",
                return_value=mock_repos["runs"],
            ),
            patch(
                "research_agents.experiments.runner.build_research_graph",
                return_value=mock_graph,
            ),
        ):
            mock_repos["experiments"].get = AsyncMock(return_value=sample_experiment)
            mock_repos["experiments"].update_status = AsyncMock(
                return_value=sample_experiment
            )
            mock_repos["templates"].get = AsyncMock(return_value=sample_template)
            mock_repos["variants"].get_variants_for_experiment = AsyncMock(
                return_value=sample_variants
            )
            mock_repos["variants"].link_run = AsyncMock(return_value=None)
            mock_repos["runs"].create = AsyncMock(
                return_value=MagicMock(id=uuid4())
            )

            runner = ExperimentRunner()
            await runner.execute_experiment(
                sample_experiment.id,
                on_variant_start=on_start,
                on_variant_complete=on_complete,
            )

            assert len(start_calls) == 2
            assert len(complete_calls) == 2
            assert start_calls == ["Control (GPT-4o)", "Test (Claude)"]
            assert complete_calls == ["Control (GPT-4o)", "Test (Claude)"]


class TestExecuteExperimentConvenienceFunction:
    """Tests for the module-level execute_experiment function."""

    @pytest.mark.asyncio
    async def test_execute_experiment_creates_runner(self) -> None:
        """Convenience function should create and use ExperimentRunner."""
        with patch.object(
            ExperimentRunner,
            "execute_experiment",
            new_callable=AsyncMock,
        ) as mock_execute:
            experiment_id = uuid4()
            mock_experiment = MagicMock()
            mock_execute.return_value = mock_experiment

            result = await execute_experiment(experiment_id)

            mock_execute.assert_called_once()
            assert result == mock_experiment
