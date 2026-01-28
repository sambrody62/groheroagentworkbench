"""Experiment runner for sequential A/B testing of research agents.

This module executes experiments with single-axis isolation,
running variants sequentially and linking runs back to variants.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from uuid import UUID

from research_agents.core.state import create_initial_state
from research_agents.db.models import (
    AgentRunCreate,
    AgentTemplate,
    AxisCode,
    Experiment,
    ExperimentVariant,
)
from research_agents.db.repositories import (
    get_experiment_variants_repo,
    get_experiments_repo,
    get_runs_repo,
    get_templates_repo,
)
from research_agents.graph.builder import build_research_graph

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

logger = logging.getLogger(__name__)

# Mapping from axis code to template field(s)
AXIS_TO_FIELDS: dict[AxisCode, list[str]] = {
    "P": ["instruction_prompt"],
    "C": ["target_persona"],
    "T": ["enabled_tools", "negative_constraints"],
    "X": ["cross_run_context"],
    "E": ["embedding_model"],
    "S": ["similarity_threshold", "source_weights"],
    "M": ["llm_provider", "llm_model"],
    "R": ["reranker_model"],
    "A": ["analysis_models"],
    "F": ["finetune_datasets"],
}


def apply_axis_override(
    template: AgentTemplate,
    axis: AxisCode,
    axis_value: dict[str, Any],
) -> dict[str, Any]:
    """
    Apply an axis override to a template, returning modified config dict.

    Args:
        template: Base template to modify
        axis: Which axis to override (P, C, T, X, E, S, M, R, A, F)
        axis_value: New values for the axis fields

    Returns:
        Dict with template fields, with axis values overridden

    Example:
        >>> apply_axis_override(template, "M", {"llm_provider": "anthropic", "llm_model": "claude-3-5-sonnet"})
        # Returns template config with updated LLM settings
    """
    # Start with template as dict
    config = template.model_dump(exclude={"id", "version", "created_at", "updated_at"})

    # Get the fields for this axis
    fields = AXIS_TO_FIELDS.get(axis, [])

    # Apply overrides
    for field in fields:
        if field in axis_value:
            config[field] = axis_value[field]

    return config


class ExperimentRunner:
    """
    Executes experiments sequentially, one variant at a time.

    Workflow:
    1. Load base template and experiment config
    2. For each variant (control first if exists):
       a. Apply axis override to template
       b. Create and execute run
       c. Link run_id back to variant
    3. Update experiment status to 'completed'
    """

    def __init__(self, graph: CompiledStateGraph[Any] | None = None):
        """
        Initialize the experiment runner.

        Args:
            graph: Optional pre-built graph. If None, builds on first execution.
        """
        self._graph = graph
        self._experiments_repo = get_experiments_repo()
        self._variants_repo = get_experiment_variants_repo()
        self._templates_repo = get_templates_repo()
        self._runs_repo = get_runs_repo()

    async def execute_experiment(
        self,
        experiment_id: UUID,
        *,
        on_variant_start: Any | None = None,
        on_variant_complete: Any | None = None,
    ) -> Experiment:
        """
        Execute all variants of an experiment sequentially.

        Args:
            experiment_id: ID of the experiment to execute
            on_variant_start: Optional callback(variant) called before each variant
            on_variant_complete: Optional callback(variant, run) called after each

        Returns:
            Updated experiment after all variants complete

        Raises:
            ValueError: If experiment not found or has no base template
            RuntimeError: If execution fails
        """
        # Load experiment
        experiment = await self._experiments_repo.get(experiment_id)
        if not experiment:
            raise ValueError(f"Experiment {experiment_id} not found")

        if not experiment.base_template_id:
            raise ValueError(f"Experiment {experiment_id} has no base template")

        # Load base template
        template = await self._templates_repo.get(experiment.base_template_id)
        if not template:
            raise ValueError(f"Base template {experiment.base_template_id} not found")

        # Get variants (control first)
        variants = await self._variants_repo.get_variants_for_experiment(experiment_id)
        if not variants:
            raise ValueError(f"Experiment {experiment_id} has no variants")

        # Sort: control first, then others by creation time
        control_variants = [v for v in variants if v.is_control]
        test_variants = [v for v in variants if not v.is_control]
        sorted_variants = control_variants + test_variants

        # Update status to running
        await self._experiments_repo.update_status(experiment_id, "running")

        # Build graph if needed
        if self._graph is None:
            self._graph = build_research_graph()

        # Execute each variant
        for variant in sorted_variants:
            logger.info(
                f"Executing variant '{variant.name}' for experiment '{experiment.name}'"
            )

            if on_variant_start:
                await self._safe_callback(on_variant_start, variant)

            try:
                run = await self._execute_variant(
                    template=template,
                    experiment=experiment,
                    variant=variant,
                )

                if on_variant_complete:
                    await self._safe_callback(on_variant_complete, variant, run)

            except Exception as e:
                logger.error(f"Variant '{variant.name}' failed: {e}")
                # Continue with other variants even if one fails
                continue

        # Mark experiment as completed (winner selection is separate step)
        # Only update if still running (not already completed via set_winner)
        current = await self._experiments_repo.get(experiment_id)
        if current and current.status == "running":
            await self._experiments_repo.update_status(experiment_id, "completed")

        # Fetch updated experiment
        updated_experiment = await self._experiments_repo.get(experiment_id)
        return updated_experiment or experiment

    async def _execute_variant(
        self,
        template: AgentTemplate,
        experiment: Experiment,
        variant: ExperimentVariant,
    ) -> Any:
        """
        Execute a single variant and link the run.

        Args:
            template: Base template
            experiment: Parent experiment
            variant: Variant to execute

        Returns:
            Completed run state
        """
        # Apply axis override
        config = apply_axis_override(
            template=template,
            axis=experiment.varied_axis,
            axis_value=variant.axis_value,
        )

        # Create run record
        run_create = AgentRunCreate(
            template_id=template.id,
            input_query=experiment.input_query,
            is_test_mode=False,
            golden_scenario_id=experiment.golden_scenario_id,
            cross_run_context=config.get("cross_run_context", "none"),
        )
        run = await self._runs_repo.create(run_create)

        logger.info(f"Created run {run.id} for variant '{variant.name}'")

        # Link run to variant
        await self._variants_repo.link_run(variant.id, run.id)

        # Build initial state
        state = create_initial_state(
            run_id=run.id,
            template_id=template.id,
            target_query=experiment.input_query,
            instruction_prompt=config["instruction_prompt"],
            enabled_tools=config.get("enabled_tools", []),
            is_test_mode=False,
            scenario_id=experiment.golden_scenario_id,
            cross_run_context=config.get("cross_run_context", "none"),
            target_persona={"persona": config.get("target_persona")} if config.get("target_persona") else None,
            llm_provider=config.get("llm_provider", "openai"),
            llm_model=config.get("llm_model", "gpt-4o"),
            embedding_model=config.get("embedding_model", "openai/text-embedding-3-small"),
            similarity_threshold=config.get("similarity_threshold", 0.85),
            source_weights=config.get("source_weights"),
            reranker_model=config.get("reranker_model"),
            analysis_models=config.get("analysis_models"),
            finetune_datasets=config.get("finetune_datasets"),
        )

        # Execute graph
        assert self._graph is not None
        result = await self._graph.ainvoke(state)

        logger.info(f"Completed run {run.id} for variant '{variant.name}'")

        return result

    @staticmethod
    async def _safe_callback(callback: Any, *args: Any) -> None:
        """Safely execute a callback, handling both sync and async."""
        import asyncio
        import inspect

        try:
            if inspect.iscoroutinefunction(callback):
                await callback(*args)
            else:
                # Run sync callback in executor to avoid blocking
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, lambda: callback(*args))
        except Exception as e:
            logger.warning(f"Callback error (ignored): {e}")


async def execute_experiment(
    experiment_id: UUID,
    *,
    on_variant_start: Any | None = None,
    on_variant_complete: Any | None = None,
) -> Experiment:
    """
    Convenience function to execute an experiment.

    Args:
        experiment_id: ID of the experiment to execute
        on_variant_start: Optional callback(variant) called before each variant
        on_variant_complete: Optional callback(variant, run) called after each

    Returns:
        Updated experiment after all variants complete
    """
    runner = ExperimentRunner()
    return await runner.execute_experiment(
        experiment_id,
        on_variant_start=on_variant_start,
        on_variant_complete=on_variant_complete,
    )
