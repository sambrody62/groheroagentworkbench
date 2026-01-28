"""Experiments service layer with sync wrappers for async repositories.

Provides synchronous API for Streamlit UI to interact with experiments
and experiment variants.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any, TypeVar
from uuid import UUID

from research_agents.db.models import (
    Experiment,
    ExperimentCreate,
    ExperimentStatus,
    ExperimentUpdate,
    ExperimentVariant,
    ExperimentVariantCreate,
    GoldenScenario,
    WinnerRatings,
)
from research_agents.db.repositories import (
    get_executions_repo,
    get_experiment_variants_repo,
    get_experiments_repo,
    get_findings_repo,
    get_insights_repo,
    get_runs_repo,
    get_scenarios_repo,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _run_async(coro: Coroutine[Any, Any, T]) -> T:
    """
    Run an async coroutine safely from sync context.

    Handles the case where an event loop may already be running
    (e.g., in Jupyter notebooks or some async frameworks).

    Args:
        coro: The coroutine to execute

    Returns:
        The result of the coroutine
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # No running loop, safe to use asyncio.run()
        return asyncio.run(coro)

    # Loop is running - use nest_asyncio if available, otherwise warn
    try:
        import nest_asyncio

        nest_asyncio.apply()
        return asyncio.run(coro)
    except ImportError:
        # nest_asyncio not available, try to run in the existing loop
        # This may not work in all cases
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(asyncio.run, coro)
            return future.result()


# --- Experiment Operations ---


def list_experiments(
    *,
    status: ExperimentStatus | None = None,
    base_template_id: UUID | None = None,
    varied_axis: str | None = None,
    limit: int = 50,
) -> list[Experiment]:
    """
    List experiments with optional filters.

    Args:
        status: Filter by status (draft, running, completed, archived)
        base_template_id: Filter by base template
        varied_axis: Filter by axis being tested
        limit: Maximum results

    Returns:
        List of experiments matching filters

    Raises:
        Exception: If database query fails
    """
    repo = get_experiments_repo()
    try:
        return _run_async(
            repo.list_experiments(
                status=status,
                base_template_id=base_template_id,
                varied_axis=varied_axis,
                limit=limit,
            )
        )
    except Exception:
        logger.exception("Failed to list experiments")
        raise


def get_experiment(experiment_id: UUID) -> Experiment | None:
    """
    Get experiment by ID.

    Args:
        experiment_id: UUID of the experiment

    Returns:
        Experiment if found, None otherwise
    """
    repo = get_experiments_repo()
    try:
        return _run_async(repo.get(experiment_id))
    except Exception:
        logger.exception(f"Failed to get experiment {experiment_id}")
        return None


def get_experiment_by_name(name: str) -> Experiment | None:
    """
    Get experiment by name.

    Args:
        name: Unique name of the experiment

    Returns:
        Experiment if found, None otherwise
    """
    repo = get_experiments_repo()
    try:
        return _run_async(repo.get_by_name(name))
    except Exception:
        logger.exception(f"Failed to get experiment by name '{name}'")
        return None


def create_experiment(data: ExperimentCreate) -> Experiment:
    """
    Create a new experiment.

    Args:
        data: Experiment creation data

    Returns:
        Created experiment

    Raises:
        Exception: If creation fails (e.g., duplicate name)
    """
    repo = get_experiments_repo()
    try:
        return _run_async(repo.create(data))
    except Exception:
        logger.exception(f"Failed to create experiment '{data.name}'")
        raise


def update_experiment(experiment_id: UUID, data: ExperimentUpdate) -> Experiment | None:
    """
    Update an experiment.

    Args:
        experiment_id: UUID of experiment to update
        data: Update data

    Returns:
        Updated experiment or None if not found

    Raises:
        Exception: If update fails
    """
    repo = get_experiments_repo()
    try:
        return _run_async(repo.update(experiment_id, data))
    except Exception:
        logger.exception(f"Failed to update experiment {experiment_id}")
        raise


def update_experiment_status(
    experiment_id: UUID,
    status: ExperimentStatus,
) -> Experiment | None:
    """
    Update experiment status.

    Args:
        experiment_id: UUID of experiment
        status: New status

    Returns:
        Updated experiment or None if not found

    Raises:
        Exception: If update fails
    """
    repo = get_experiments_repo()
    try:
        return _run_async(repo.update_status(experiment_id, status))
    except Exception:
        logger.exception(f"Failed to update status for experiment {experiment_id}")
        raise


def set_experiment_winner(
    experiment_id: UUID,
    winner_variant_id: UUID,
    ratings: WinnerRatings,
) -> Experiment | None:
    """
    Set the winning variant for an experiment.

    Args:
        experiment_id: UUID of experiment
        winner_variant_id: UUID of winning variant
        ratings: Structured ratings for the winner

    Returns:
        Updated experiment or None if not found

    Raises:
        Exception: If update fails
    """
    repo = get_experiments_repo()
    try:
        return _run_async(repo.set_winner(experiment_id, winner_variant_id, ratings))
    except Exception:
        logger.exception(f"Failed to set winner for experiment {experiment_id}")
        raise


def archive_experiment(experiment_id: UUID) -> Experiment | None:
    """
    Archive an experiment (set status to 'archived').

    Args:
        experiment_id: UUID of experiment to archive

    Returns:
        Updated experiment or None if not found

    Raises:
        Exception: If update fails
    """
    # "archived" is a valid ExperimentStatus literal value
    return update_experiment_status(experiment_id, "archived")


# --- Experiment Variant Operations ---


def get_variants_for_experiment(
    experiment_id: UUID,
    *,
    include_control: bool = True,
) -> list[ExperimentVariant]:
    """
    Get all variants for an experiment.

    Args:
        experiment_id: UUID of the experiment
        include_control: Whether to include control variant

    Returns:
        List of variants

    Raises:
        Exception: If query fails
    """
    repo = get_experiment_variants_repo()
    try:
        return _run_async(
            repo.get_variants_for_experiment(experiment_id, include_control=include_control)
        )
    except Exception:
        logger.exception(f"Failed to get variants for experiment {experiment_id}")
        raise


def get_variant(variant_id: UUID) -> ExperimentVariant | None:
    """
    Get variant by ID.

    Args:
        variant_id: UUID of the variant

    Returns:
        Variant if found, None otherwise
    """
    repo = get_experiment_variants_repo()
    try:
        return _run_async(repo.get(variant_id))
    except Exception:
        logger.exception(f"Failed to get variant {variant_id}")
        return None


def get_control_variant(experiment_id: UUID) -> ExperimentVariant | None:
    """
    Get the control variant for an experiment.

    Args:
        experiment_id: UUID of the experiment

    Returns:
        Control variant or None if not found
    """
    repo = get_experiment_variants_repo()
    try:
        return _run_async(repo.get_control_variant(experiment_id))
    except Exception:
        logger.exception(f"Failed to get control variant for experiment {experiment_id}")
        return None


def create_variant(data: ExperimentVariantCreate) -> ExperimentVariant:
    """
    Create a new variant.

    Args:
        data: Variant creation data

    Returns:
        Created variant

    Raises:
        Exception: If creation fails
    """
    repo = get_experiment_variants_repo()
    try:
        return _run_async(repo.create(data))
    except Exception:
        logger.exception(f"Failed to create variant '{data.name}'")
        raise


def create_variants_batch(variants: list[ExperimentVariantCreate]) -> list[ExperimentVariant]:
    """
    Batch create variants for an experiment.

    Note: This is not transactional - partial failures may leave some variants created.

    Args:
        variants: List of variant creation data

    Returns:
        List of created variants

    Raises:
        Exception: If creation fails
    """
    if not variants:
        return []

    repo = get_experiment_variants_repo()
    try:
        return _run_async(repo.create_many_for_experiment(variants))
    except Exception:
        logger.exception(f"Failed to batch create {len(variants)} variants")
        raise


def link_variant_to_run(variant_id: UUID, run_id: UUID) -> ExperimentVariant | None:
    """
    Link a completed run to a variant.

    Args:
        variant_id: UUID of the variant
        run_id: UUID of the run to link

    Returns:
        Updated variant or None if not found

    Raises:
        Exception: If link fails
    """
    repo = get_experiment_variants_repo()
    try:
        return _run_async(repo.link_run(variant_id, run_id))
    except Exception:
        logger.exception(f"Failed to link run {run_id} to variant {variant_id}")
        raise


def get_variant_by_run(run_id: UUID) -> ExperimentVariant | None:
    """
    Get variant by its linked run ID.

    Args:
        run_id: UUID of the linked run

    Returns:
        Variant if found, None otherwise
    """
    repo = get_experiment_variants_repo()
    try:
        return _run_async(repo.get_by_run_id(run_id))
    except Exception:
        logger.exception(f"Failed to get variant by run {run_id}")
        return None


def delete_variant(variant_id: UUID) -> bool:
    """
    Delete a variant.

    Args:
        variant_id: UUID of variant to delete

    Returns:
        True if deleted, False if failed
    """
    repo = get_experiment_variants_repo()
    try:
        _run_async(repo.delete(variant_id))
        return True
    except Exception:
        logger.exception(f"Failed to delete variant {variant_id}")
        return False


# --- Experiment Execution ---


def run_experiment_sync(
    experiment_id: UUID,
    *,
    on_variant_start: Callable[[Any], None] | None = None,
    on_variant_complete: Callable[[Any, Any], None] | None = None,
) -> Experiment:
    """
    Execute an experiment synchronously.

    This runs all variants sequentially and blocks until complete.
    For progress updates, use the callback functions.

    Args:
        experiment_id: ID of the experiment to execute
        on_variant_start: Optional callback(variant) called before each variant
        on_variant_complete: Optional callback(variant, run) called after each

    Returns:
        Updated experiment after all variants complete

    Raises:
        ValueError: If experiment not found or invalid
        RuntimeError: If execution fails
    """
    from research_agents.experiments.runner import execute_experiment

    try:
        return _run_async(
            execute_experiment(
                experiment_id,
                on_variant_start=on_variant_start,
                on_variant_complete=on_variant_complete,
            )
        )
    except Exception:
        logger.exception(f"Failed to execute experiment {experiment_id}")
        raise


# --- Golden Scenario Promotion ---


def promote_run_to_golden(
    experiment_id: UUID,
    run_id: UUID,
    *,
    name: str,
    description: str | None = None,
) -> GoldenScenario:
    """
    Promote an experiment's winning run to a golden scenario.

    This captures the run's tool outputs, findings, and insights as the
    expected baseline for future golden testing.

    Args:
        experiment_id: UUID of the source experiment
        run_id: UUID of the winning run to promote
        name: Name for the new golden scenario (must be unique)
        description: Optional description

    Returns:
        Created GoldenScenario

    Raises:
        ValueError: If experiment or run not found, or run doesn't belong to experiment
        Exception: If creation fails
    """
    return _run_async(
        _promote_run_to_golden_async(
            experiment_id=experiment_id,
            run_id=run_id,
            name=name,
            description=description,
        )
    )


async def _promote_run_to_golden_async(
    experiment_id: UUID,
    run_id: UUID,
    *,
    name: str,
    description: str | None = None,
) -> GoldenScenario:
    """Async implementation of promote_run_to_golden."""
    experiments_repo = get_experiments_repo()
    runs_repo = get_runs_repo()
    variants_repo = get_experiment_variants_repo()
    findings_repo = get_findings_repo()
    insights_repo = get_insights_repo()
    executions_repo = get_executions_repo()
    scenarios_repo = get_scenarios_repo()

    # 1. Validate experiment exists
    experiment = await experiments_repo.get(experiment_id)
    if not experiment:
        raise ValueError(f"Experiment {experiment_id} not found")

    # Validate experiment has a base template
    if not experiment.base_template_id:
        raise ValueError(f"Experiment {experiment_id} has no base template")

    # 2. Validate run exists and belongs to this experiment
    run = await runs_repo.get(run_id)
    if not run:
        raise ValueError(f"Run {run_id} not found")

    # Check run is linked to a variant of this experiment
    variant = await variants_repo.get_by_run_id(run_id)
    if not variant or variant.experiment_id != experiment_id:
        raise ValueError(f"Run {run_id} does not belong to experiment {experiment_id}")

    # 3. Check if already promoted (idempotency guard)
    existing_scenario = await scenarios_repo.get_by_source_run(run_id)
    if existing_scenario:
        raise ValueError(
            f"Run {run_id} has already been promoted to golden scenario "
            f"'{existing_scenario.name}' (id={existing_scenario.id})"
        )

    # 4. Get tool executions for mock_tool_outputs
    executions = await executions_repo.get_by_run(run_id)
    mock_tool_outputs: dict[str, dict[str, Any]] = {}
    for ex in executions:
        if ex.status == "success" and ex.output_data:
            # Use tool_name as key, store the output data
            mock_tool_outputs[ex.tool_name] = ex.output_data

    # 4. Get findings for expected_findings
    findings = await findings_repo.get_by_run(run_id)
    expected_findings: list[dict[str, Any]] = []
    for f in findings:
        # Only include non-duplicate findings
        if not f.is_duplicate:
            expected_findings.append({
                "content": f.content,
                "source_type": f.source_type,
                "source_url": f.source_url,
                "confidence_score": f.confidence_score,
                "relevance_score": f.relevance_score,
            })

    # 5. Get insights for expected_insights
    insights = await insights_repo.get_by_run(run_id)
    expected_insights: list[dict[str, Any]] = []
    for i in insights:
        expected_insights.append({
            "title": i.title,
            "description": i.description,
            "severity": i.severity,
            "confidence_score": i.confidence_score,
            "frequency_score": i.frequency_score,
        })

    # 6. Create the golden scenario
    scenario = await scenarios_repo.create_from_run(
        name=name,
        description=description or f"Promoted from experiment: {experiment.name}",
        input_query=experiment.input_query,
        template_id=experiment.base_template_id,
        mock_tool_outputs=mock_tool_outputs,
        expected_findings=expected_findings,
        expected_insights=expected_insights,
        source_experiment_id=experiment_id,
        source_run_id=run_id,
    )

    logger.info(
        f"Promoted run {run_id} to golden scenario '{name}' (id={scenario.id})"
    )
    return scenario


def get_golden_scenario_by_run(run_id: UUID) -> GoldenScenario | None:
    """
    Check if a run has already been promoted to a golden scenario.

    Args:
        run_id: UUID of the run to check

    Returns:
        GoldenScenario if found, None otherwise

    Raises:
        Exception: If database query fails (to prevent silent promotion duplicates)
    """
    repo = get_scenarios_repo()
    # Let exceptions propagate - swallowing them could cause duplicate promotions
    return _run_async(repo.get_by_source_run(run_id))
