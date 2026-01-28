"""Repository module with lazy initialization.

This module provides singleton access to all repository instances.
Use the `get_*_repo()` functions to access repositories.

Example:
    from research_agents.db.repositories import get_templates_repo

    repo = get_templates_repo()
    template = await repo.get(template_id)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

# Re-export base classes and DTOs for convenience
from .base import BaseRepository, Repository
from .executions import ExecutionsRepository, ToolExecutionCreate
from .experiments import ExperimentRepository, ExperimentVariantRepository
from .findings import AtomicFindingCreate, AtomicFindingUpdate, FindingsRepository
from .insights import InsightsRepository, SynthesizedInsightCreate, SynthesizedInsightUpdate
from .runs import RunRepository
from .scenarios import GoldenScenariosRepository, GoldenScenarioUpdate
from .templates import TemplateRepository

if TYPE_CHECKING:
    pass  # All types now imported above

logger = logging.getLogger(__name__)

# Lazy-loaded singleton instances
_templates: TemplateRepository | None = None
_runs: RunRepository | None = None
_findings: FindingsRepository | None = None
_insights: InsightsRepository | None = None
_executions: ExecutionsRepository | None = None
_experiments: ExperimentRepository | None = None
_experiment_variants: ExperimentVariantRepository | None = None
_scenarios: GoldenScenariosRepository | None = None


def get_templates_repo() -> TemplateRepository:
    """Get the templates repository singleton."""
    global _templates
    if _templates is None:
        _templates = TemplateRepository()
        logger.debug("TemplateRepository initialized")
    return _templates


def get_runs_repo() -> RunRepository:
    """Get the runs repository singleton."""
    global _runs
    if _runs is None:
        _runs = RunRepository()
        logger.debug("RunRepository initialized")
    return _runs


def get_findings_repo() -> FindingsRepository:
    """Get the findings repository singleton."""
    global _findings
    if _findings is None:
        _findings = FindingsRepository()
        logger.debug("FindingsRepository initialized")
    return _findings


def get_insights_repo() -> InsightsRepository:
    """Get the insights repository singleton."""
    global _insights
    if _insights is None:
        _insights = InsightsRepository()
        logger.debug("InsightsRepository initialized")
    return _insights


def get_executions_repo() -> ExecutionsRepository:
    """Get the executions repository singleton."""
    global _executions
    if _executions is None:
        _executions = ExecutionsRepository()
        logger.debug("ExecutionsRepository initialized")
    return _executions


def get_experiments_repo() -> ExperimentRepository:
    """Get the experiments repository singleton."""
    global _experiments
    if _experiments is None:
        _experiments = ExperimentRepository()
        logger.debug("ExperimentRepository initialized")
    return _experiments


def get_experiment_variants_repo() -> ExperimentVariantRepository:
    """Get the experiment variants repository singleton."""
    global _experiment_variants
    if _experiment_variants is None:
        _experiment_variants = ExperimentVariantRepository()
        logger.debug("ExperimentVariantRepository initialized")
    return _experiment_variants


def get_scenarios_repo() -> GoldenScenariosRepository:
    """Get the golden scenarios repository singleton."""
    global _scenarios
    if _scenarios is None:
        _scenarios = GoldenScenariosRepository()
        logger.debug("GoldenScenariosRepository initialized")
    return _scenarios


def reset_repositories() -> None:
    """Reset all repository singletons (for testing)."""
    global _templates, _runs, _findings, _insights, _executions, _experiments, _experiment_variants, _scenarios
    _templates = None
    _runs = None
    _findings = None
    _insights = None
    _executions = None
    _experiments = None
    _experiment_variants = None
    _scenarios = None
    logger.debug("Repository singletons reset")


__all__ = [
    # Singleton getters
    "get_templates_repo",
    "get_runs_repo",
    "get_findings_repo",
    "get_insights_repo",
    "get_executions_repo",
    "get_experiments_repo",
    "get_experiment_variants_repo",
    "get_scenarios_repo",
    "reset_repositories",
    # Base classes
    "Repository",
    "BaseRepository",
    # Repository classes
    "TemplateRepository",
    "RunRepository",
    "FindingsRepository",
    "InsightsRepository",
    "ExecutionsRepository",
    "ExperimentRepository",
    "ExperimentVariantRepository",
    "GoldenScenariosRepository",
    # Create/Update DTOs
    "AtomicFindingCreate",
    "AtomicFindingUpdate",
    "SynthesizedInsightCreate",
    "SynthesizedInsightUpdate",
    "GoldenScenarioUpdate",
    "ToolExecutionCreate",
]
