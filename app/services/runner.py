"""Research pipeline execution service."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from research_agents.core.state import create_initial_state
from research_agents.db.models import AgentRun, AgentRunCreate, ToolExecution
from research_agents.db.repositories import (
    get_executions_repo,
    get_runs_repo,
    get_templates_repo,
)
from research_agents.graph import build_research_graph

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

logger = logging.getLogger(__name__)


class ResearchRunner:
    """Service for executing research runs."""

    def __init__(self) -> None:
        self._graph: CompiledStateGraph[Any] | None = None

    @property
    def graph(self) -> CompiledStateGraph[Any]:
        """Lazy-load the compiled graph."""
        if self._graph is None:
            self._graph = build_research_graph()
        return self._graph

    async def create_run(
        self,
        template_id: UUID,
        input_query: str,
        *,
        is_test_mode: bool = False,
        golden_scenario_id: UUID | None = None,
        cross_run_context: Literal["none", "read_only", "full"] | None = None,
        parent_run_id: UUID | None = None,
    ) -> AgentRun:
        """Create a new run record."""
        runs_repo = get_runs_repo()

        run_create = AgentRunCreate(
            template_id=template_id,
            input_query=input_query,
            is_test_mode=is_test_mode,
            golden_scenario_id=golden_scenario_id,
            cross_run_context=cross_run_context,
            parent_run_id=parent_run_id,
        )

        return await runs_repo.create(run_create)

    async def execute_run(self, run_id: UUID) -> None:
        """Execute the research pipeline for a run."""
        runs_repo = get_runs_repo()
        templates_repo = get_templates_repo()

        # Load run and template
        run = await runs_repo.get(run_id)
        if run is None:
            raise ValueError(f"Run not found: {run_id}")

        template = await templates_repo.get(run.template_id)
        if template is None:
            raise ValueError(f"Template not found: {run.template_id}")

        # Build initial state
        state = create_initial_state(
            run_id=run.id,
            template_id=template.id,
            target_query=run.input_query,
            instruction_prompt=template.instruction_prompt,
            enabled_tools=template.enabled_tools,
            is_test_mode=run.is_test_mode,
            scenario_id=run.golden_scenario_id,
            cross_run_context=run.cross_run_context or template.cross_run_context,
            target_persona={"raw": template.target_persona} if template.target_persona else {},
            llm_provider=template.llm_provider,
            llm_model=template.llm_model,
            embedding_model=template.embedding_model,
            similarity_threshold=template.similarity_threshold,
            source_weights=template.source_weights,
        )

        # Execute graph
        try:
            result = await self.graph.ainvoke(state)
            logger.info(f"Run {run_id} completed with phase: {result.get('current_phase')}")
        except Exception as e:
            logger.exception(f"Run {run_id} failed: {e}")
            await runs_repo.update_status(
                run_id,
                status="failed",
                error_log=[{"message": str(e), "severity": "error"}],
            )
            raise

    async def get_run_status(self, run_id: UUID) -> dict[str, Any]:
        """Get current run status for polling."""
        runs_repo = get_runs_repo()
        executions_repo = get_executions_repo()

        run = await runs_repo.get(run_id)
        if run is None:
            raise ValueError(f"Run not found: {run_id}")

        executions = await executions_repo.list_by_run(run_id)

        return {
            "run": run,
            "executions": executions,
            "current_phase": self._infer_phase(run, executions),
        }

    def _infer_phase(
        self, run: AgentRun, executions: list[ToolExecution]
    ) -> Literal["initialize", "tool_execution", "extraction", "synthesis", "complete", "error"]:
        """Infer current phase from run status."""
        if run.status == "completed":
            return "complete"
        if run.status == "failed":
            return "error"

        # Check execution status
        running = [e for e in executions if e.status == "running"]
        if running:
            return "tool_execution"

        pending = [e for e in executions if e.status == "pending"]
        if pending:
            return "tool_execution"

        completed = [e for e in executions if e.status == "success"]
        if len(completed) == len(executions) and executions:
            return "synthesis"  # Tools done, likely synthesizing

        if not executions:
            return "initialize"

        return "tool_execution"


# Singleton instance
_runner: ResearchRunner | None = None


def get_runner() -> ResearchRunner:
    """Get the singleton runner instance."""
    global _runner
    if _runner is None:
        _runner = ResearchRunner()
    return _runner


# Sync wrappers for Streamlit


def create_run_sync(
    template_id: UUID,
    input_query: str,
    *,
    is_test_mode: bool = False,
    golden_scenario_id: UUID | None = None,
    cross_run_context: Literal["none", "read_only", "full"] | None = None,
    parent_run_id: UUID | None = None,
) -> AgentRun:
    """Sync wrapper for create_run."""
    runner = get_runner()
    return asyncio.run(
        runner.create_run(
            template_id,
            input_query,
            is_test_mode=is_test_mode,
            golden_scenario_id=golden_scenario_id,
            cross_run_context=cross_run_context,
            parent_run_id=parent_run_id,
        )
    )


def execute_run_sync(run_id: UUID) -> None:
    """Sync wrapper for execute_run."""
    runner = get_runner()
    asyncio.run(runner.execute_run(run_id))


def get_run_status_sync(run_id: UUID) -> dict[str, Any]:
    """Sync wrapper for get_run_status."""
    runner = get_runner()
    return asyncio.run(runner.get_run_status(run_id))
