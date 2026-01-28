"""Repository for golden scenarios with promotion support."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from research_agents.db.models import GoldenScenario, GoldenScenarioBase, GoldenScenarioCreate
from research_agents.db.repositories.base import BaseRepository

logger = logging.getLogger(__name__)


class GoldenScenarioUpdate(GoldenScenarioBase):
    """Update DTO - all fields optional."""

    name: str | None = None  # type: ignore[assignment]
    input_query: str | None = None  # type: ignore[assignment]
    template_id: UUID | None = None  # type: ignore[assignment]


class GoldenScenariosRepository(
    BaseRepository[GoldenScenario, GoldenScenarioCreate, GoldenScenarioUpdate]
):
    """
    Repository for GoldenScenario CRUD and promotion.

    Supports:
    - Standard CRUD operations
    - Finding scenarios by source experiment/run
    - Listing active scenarios
    """

    table_name = "golden_scenarios"
    entity_class = GoldenScenario

    async def list_active(self, *, limit: int = 100) -> list[GoldenScenario]:
        """Get all active scenarios."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*")
                .eq("is_active", True)
                .order("created_at", desc=True)
                .limit(limit),
                operation="list_active",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to list active scenarios: {e}")
            raise

    async def get_by_name(self, name: str) -> GoldenScenario | None:
        """Get a scenario by its unique name."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*").eq("name", name).limit(1),
                operation="get_by_name",
            )
            if not data:
                return None
            return self.entity_class.model_validate(data[0])
        except Exception as e:
            logger.error(f"Failed to get scenario by name '{name}': {e}")
            raise

    async def get_by_source_experiment(
        self, experiment_id: UUID
    ) -> list[GoldenScenario]:
        """Get all scenarios promoted from a specific experiment."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*")
                .eq("source_experiment_id", str(experiment_id))
                .order("created_at", desc=True),
                operation="get_by_source_experiment",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get scenarios by experiment {experiment_id}: {e}")
            raise

    async def get_by_source_run(self, run_id: UUID) -> GoldenScenario | None:
        """Get the scenario promoted from a specific run (if any)."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*").eq("source_run_id", str(run_id)).limit(1),
                operation="get_by_source_run",
            )
            if not data:
                return None
            return self.entity_class.model_validate(data[0])
        except Exception as e:
            logger.error(f"Failed to get scenario by run {run_id}: {e}")
            raise

    async def list_by_template(self, template_id: UUID) -> list[GoldenScenario]:
        """Get all scenarios using a specific template."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*")
                .eq("template_id", str(template_id))
                .eq("is_active", True)
                .order("created_at", desc=True),
                operation="list_by_template",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to list scenarios by template {template_id}: {e}")
            raise

    async def deactivate(self, scenario_id: UUID) -> GoldenScenario | None:
        """Deactivate a scenario (soft delete)."""
        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.update({"is_active": False})
                .eq("id", str(scenario_id))
                .select(),
                operation="deactivate",
            )
            if not result:
                return None
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to deactivate scenario {scenario_id}: {e}")
            raise

    async def create_from_run(
        self,
        *,
        name: str,
        description: str | None,
        input_query: str,
        template_id: UUID,
        mock_tool_outputs: dict[str, dict[str, Any]],
        expected_findings: list[dict[str, Any]],
        expected_insights: list[dict[str, Any]],
        source_experiment_id: UUID,
        source_run_id: UUID,
    ) -> GoldenScenario:
        """
        Create a golden scenario from an experiment run's data.

        This is the main method for promoting a winning experiment run
        to become a new golden scenario for future testing.
        """
        create_data = GoldenScenarioCreate(
            name=name,
            description=description,
            input_query=input_query,
            template_id=template_id,
            mock_tool_outputs=mock_tool_outputs,
            expected_findings=expected_findings,
            expected_insights=expected_insights,
            source_experiment_id=source_experiment_id,
            source_run_id=source_run_id,
        )
        return await self.create(create_data)
