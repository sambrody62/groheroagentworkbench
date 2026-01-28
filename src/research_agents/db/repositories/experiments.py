"""Repository for experiments and experiment variants (A/B testing)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from research_agents.db.models import (
    Experiment,
    ExperimentCreate,
    ExperimentStatus,
    ExperimentUpdate,
    ExperimentVariant,
    ExperimentVariantCreate,
    ExperimentVariantUpdate,
    WinnerRatings,
)
from research_agents.db.repositories.base import BaseRepository

logger = logging.getLogger(__name__)


class ExperimentRepository(BaseRepository[Experiment, ExperimentCreate, ExperimentUpdate]):
    """
    Repository for Experiment CRUD operations.

    Supports:
    - Standard CRUD operations
    - Status transitions (draft → running → completed)
    - Winner selection with ratings
    - Filtering by status, template, axis
    """

    table_name = "experiments"
    entity_class = Experiment

    async def list_experiments(
        self,
        *,
        status: ExperimentStatus | None = None,
        base_template_id: UUID | None = None,
        varied_axis: str | None = None,
        limit: int = 50,
    ) -> list[Experiment]:
        """
        List experiments with optional filters.

        Args:
            status: Filter by status
            base_template_id: Filter by base template
            varied_axis: Filter by axis being tested
            limit: Maximum results

        Returns:
            List of experiments matching filters
        """
        try:
            def build_query(t: Any) -> Any:
                q = t.select("*")
                if status:
                    q = q.eq("status", status)
                if base_template_id:
                    q = q.eq("base_template_id", str(base_template_id))
                if varied_axis:
                    q = q.eq("varied_axis", varied_axis)
                return q.order("created_at", desc=True).limit(limit)

            data = await self._db.execute_query_async(
                self.table_name,
                build_query,
                operation="list_experiments",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to list experiments: {e}")
            raise

    async def update_status(
        self,
        id: UUID,
        status: ExperimentStatus,
    ) -> Experiment | None:
        """
        Update experiment status with automatic timestamp.

        Sets completed_at when status is 'completed'.

        Args:
            id: Experiment UUID
            status: New status

        Returns:
            Updated experiment or None if not found
        """
        update_data: dict[str, Any] = {"status": status}

        if status == "completed":
            update_data["completed_at"] = datetime.now(UTC).isoformat()

        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.update(update_data).eq("id", str(id)).select(),
                operation="update_status",
            )
            if not result:
                return None
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to update experiment status {id}: {e}")
            raise

    async def set_winner(
        self,
        id: UUID,
        winner_variant_id: UUID,
        ratings: WinnerRatings,
    ) -> Experiment | None:
        """
        Set the winning variant for an experiment.

        Args:
            id: Experiment UUID
            winner_variant_id: Winning variant UUID
            ratings: Structured ratings for the winner

        Returns:
            Updated experiment or None if not found
        """
        update_data = {
            "winner_variant_id": str(winner_variant_id),
            "winner_ratings": ratings.model_dump(mode="json"),
            "status": "completed",
            "completed_at": datetime.now(UTC).isoformat(),
        }

        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.update(update_data).eq("id", str(id)).select(),
                operation="set_winner",
            )
            if not result:
                return None
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to set winner for experiment {id}: {e}")
            raise

    async def get_by_name(self, name: str) -> Experiment | None:
        """Get an experiment by its unique name."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*").eq("name", name),
                operation="get_by_name",
            )
            if not data:
                return None
            return self.entity_class.model_validate(data[0])
        except Exception as e:
            logger.error(f"Failed to get experiment by name '{name}': {e}")
            raise


class ExperimentVariantRepository(
    BaseRepository[ExperimentVariant, ExperimentVariantCreate, ExperimentVariantUpdate]
):
    """
    Repository for ExperimentVariant CRUD operations.

    Supports:
    - Standard CRUD operations
    - Linking variants to runs after execution
    - Getting all variants for an experiment
    - Control variant identification
    """

    table_name = "experiment_variants"
    entity_class = ExperimentVariant

    async def get_variants_for_experiment(
        self,
        experiment_id: UUID,
        *,
        include_control: bool = True,
    ) -> list[ExperimentVariant]:
        """
        Get all variants for an experiment.

        Args:
            experiment_id: Experiment UUID
            include_control: Whether to include control variant

        Returns:
            List of variants ordered by creation time
        """
        try:
            def build_query(t: Any) -> Any:
                q = t.select("*").eq("experiment_id", str(experiment_id))
                if not include_control:
                    q = q.eq("is_control", False)
                return q.order("created_at")

            data = await self._db.execute_query_async(
                self.table_name,
                build_query,
                operation="get_variants_for_experiment",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get variants for experiment {experiment_id}: {e}")
            raise

    async def get_control_variant(
        self,
        experiment_id: UUID,
    ) -> ExperimentVariant | None:
        """
        Get the control variant for an experiment.

        Args:
            experiment_id: Experiment UUID

        Returns:
            Control variant or None if not found
        """
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*")
                .eq("experiment_id", str(experiment_id))
                .eq("is_control", True),
                operation="get_control_variant",
            )
            if not data:
                return None
            return self.entity_class.model_validate(data[0])
        except Exception as e:
            logger.error(f"Failed to get control variant for experiment {experiment_id}: {e}")
            raise

    async def link_run(
        self,
        variant_id: UUID,
        run_id: UUID,
    ) -> ExperimentVariant | None:
        """
        Link a completed run to a variant.

        Args:
            variant_id: Variant UUID
            run_id: Run UUID

        Returns:
            Updated variant or None if not found
        """
        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.update({"run_id": str(run_id)})
                .eq("id", str(variant_id))
                .select(),
                operation="link_run",
            )
            if not result:
                return None
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to link run {run_id} to variant {variant_id}: {e}")
            raise

    async def get_by_run_id(self, run_id: UUID) -> ExperimentVariant | None:
        """Get a variant by its linked run ID."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*").eq("run_id", str(run_id)),
                operation="get_by_run_id",
            )
            if not data:
                return None
            return self.entity_class.model_validate(data[0])
        except Exception as e:
            logger.error(f"Failed to get variant by run_id {run_id}: {e}")
            raise

    async def create_many_for_experiment(
        self,
        variants: list[ExperimentVariantCreate],
    ) -> list[ExperimentVariant]:
        """
        Batch create variants for an experiment.

        Args:
            variants: List of variant creation data

        Returns:
            List of created variants
        """
        return await self.create_many(variants)
