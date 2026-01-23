"""Repository for agent runs with status tracking and metrics."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from research_agents.db.models import AgentRun, AgentRunCreate, AgentRunUpdate
from research_agents.db.repositories.base import BaseRepository

logger = logging.getLogger(__name__)


class RunRepository(BaseRepository[AgentRun, AgentRunCreate, AgentRunUpdate]):
    """
    Repository for AgentRun CRUD operations.

    Supports:
    - Standard CRUD operations
    - Status transitions with timestamp updates
    - Metrics aggregation (tokens, time)
    - Filtering by template, status, test mode
    """

    table_name = "agent_runs"
    entity_class = AgentRun

    async def create(self, data: AgentRunCreate) -> AgentRun:
        """Create run with started_at timestamp."""
        insert_data = data.model_dump(exclude_none=True, mode="json")
        insert_data["started_at"] = datetime.now(UTC).isoformat()
        insert_data = self._serialize_for_db(insert_data)

        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.insert(insert_data).select(),
                operation="create",
            )
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to create run: {e}")
            raise

    async def update_status(
        self,
        id: UUID,
        status: Literal["running", "completed", "partial", "failed"],
        *,
        total_tokens: int | None = None,
        execution_time_ms: int | None = None,
        error_log: list[dict[str, Any]] | None = None,
    ) -> AgentRun | None:
        """
        Update run status with automatic timestamp management.

        Sets completed_at when status is completed/partial/failed.

        Args:
            id: Run UUID
            status: New status
            total_tokens: Total tokens used (optional)
            execution_time_ms: Total execution time (optional)
            error_log: Error log entries (optional)

        Returns:
            Updated run or None if not found
        """
        update_data: dict[str, Any] = {"status": status}

        if status in ("completed", "partial", "failed"):
            update_data["completed_at"] = datetime.now(UTC).isoformat()

        if total_tokens is not None:
            update_data["total_tokens_used"] = total_tokens

        if execution_time_ms is not None:
            update_data["total_execution_time_ms"] = execution_time_ms

        if error_log is not None:
            update_data["error_log"] = error_log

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
            logger.error(f"Failed to update run status {id}: {e}")
            raise

    async def append_error(
        self,
        id: UUID,
        error_type: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> AgentRun | None:
        """
        Append an error to the run's error log.

        Args:
            id: Run UUID
            error_type: Type of error (e.g., "tool_error", "llm_error")
            message: Error message
            details: Additional error details

        Returns:
            Updated run or None if not found
        """
        # Get current run
        current = await self.get(id)
        if not current:
            return None

        # Build error entry
        error_entry: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "type": error_type,
            "message": message,
        }
        if details:
            error_entry["details"] = details

        # Append to existing log
        error_log = list(current.error_log)
        error_log.append(error_entry)

        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.update({"error_log": error_log}).eq("id", str(id)).select(),
                operation="append_error",
            )
            if not result:
                return None
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to append error to run {id}: {e}")
            raise

    async def get_by_template(
        self,
        template_id: UUID,
        *,
        status: str | None = None,
        limit: int = 50,
    ) -> list[AgentRun]:
        """Get runs for a template, optionally filtered by status."""
        try:
            def build_query(t: Any) -> Any:
                q = t.select("*").eq("template_id", str(template_id))
                if status:
                    q = q.eq("status", status)
                return q.order("created_at", desc=True).limit(limit)

            data = await self._db.execute_query_async(
                self.table_name,
                build_query,
                operation="get_by_template",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get runs by template {template_id}: {e}")
            raise

    async def get_recent(
        self,
        *,
        limit: int = 20,
        include_test: bool = False,
    ) -> list[AgentRun]:
        """Get recent runs, optionally excluding test runs."""
        try:
            def build_query(t: Any) -> Any:
                q = t.select("*")
                if not include_test:
                    q = q.eq("is_test_mode", False)
                return q.order("created_at", desc=True).limit(limit)

            data = await self._db.execute_query_async(
                self.table_name,
                build_query,
                operation="get_recent",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get recent runs: {e}")
            raise

    async def get_child_runs(self, parent_run_id: UUID) -> list[AgentRun]:
        """Get all child runs (deep-dive runs) for a parent run."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*")
                .eq("parent_run_id", str(parent_run_id))
                .order("created_at"),
                operation="get_child_runs",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get child runs for {parent_run_id}: {e}")
            raise

    async def get_completed_for_template(
        self,
        template_id: UUID,
        *,
        since_days: int = 30,
        limit: int = 100,
    ) -> list[AgentRun]:
        """
        Get completed runs for a template within a time window.

        Useful for cross-run context retrieval.
        """
        # Note: Filtering by max age is done in the DB via limit
        # The RPC function get_cross_run_findings handles date filtering
        _ = since_days  # Parameter for future date filtering implementation

        try:
            def build_query(t: Any) -> Any:
                return (
                    t.select("*")
                    .eq("template_id", str(template_id))
                    .eq("status", "completed")
                    .order("created_at", desc=True)
                    .limit(limit)
                )

            data = await self._db.execute_query_async(
                self.table_name,
                build_query,
                operation="get_completed_for_template",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get completed runs for template {template_id}: {e}")
            raise

    async def aggregate_metrics(self, template_id: UUID) -> dict[str, Any]:
        """
        Aggregate metrics for a template's runs.

        Returns dict with:
        - total_runs: int
        - completed_runs: int
        - failed_runs: int
        - avg_tokens: float
        - avg_execution_time_ms: float
        """
        # Note: Supabase Python doesn't support aggregation directly
        # We fetch and aggregate in Python for now
        runs = await self.get_by_template(template_id, limit=1000)

        completed = [r for r in runs if r.status == "completed"]
        failed = [r for r in runs if r.status == "failed"]

        tokens = [r.total_tokens_used for r in completed if r.total_tokens_used]
        times = [r.total_execution_time_ms for r in completed if r.total_execution_time_ms]

        return {
            "total_runs": len(runs),
            "completed_runs": len(completed),
            "failed_runs": len(failed),
            "avg_tokens": sum(tokens) / len(tokens) if tokens else 0,
            "avg_execution_time_ms": sum(times) / len(times) if times else 0,
        }
