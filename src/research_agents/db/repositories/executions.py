"""Repository for tool executions."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from research_agents.db.models import ToolExecution, ToolExecutionBase, ToolExecutionUpdate
from research_agents.db.repositories.base import BaseRepository

logger = logging.getLogger(__name__)


class ToolExecutionCreate(ToolExecutionBase):
    """Create DTO for tool executions."""

    pass


class ExecutionsRepository(BaseRepository[ToolExecution, ToolExecutionCreate, ToolExecutionUpdate]):
    """
    Repository for ToolExecution CRUD operations.

    Supports:
    - Standard CRUD operations
    - Status transitions
    - Batch create from ToolResult list
    """

    table_name = "tool_executions"
    entity_class = ToolExecution

    async def create_from_tool_result(
        self,
        run_id: UUID,
        tool_name: str,
        status: Literal["success", "failed", "skipped"],
        *,
        input_params: dict[str, Any] | None = None,
        output_data: dict[str, Any] | None = None,
        error_message: str | None = None,
        duration_ms: int | None = None,
        retry_count: int = 0,
    ) -> ToolExecution:
        """Create execution record from a tool result."""
        now = datetime.now(UTC).isoformat()

        insert_data: dict[str, Any] = {
            "run_id": str(run_id),
            "tool_name": tool_name,
            "status": status,
            "input_params": input_params or {},
            "started_at": now,
            "completed_at": now,
            "retry_count": retry_count,
        }

        if output_data:
            insert_data["output_data"] = output_data
        if error_message:
            insert_data["error_message"] = error_message
        if duration_ms:
            insert_data["duration_ms"] = duration_ms

        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.insert(insert_data).select(),
                operation="create_from_tool_result",
            )
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to create tool execution: {e}")
            raise

    async def create_many_from_results(
        self,
        run_id: UUID,
        tool_results: list[dict[str, Any]],
    ) -> list[ToolExecution]:
        """
        Batch create executions from ToolResult list.

        Args:
            run_id: Run ID for all executions
            tool_results: List of ToolResult dicts from state

        Returns:
            List of created execution records
        """
        if not tool_results:
            return []

        now = datetime.now(UTC).isoformat()
        insert_data = []

        for result in tool_results:
            row: dict[str, Any] = {
                "run_id": str(run_id),
                "tool_name": result.get("tool_name", "unknown"),
                "status": result.get("status", "failed"),
                "started_at": now,
                "completed_at": now,
                "input_params": {},
            }

            if result.get("data"):
                row["output_data"] = result["data"]
            if result.get("error"):
                row["error_message"] = result["error"]
            if result.get("duration_ms"):
                row["duration_ms"] = result["duration_ms"]

            insert_data.append(row)

        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.insert(insert_data).select(),
                operation="create_many_from_results",
            )
            return [self.entity_class.model_validate(row) for row in result]
        except Exception as e:
            logger.error(f"Failed to batch create tool executions: {e}")
            raise

    async def get_by_run(self, run_id: UUID) -> list[ToolExecution]:
        """Get all executions for a run."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*").eq("run_id", str(run_id)).order("started_at"),
                operation="get_by_run",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get executions for run {run_id}: {e}")
            raise

    async def get_failed(self, run_id: UUID) -> list[ToolExecution]:
        """Get failed executions for a run."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*").eq("run_id", str(run_id)).eq("status", "failed"),
                operation="get_failed",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get failed executions for run {run_id}: {e}")
            raise

    async def get_by_tool(
        self,
        run_id: UUID,
        tool_name: str,
    ) -> list[ToolExecution]:
        """Get executions for a specific tool in a run."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*")
                .eq("run_id", str(run_id))
                .eq("tool_name", tool_name)
                .order("started_at"),
                operation="get_by_tool",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get executions for tool {tool_name}: {e}")
            raise

    async def update_status(
        self,
        id: UUID,
        status: Literal["pending", "running", "success", "failed", "skipped"],
        *,
        output_data: dict[str, Any] | None = None,
        error_message: str | None = None,
        duration_ms: int | None = None,
    ) -> ToolExecution | None:
        """Update execution status."""
        update_data: dict[str, Any] = {"status": status}

        if status in ("success", "failed", "skipped"):
            update_data["completed_at"] = datetime.now(UTC).isoformat()

        if output_data is not None:
            update_data["output_data"] = output_data
        if error_message is not None:
            update_data["error_message"] = error_message
        if duration_ms is not None:
            update_data["duration_ms"] = duration_ms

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
            logger.error(f"Failed to update execution status {id}: {e}")
            raise

    async def increment_retry(self, id: UUID) -> ToolExecution | None:
        """Increment retry count for an execution."""
        current = await self.get(id)
        if not current:
            return None

        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.update({"retry_count": current.retry_count + 1})
                .eq("id", str(id))
                .select(),
                operation="increment_retry",
            )
            if not result:
                return None
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to increment retry for {id}: {e}")
            raise

    async def get_summary(self, run_id: UUID) -> dict[str, Any]:
        """
        Get execution summary for a run.

        Returns:
            Dict with status counts and total duration
        """
        executions = await self.get_by_run(run_id)

        status_counts = {
            "pending": 0,
            "running": 0,
            "success": 0,
            "failed": 0,
            "skipped": 0,
        }

        total_duration_ms = 0
        tool_durations: dict[str, int] = {}

        for ex in executions:
            status_counts[ex.status] = status_counts.get(ex.status, 0) + 1
            if ex.duration_ms:
                total_duration_ms += ex.duration_ms
                tool_durations[ex.tool_name] = (
                    tool_durations.get(ex.tool_name, 0) + ex.duration_ms
                )

        return {
            "total_executions": len(executions),
            "status_counts": status_counts,
            "total_duration_ms": total_duration_ms,
            "tool_durations": tool_durations,
        }
