"""Database service layer with sync wrappers for async repositories."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from uuid import UUID

from research_agents.db.client import get_db
from research_agents.db.models import (
    AgentRun,
    AgentTemplate,
    AgentTemplateCreate,
    AgentTemplateUpdate,
    AtomicFinding,
    SynthesizedInsight,
    ToolExecution,
)
from research_agents.db.repositories import (
    get_executions_repo,
    get_findings_repo,
    get_insights_repo,
    get_runs_repo,
    get_templates_repo,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def check_db_health() -> bool:
    """Check database connectivity."""
    try:
        db = get_db()
        return db.health_check()
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        return False


# --- Template Operations ---


def list_templates(*, active_only: bool = True) -> list[AgentTemplate]:
    """List all templates."""
    repo = get_templates_repo()
    if active_only:
        return asyncio.run(repo.get_active())
    return asyncio.run(repo.list())


def get_template(template_id: UUID) -> AgentTemplate | None:
    """Get template by ID."""
    repo = get_templates_repo()
    try:
        return asyncio.run(repo.get(template_id))
    except Exception:
        return None


def create_template(data: AgentTemplateCreate) -> AgentTemplate:
    """Create new template."""
    repo = get_templates_repo()
    return asyncio.run(repo.create(data))


def update_template(template_id: UUID, data: AgentTemplateUpdate) -> AgentTemplate | None:
    """Update template."""
    repo = get_templates_repo()
    return asyncio.run(repo.update(template_id, data))


def delete_template(template_id: UUID) -> bool:
    """Soft delete template by setting is_active to False."""
    repo = get_templates_repo()
    result = asyncio.run(repo.set_active(template_id, is_active=False))
    return result is not None


def duplicate_template(template_id: UUID, new_name: str) -> AgentTemplate | None:
    """Duplicate a template with a new name."""
    repo = get_templates_repo()
    return asyncio.run(repo.duplicate(template_id, new_name))


# --- Run Operations ---


def list_runs(
    *,
    template_id: UUID | None = None,
    status: str | None = None,
    since: datetime | None = None,
    limit: int = 50,
) -> list[AgentRun]:
    """List runs with optional filters."""
    repo = get_runs_repo()

    if template_id:
        runs = asyncio.run(repo.get_by_template(template_id, status=status, limit=limit))
    else:
        runs = asyncio.run(repo.get_recent(limit=limit, include_test=True))

    if status and not template_id:
        runs = [r for r in runs if r.status == status]
    if since:
        runs = [r for r in runs if r.created_at >= since]

    return runs


def get_run(run_id: UUID) -> AgentRun | None:
    """Get run by ID."""
    repo = get_runs_repo()
    try:
        return asyncio.run(repo.get(run_id))
    except Exception:
        return None


def get_run_findings(run_id: UUID) -> list[AtomicFinding]:
    """Get findings for a run."""
    repo = get_findings_repo()
    return asyncio.run(repo.list_by_run(run_id))


def get_run_insights(run_id: UUID) -> list[SynthesizedInsight]:
    """Get insights for a run."""
    repo = get_insights_repo()
    return asyncio.run(repo.list_by_run(run_id))


def get_run_executions(run_id: UUID) -> list[ToolExecution]:
    """Get tool executions for a run."""
    repo = get_executions_repo()
    return asyncio.run(repo.list_by_run(run_id))


# --- Aggregations ---


def get_dashboard_stats() -> dict:
    """Get stats for dashboard display."""
    try:
        templates = list_templates(active_only=True)
        recent_runs = list_runs(since=datetime.now(UTC) - timedelta(days=1))

        insights_count = 0
        for r in recent_runs:
            if r.status == "completed":
                insights = get_run_insights(r.id)
                insights_count += len(insights)

        return {
            "active_templates": len(templates),
            "runs_today": len(recent_runs),
            "insights_generated": insights_count,
        }
    except Exception as e:
        logger.error(f"Failed to get dashboard stats: {e}")
        return {
            "active_templates": 0,
            "runs_today": 0,
            "insights_generated": 0,
        }
