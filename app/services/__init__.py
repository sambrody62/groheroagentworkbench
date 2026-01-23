"""Service layer for business logic and database operations."""

from .database import (
    check_db_health,
    create_template,
    duplicate_template,
    get_dashboard_stats,
    get_run,
    get_run_executions,
    get_run_findings,
    get_run_insights,
    get_template,
    list_runs,
    list_templates,
    update_template,
)
from .polling import poll_run_status, streamlit_poll_widget
from .runner import ResearchRunner, get_runner

__all__ = [
    # Database
    "check_db_health",
    "list_templates",
    "get_template",
    "create_template",
    "update_template",
    "duplicate_template",
    "list_runs",
    "get_run",
    "get_run_findings",
    "get_run_insights",
    "get_run_executions",
    "get_dashboard_stats",
    # Runner
    "ResearchRunner",
    "get_runner",
    # Polling
    "poll_run_status",
    "streamlit_poll_widget",
]
