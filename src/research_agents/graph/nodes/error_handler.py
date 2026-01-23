"""Error handler node - Terminal for unrecoverable errors.

This node handles cases where the pipeline cannot continue,
such as when all tools fail permanently.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from research_agents.core.state import ResearchState

logger = logging.getLogger(__name__)


class FailureType(str, Enum):
    """Classification of pipeline failure types."""

    ALL_TOOLS_FAILED = "all_tools_failed"
    EXTRACTION_FAILED = "extraction_failed"
    SYNTHESIS_FAILED = "synthesis_failed"
    INITIALIZATION_FAILED = "initialization_failed"
    UNKNOWN = "unknown"


def _classify_failure(state: ResearchState) -> FailureType:
    """
    Classify the type of pipeline failure.

    Args:
        state: Current ResearchState

    Returns:
        FailureType enum value
    """
    errors = state.get("errors", [])
    tool_results = state.get("tool_results", [])
    extracted_claims = state.get("extracted_claims", [])
    current_phase = state.get("current_phase", "")

    # Check for initialization errors
    init_errors = [e for e in errors if e.get("type") == "initialization_error"]
    if init_errors:
        return FailureType.INITIALIZATION_FAILED

    # Check if all tools failed
    if tool_results:
        successful = any(r.get("status") == "success" for r in tool_results)
        if not successful:
            return FailureType.ALL_TOOLS_FAILED

    # Check for extraction errors
    extraction_errors = [e for e in errors if "extraction" in e.get("type", "").lower()]
    if extraction_errors and not extracted_claims:
        return FailureType.EXTRACTION_FAILED

    # Check for synthesis errors
    synthesis_errors = [e for e in errors if "embedding" in e.get("type", "").lower()]
    if synthesis_errors and current_phase == "synthesis":
        return FailureType.SYNTHESIS_FAILED

    return FailureType.UNKNOWN


def _aggregate_error_summary(errors: list[dict[str, Any]]) -> str:
    """
    Create a human-readable summary of all errors.

    Args:
        errors: List of error dictionaries

    Returns:
        Formatted error summary string
    """
    if not errors:
        return "No specific errors recorded"

    lines = []
    for i, error in enumerate(errors, 1):
        error_type = error.get("type", "unknown")
        message = error.get("message", "No message")
        lines.append(f"  {i}. [{error_type}] {message}")

    return "\n".join(lines)


async def error_handler(state: ResearchState) -> dict[str, Any]:
    """
    Handle unrecoverable pipeline errors.

    This node:
    1. Aggregates all errors from the run
    2. Classifies the failure type
    3. Logs comprehensive error summary
    4. Updates run status to failed (in DB - Phase 5)
    5. Sets current_phase to "error"

    Args:
        state: Current ResearchState

    Returns:
        State updates with error summary and current_phase

    Note:
        Database status update is currently a placeholder.
        Full implementation requires DB repository access
        which will be added in Phase 5.
    """
    run_id = state.get("run_id")
    errors = state.get("errors", [])
    tool_results = state.get("tool_results", [])

    # Classify failure
    failure_type = _classify_failure(state)

    # Create error summary
    error_summary = _aggregate_error_summary(errors)

    # Log comprehensive error information
    logger.error(
        f"Pipeline failed for run {run_id}\n"
        f"Failure type: {failure_type.value}\n"
        f"Tool results: {len(tool_results)} "
        f"({sum(1 for r in tool_results if r.get('status') == 'success')} success, "
        f"{sum(1 for r in tool_results if r.get('status') == 'failed')} failed)\n"
        f"Errors:\n{error_summary}"
    )

    # TODO: Update database in Phase 5
    # This will involve:
    # - Update agent_runs.status = "failed"
    # - Update agent_runs.error_message with summary
    # - Update agent_runs.completed_at

    # Create summary error for state
    summary_error = {
        "type": "pipeline_failure",
        "failure_type": failure_type.value,
        "message": f"Pipeline failed with {len(errors)} errors",
        "error_summary": error_summary,
        "timestamp": datetime.now(UTC).isoformat(),
    }

    return {
        "current_phase": "error",
        "errors": [summary_error],
    }
