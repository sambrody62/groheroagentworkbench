"""Initialize node - Entry point for the research pipeline.

This node sets up the initial state from run configuration,
validates tools, and optionally loads cross-run context.
"""

from __future__ import annotations

import logging
from typing import Any

from research_agents.core.state import ResearchState
from research_agents.tools import ToolRegistry, discover_tools

logger = logging.getLogger(__name__)


async def initialize_run(state: ResearchState) -> dict[str, Any]:
    """
    Initialize the pipeline run from configuration.

    This is the entry point node that:
    1. Validates enabled_tools against the ToolRegistry
    2. Sets pending_tools to the validated tool list
    3. Sets current_phase to "tool_execution"
    4. Optionally loads cross-run context (future enhancement)

    Args:
        state: Initial ResearchState with run configuration

    Returns:
        State updates with validated pending_tools and phase set

    Note:
        Cross-run context loading (previous_run_findings) is currently
        a placeholder. Full implementation requires DB repository access
        which will be added in Phase 5.
    """
    run_id = state.get("run_id")
    template_id = state.get("template_id")
    enabled_tools = state.get("enabled_tools", [])
    cross_run_context = state.get("cross_run_context", "none")

    logger.info(
        f"Initializing run {run_id} with template {template_id}, "
        f"enabled_tools={enabled_tools}, cross_run_context={cross_run_context}"
    )

    # Ensure tools are discovered
    discover_tools()
    registry = ToolRegistry.get_instance()

    # Validate enabled tools and filter out unregistered ones
    validated_tools: list[str] = []
    for tool_name in enabled_tools:
        if registry.is_registered(tool_name):
            validated_tools.append(tool_name)
        else:
            logger.warning(f"Tool '{tool_name}' not found in registry, skipping")

    if not validated_tools:
        logger.error("No valid tools found in enabled_tools")
        return {
            "pending_tools": [],
            "current_phase": "tool_execution",
            "errors": [
                {
                    "type": "initialization_error",
                    "message": "No valid tools found in enabled_tools",
                    "enabled_tools": enabled_tools,
                }
            ],
        }

    # Load cross-run context if enabled
    previous_findings: list[dict[str, Any]] = []
    if cross_run_context != "none":
        # TODO: Implement cross-run context loading in Phase 5
        # This will query the most recent successful run for this template
        # and load its synthesized_insights
        logger.info(f"Cross-run context mode: {cross_run_context} (not yet implemented)")

    logger.info(f"Initialization complete: {len(validated_tools)} tools validated")

    return {
        "pending_tools": validated_tools,
        "current_phase": "tool_execution",
        "previous_run_findings": previous_findings,
    }
