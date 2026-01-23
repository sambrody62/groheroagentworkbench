"""Retry router - Conditional edge for tool execution flow control.

This router determines the next node after tool_manager based on:
- Whether there are items in the retry queue
- Whether any tools succeeded
- Whether all tools have failed permanently
"""

from __future__ import annotations

import logging
from typing import Literal

from research_agents.core.state import ResearchState

logger = logging.getLogger(__name__)

# Return type for conditional routing
RouterResult = Literal["tool_manager", "extract_claims", "error_handler"]


def retry_router(state: ResearchState) -> RouterResult:
    """
    Determine the next node after tool_manager.

    Routing logic:
    1. If retry_queue is not empty -> "tool_manager" (retry failed tools)
    2. If all tool_results have status == "failed" -> "error_handler"
    3. Otherwise -> "extract_claims" (proceed with successful results)

    Args:
        state: Current ResearchState after tool_manager execution

    Returns:
        Next node name: "tool_manager", "extract_claims", or "error_handler"
    """
    retry_queue = state.get("retry_queue", [])
    tool_results = state.get("tool_results", [])

    logger.debug(f"Retry router: {len(tool_results)} results, {len(retry_queue)} in retry queue")

    # If there are items to retry, go back to tool_manager
    if retry_queue:
        logger.info(f"Routing to tool_manager: {len(retry_queue)} tools to retry")
        return "tool_manager"

    # Check if any tools succeeded
    successful_results = [r for r in tool_results if r.get("status") == "success"]

    if not successful_results:
        # All tools failed and nothing to retry
        logger.warning("All tools failed, routing to error_handler")
        return "error_handler"

    # At least one tool succeeded, proceed to extraction
    logger.info(
        f"Routing to extract_claims: {len(successful_results)}/{len(tool_results)} tools succeeded"
    )
    return "extract_claims"
