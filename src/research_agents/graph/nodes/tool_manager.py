"""Tool manager node - Orchestrates parallel tool execution.

This node executes pending tools in parallel with retry support.
Failed tools are added to the retry queue for subsequent attempts.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any
from uuid import UUID

from research_agents.core.config import get_settings
from research_agents.core.exceptions import ToolExecutionError, ToolNotFoundError
from research_agents.core.state import ResearchState, ToolResult
from research_agents.tools.base import BaseTool, ToolContext
from research_agents.tools.registry import ToolRegistry, discover_tools

logger = logging.getLogger(__name__)

# Constants
MAX_TOOL_RETRIES = 2
MAX_CONCURRENT_TOOLS = 5


async def _execute_single_tool(
    tool: BaseTool,
    context: ToolContext,
    timeout_seconds: float,
) -> ToolResult:
    """
    Execute a single tool with timeout handling.

    Args:
        tool: Tool instance to execute
        context: Execution context
        timeout_seconds: Maximum execution time

    Returns:
        ToolResult with success/failure status
    """
    start_time = time.time()
    tool_name = tool.name

    try:
        # Execute with timeout
        result = await asyncio.wait_for(
            tool.run(context),
            timeout=timeout_seconds,
        )
        return result

    except TimeoutError:
        duration_ms = int((time.time() - start_time) * 1000)
        logger.warning(f"Tool '{tool_name}' timed out after {timeout_seconds}s")
        return ToolResult(
            tool_name=tool_name,
            status="failed",
            data=None,
            error=f"Timeout after {timeout_seconds}s",
            duration_ms=duration_ms,
        )

    except ToolExecutionError as e:
        duration_ms = int((time.time() - start_time) * 1000)
        logger.warning(f"Tool '{tool_name}' execution error: {e}")
        return ToolResult(
            tool_name=tool_name,
            status="failed",
            data=None,
            error=str(e),
            duration_ms=duration_ms,
        )

    except Exception as e:
        duration_ms = int((time.time() - start_time) * 1000)
        logger.exception(f"Tool '{tool_name}' unexpected error: {e}")
        return ToolResult(
            tool_name=tool_name,
            status="failed",
            data=None,
            error=f"Unexpected error: {e!s}",
            duration_ms=duration_ms,
        )


def _is_retryable_error(error: str | None) -> bool:
    """
    Determine if an error is retryable.

    Args:
        error: Error message string

    Returns:
        True if the error suggests a transient failure
    """
    if not error:
        return False

    error_lower = error.lower()
    retryable_indicators = [
        "timeout",
        "rate limit",
        "429",
        "too many requests",
        "connection",
        "502",
        "503",
        "504",
        "overloaded",
        "temporarily unavailable",
    ]
    return any(indicator in error_lower for indicator in retryable_indicators)


async def tool_manager(state: ResearchState) -> dict[str, Any]:
    """
    Execute pending tools in parallel with retry support.

    This node:
    1. Gets tools from pending_tools or retry_queue
    2. Builds ToolContext for each tool
    3. Executes tools in parallel (up to MAX_CONCURRENT_TOOLS)
    4. Collects results, separating successes from failures
    5. Adds retryable failures to retry_queue

    Args:
        state: Current ResearchState

    Returns:
        State updates with tool_results, cleared pending_tools,
        updated retry_queue, and any errors

    Flow after this node:
        - retry_router decides whether to retry, continue, or error
    """
    run_id = state.get("run_id")
    pending_tools = state.get("pending_tools", [])
    retry_queue = state.get("retry_queue", [])
    target_query = state.get("target_query", "")
    target_persona = state.get("target_persona", {})
    is_test_mode = state.get("is_test_mode", False)

    logger.info(
        f"Tool manager starting for run {run_id}: "
        f"pending={len(pending_tools)}, retry_queue={len(retry_queue)}"
    )

    # Ensure tools are discovered
    discover_tools()
    registry = ToolRegistry.get_instance()

    # Get settings for timeout
    settings = get_settings()
    timeout_seconds = getattr(settings, "default_timeout_seconds", 30.0)

    # Determine which tools to execute this round
    tools_to_execute: list[tuple[str, int]] = []

    # First, add pending tools (first attempt = retry_count 0)
    for tool_name in pending_tools:
        tools_to_execute.append((tool_name, 0))

    # Then, process retry queue items (move to pending)
    for tool_name, retry_count in retry_queue:
        tools_to_execute.append((tool_name, retry_count))

    if not tools_to_execute:
        logger.warning("No tools to execute")
        return {
            "pending_tools": [],
            "retry_queue": [],
            "errors": [{"type": "no_tools", "message": "No tools to execute"}],
        }

    # Get scenario_id for test mode
    # In a real implementation, this would come from the state
    # For now, we use a convention-based approach
    scenario_id = state.get("scenario_id") if is_test_mode else None

    # Build tool instances and contexts
    tool_tasks: list[tuple[BaseTool, ToolContext, int]] = []

    for tool_name, retry_count in tools_to_execute:
        try:
            tool = registry.get(tool_name)
            context = ToolContext(
                run_id=run_id or UUID("00000000-0000-0000-0000-000000000000"),
                query=target_query,
                persona=target_persona,
                is_test_mode=is_test_mode,
                scenario_id=scenario_id if is_test_mode else None,
            )
            tool_tasks.append((tool, context, retry_count))
        except ToolNotFoundError:
            logger.warning(f"Tool '{tool_name}' not found, skipping")

    if not tool_tasks:
        logger.error("No valid tools to execute after lookup")
        return {
            "pending_tools": [],
            "retry_queue": [],
            "errors": [{"type": "no_valid_tools", "message": "All tools failed lookup"}],
        }

    # Execute tools in parallel with concurrency limit
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_TOOLS)

    async def execute_with_semaphore(
        tool: BaseTool, context: ToolContext, retry_count: int
    ) -> tuple[ToolResult, int]:
        async with semaphore:
            result = await _execute_single_tool(tool, context, timeout_seconds)
            return result, retry_count

    # Run all tools concurrently
    tasks = [execute_with_semaphore(tool, ctx, rc) for tool, ctx, rc in tool_tasks]
    results_with_counts = await asyncio.gather(*tasks)

    # Process results
    successful_results: list[ToolResult] = []
    new_retry_queue: list[tuple[str, int]] = []
    errors: list[dict[str, Any]] = []

    for result, retry_count in results_with_counts:
        if result["status"] == "success":
            successful_results.append(result)
            logger.info(f"Tool '{result['tool_name']}' succeeded")
        else:
            # Check if we should retry
            if retry_count < MAX_TOOL_RETRIES and _is_retryable_error(result["error"]):
                new_retry_queue.append((result["tool_name"], retry_count + 1))
                logger.info(
                    f"Tool '{result['tool_name']}' failed (attempt {retry_count + 1}), "
                    f"will retry (max {MAX_TOOL_RETRIES})"
                )
            else:
                # Add to errors, don't retry
                errors.append(
                    {
                        "type": "tool_execution_failed",
                        "tool_name": result["tool_name"],
                        "error": result["error"],
                        "retry_count": retry_count,
                    }
                )
                logger.warning(
                    f"Tool '{result['tool_name']}' failed permanently: {result['error']}"
                )
            # Still add failed results for visibility
            successful_results.append(result)

    logger.info(
        f"Tool manager complete: {len(successful_results)} results, "
        f"{len(new_retry_queue)} in retry queue, {len(errors)} errors"
    )

    return {
        "tool_results": successful_results,
        "pending_tools": [],  # Clear pending - now in results or retry_queue
        "retry_queue": new_retry_queue,
        "errors": errors,
    }
