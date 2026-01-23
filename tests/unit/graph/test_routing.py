"""Tests for routing logic."""

from __future__ import annotations

from uuid import uuid4

from research_agents.core.state import ToolResult, create_initial_state
from research_agents.graph.routing.retry_router import retry_router


class TestRetryRouter:
    """Tests for retry_router conditional edge."""

    def test_routes_to_tool_manager_when_retry_queue_not_empty(self) -> None:
        """Should route back to tool_manager if retry_queue has items."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test",
            instruction_prompt="test",
            enabled_tools=["tavily_search"],
        )
        # Manually set retry_queue
        state = dict(state)  # Make mutable copy
        state["retry_queue"] = [("tavily_search", 1)]
        state["tool_results"] = [
            ToolResult(
                tool_name="tavily_search",
                status="failed",
                data=None,
                error="Timeout",
                duration_ms=100,
            )
        ]

        result = retry_router(state)  # type: ignore[arg-type]
        assert result == "tool_manager"

    def test_routes_to_extract_claims_when_some_tools_succeeded(self) -> None:
        """Should route to extract_claims if at least one tool succeeded."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test",
            instruction_prompt="test",
            enabled_tools=["tavily_search", "firecrawl_scrape"],
        )
        state = dict(state)
        state["retry_queue"] = []
        state["tool_results"] = [
            ToolResult(
                tool_name="tavily_search",
                status="success",
                data={"results": []},
                error=None,
                duration_ms=100,
            ),
            ToolResult(
                tool_name="firecrawl_scrape",
                status="failed",
                data=None,
                error="Connection error",
                duration_ms=50,
            ),
        ]

        result = retry_router(state)  # type: ignore[arg-type]
        assert result == "extract_claims"

    def test_routes_to_error_handler_when_all_tools_failed(self) -> None:
        """Should route to error_handler if all tools failed and nothing to retry."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test",
            instruction_prompt="test",
            enabled_tools=["tavily_search", "firecrawl_scrape"],
        )
        state = dict(state)
        state["retry_queue"] = []
        state["tool_results"] = [
            ToolResult(
                tool_name="tavily_search",
                status="failed",
                data=None,
                error="API error",
                duration_ms=100,
            ),
            ToolResult(
                tool_name="firecrawl_scrape",
                status="failed",
                data=None,
                error="Connection error",
                duration_ms=50,
            ),
        ]

        result = retry_router(state)  # type: ignore[arg-type]
        assert result == "error_handler"

    def test_routes_to_error_handler_when_no_results(self) -> None:
        """Should route to error_handler if no tool results at all."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test",
            instruction_prompt="test",
            enabled_tools=["tavily_search"],
        )
        state = dict(state)
        state["retry_queue"] = []
        state["tool_results"] = []

        result = retry_router(state)  # type: ignore[arg-type]
        assert result == "error_handler"

    def test_routes_to_extract_claims_when_all_tools_succeeded(self) -> None:
        """Should route to extract_claims if all tools succeeded."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test",
            instruction_prompt="test",
            enabled_tools=["tavily_search", "firecrawl_scrape"],
        )
        state = dict(state)
        state["retry_queue"] = []
        state["tool_results"] = [
            ToolResult(
                tool_name="tavily_search",
                status="success",
                data={"results": []},
                error=None,
                duration_ms=100,
            ),
            ToolResult(
                tool_name="firecrawl_scrape",
                status="success",
                data={"content": "test"},
                error=None,
                duration_ms=150,
            ),
        ]

        result = retry_router(state)  # type: ignore[arg-type]
        assert result == "extract_claims"

    def test_retry_queue_takes_priority_over_successful_results(self) -> None:
        """Retry queue should be checked first, even with successful results."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test",
            instruction_prompt="test",
            enabled_tools=["tavily_search", "firecrawl_scrape"],
        )
        state = dict(state)
        state["retry_queue"] = [("firecrawl_scrape", 1)]
        state["tool_results"] = [
            ToolResult(
                tool_name="tavily_search",
                status="success",
                data={"results": []},
                error=None,
                duration_ms=100,
            ),
        ]

        result = retry_router(state)  # type: ignore[arg-type]
        assert result == "tool_manager"
