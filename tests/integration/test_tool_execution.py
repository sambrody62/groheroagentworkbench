"""Integration tests for tool execution pipeline."""

from __future__ import annotations

from uuid import uuid4

import pytest

from research_agents.core.state import create_initial_state
from research_agents.graph.nodes.tool_manager import (
    _is_retryable_error,
    tool_manager,
)


class TestToolManagerIntegration:
    """Integration tests for tool_manager node."""

    @pytest.mark.asyncio
    async def test_executes_single_tool_successfully(self, mock_tools_registered: None) -> None:
        """Should execute a single tool and return results."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["mock_search"],
        )
        state = dict(state)
        state["pending_tools"] = ["mock_search"]

        result = await tool_manager(state)  # type: ignore[arg-type]

        assert len(result["tool_results"]) == 1
        assert result["tool_results"][0]["status"] == "success"
        assert result["tool_results"][0]["tool_name"] == "mock_search"
        assert result["pending_tools"] == []

    @pytest.mark.asyncio
    async def test_executes_multiple_tools_in_parallel(self, mock_tools_registered: None) -> None:
        """Should execute multiple tools in parallel."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["mock_search", "mock_scrape"],
        )
        state = dict(state)
        state["pending_tools"] = ["mock_search", "mock_scrape"]

        result = await tool_manager(state)  # type: ignore[arg-type]

        assert len(result["tool_results"]) == 2
        tool_names = {r["tool_name"] for r in result["tool_results"]}
        assert "mock_search" in tool_names
        assert "mock_scrape" in tool_names

    @pytest.mark.asyncio
    async def test_handles_mixed_success_and_failure(self, mock_tools_registered: None) -> None:
        """Should handle mixed success and failure results."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["mock_search", "mock_failing"],
        )
        state = dict(state)
        state["pending_tools"] = ["mock_search", "mock_failing"]

        result = await tool_manager(state)  # type: ignore[arg-type]

        # Should have results for both
        assert len(result["tool_results"]) == 2

        # Should have an error for the failing tool
        assert len(result["errors"]) > 0
        assert any(e["tool_name"] == "mock_failing" for e in result["errors"])

    @pytest.mark.asyncio
    async def test_clears_pending_tools_after_execution(self, mock_tools_registered: None) -> None:
        """Should clear pending_tools after execution."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["mock_search"],
        )
        state = dict(state)
        state["pending_tools"] = ["mock_search"]

        result = await tool_manager(state)  # type: ignore[arg-type]

        assert result["pending_tools"] == []

    @pytest.mark.asyncio
    async def test_processes_retry_queue_items(self, mock_tools_registered: None) -> None:
        """Should process items from retry_queue."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["mock_search"],
        )
        state = dict(state)
        state["pending_tools"] = []
        state["retry_queue"] = [("mock_search", 1)]

        result = await tool_manager(state)  # type: ignore[arg-type]

        assert len(result["tool_results"]) == 1
        assert result["tool_results"][0]["tool_name"] == "mock_search"
        assert result["retry_queue"] == []

    @pytest.mark.asyncio
    async def test_returns_error_when_no_tools_to_execute(
        self, mock_tools_registered: None
    ) -> None:
        """Should return error when no tools to execute."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=[],
        )
        state = dict(state)
        state["pending_tools"] = []
        state["retry_queue"] = []

        result = await tool_manager(state)  # type: ignore[arg-type]

        assert len(result["errors"]) > 0
        assert result["errors"][0]["type"] == "no_tools"


class TestRetryableErrors:
    """Tests for retry error classification."""

    def test_timeout_is_retryable(self) -> None:
        """Timeout errors should be retryable."""
        assert _is_retryable_error("Connection timeout after 30s")
        assert _is_retryable_error("TIMEOUT waiting for response")

    def test_rate_limit_is_retryable(self) -> None:
        """Rate limit errors should be retryable."""
        assert _is_retryable_error("Rate limit exceeded")
        assert _is_retryable_error("429 Too Many Requests")

    def test_connection_errors_are_retryable(self) -> None:
        """Connection errors should be retryable."""
        assert _is_retryable_error("Connection refused")
        assert _is_retryable_error("Failed to establish connection")

    def test_server_errors_are_retryable(self) -> None:
        """Server errors (5xx) should be retryable."""
        assert _is_retryable_error("502 Bad Gateway")
        assert _is_retryable_error("503 Service Unavailable")
        assert _is_retryable_error("504 Gateway Timeout")

    def test_permanent_errors_not_retryable(self) -> None:
        """Permanent errors should not be retryable."""
        assert not _is_retryable_error("Invalid API key")
        assert not _is_retryable_error("Authentication failed")
        assert not _is_retryable_error("Resource not found")

    def test_none_error_not_retryable(self) -> None:
        """None error should not be retryable."""
        assert not _is_retryable_error(None)
