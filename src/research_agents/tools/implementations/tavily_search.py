"""Tavily web search tool implementation."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from research_agents.core.config import get_settings
from research_agents.core.exceptions import MockDataError, ToolExecutionError
from research_agents.core.state import ToolResult

from ..base import BaseTool, ToolContext
from ..mock_loader import MockDataLoader
from ..registry import ToolRegistry

logger = logging.getLogger(__name__)

TAVILY_API_URL = "https://api.tavily.com/search"


@ToolRegistry.register("tavily_search")
class TavilySearchTool(BaseTool):
    """
    Web search tool using Tavily API.

    Performs research-focused web searches with content extraction.
    Tavily is optimized for AI agents and provides clean, relevant
    content from search results.

    Parameters (via extra_params):
        max_results: int (1-20, default 10)
        search_depth: "basic" | "advanced" (default "advanced")
        include_domains: list[str] - domains to include
        exclude_domains: list[str] - domains to exclude
    """

    def __init__(self, mock_loader: MockDataLoader | None = None):
        """
        Initialize the Tavily search tool.

        Args:
            mock_loader: Optional mock loader for test mode.
                        Creates default loader if not provided.
        """
        self._mock_loader = mock_loader or MockDataLoader()

    @property
    def name(self) -> str:
        return "tavily_search"

    @property
    def description(self) -> str:
        return "Research-focused web search with content extraction"

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "max_results": {
                    "type": "integer",
                    "default": 10,
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Maximum number of results to return",
                },
                "search_depth": {
                    "type": "string",
                    "enum": ["basic", "advanced"],
                    "default": "advanced",
                    "description": "Search depth (advanced includes more content)",
                },
                "include_domains": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Domains to include in search",
                },
                "exclude_domains": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Domains to exclude from search",
                },
            },
        }

    async def execute(self, context: ToolContext) -> ToolResult:
        """
        Execute live Tavily search.

        Makes an API call to Tavily to search the web and returns
        results with extracted content.

        Args:
            context: Execution context with query and parameters

        Returns:
            ToolResult with search results

        Raises:
            ToolExecutionError: On API errors or missing configuration
        """
        start_time = time.monotonic()

        settings = get_settings()
        api_key = settings.get_tavily_key()

        if not api_key:
            raise ToolExecutionError(
                "TAVILY_API_KEY not configured",
                tool_name=self.name,
                is_retryable=False,
            )

        # Build request payload
        payload: dict[str, Any] = {
            "query": context.query,
            "api_key": api_key,
            "search_depth": context.extra_params.get("search_depth", "advanced"),
            "max_results": context.extra_params.get("max_results", 10),
            "include_answer": True,
            "include_raw_content": False,
        }

        # Add optional domain filters
        if domains := context.extra_params.get("include_domains"):
            payload["include_domains"] = domains
        if domains := context.extra_params.get("exclude_domains"):
            payload["exclude_domains"] = domains

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(TAVILY_API_URL, json=payload)
                response.raise_for_status()
                data = response.json()

            duration_ms = int((time.monotonic() - start_time) * 1000)

            logger.debug(
                f"Tavily search completed: query={context.query!r}, "
                f"results={len(data.get('results', []))}, duration={duration_ms}ms"
            )

            return ToolResult(
                tool_name=self.name,
                status="success",
                data={
                    "answer": data.get("answer"),
                    "results": data.get("results", []),
                    "query": context.query,
                },
                error=None,
                duration_ms=duration_ms,
            )

        except httpx.HTTPStatusError as e:
            is_retryable = e.response.status_code >= 500
            raise ToolExecutionError(
                f"Tavily API error: {e.response.status_code}",
                tool_name=self.name,
                is_retryable=is_retryable,
                details={"status_code": e.response.status_code},
            ) from e

        except httpx.RequestError as e:
            raise ToolExecutionError(
                f"Tavily request failed: {e}",
                tool_name=self.name,
                is_retryable=True,
            ) from e

    async def execute_mock(self, context: ToolContext) -> ToolResult:
        """
        Execute with mock data from golden scenario.

        Loads frozen test data from the scenario's tavily_search.json file.

        Args:
            context: Execution context with scenario_id

        Returns:
            ToolResult with mock data

        Raises:
            ToolExecutionError: If mock data cannot be loaded
        """
        start_time = time.monotonic()

        if not context.scenario_id:
            raise ToolExecutionError(
                "Test mode requires scenario_id in context",
                tool_name=self.name,
                is_retryable=False,
            )

        try:
            mock_data = self._mock_loader.get_tool_response(
                scenario_id=context.scenario_id,
                tool_name=self.name,
                query=context.query,
            )

            duration_ms = int((time.monotonic() - start_time) * 1000)

            logger.debug(
                f"Tavily mock execution: scenario={context.scenario_id}, "
                f"query={context.query!r}, duration={duration_ms}ms"
            )

            return ToolResult(
                tool_name=self.name,
                status="success",
                data=mock_data,
                error=None,
                duration_ms=duration_ms,
            )

        except MockDataError as e:
            raise ToolExecutionError(
                f"Failed to load mock data: {e}",
                tool_name=self.name,
                is_retryable=False,
            ) from e
