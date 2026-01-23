"""Firecrawl web scraping tool implementation."""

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

FIRECRAWL_API_URL = "https://api.firecrawl.dev/v1/scrape"


@ToolRegistry.register("firecrawl_scrape")
class FirecrawlScrapeTool(BaseTool):
    """
    Web scraping tool using Firecrawl API.

    Extracts clean content from web pages with JavaScript rendering.
    Firecrawl handles dynamic content, removes boilerplate, and
    returns markdown-formatted content.

    Parameters (via extra_params):
        url: str (required) - URL to scrape
        formats: list["markdown"|"html"|"text"] (default ["markdown"])
        include_tags: list[str] - HTML tags to include
        exclude_tags: list[str] - HTML tags to exclude
        wait_for: int - Wait time in ms for JS rendering
    """

    def __init__(self, mock_loader: MockDataLoader | None = None):
        """
        Initialize the Firecrawl scrape tool.

        Args:
            mock_loader: Optional mock loader for test mode.
                        Creates default loader if not provided.
        """
        self._mock_loader = mock_loader or MockDataLoader()

    @property
    def name(self) -> str:
        return "firecrawl_scrape"

    @property
    def description(self) -> str:
        return "Extract clean content from web pages with JS rendering"

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "URL to scrape (required)",
                },
                "formats": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["markdown", "html", "text"]},
                    "default": ["markdown"],
                    "description": "Output formats",
                },
                "include_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "HTML tags to include",
                },
                "exclude_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "HTML tags to exclude",
                },
                "wait_for": {
                    "type": "integer",
                    "default": 0,
                    "description": "Wait time in ms for JS rendering",
                },
            },
            "required": ["url"],
        }

    async def execute(self, context: ToolContext) -> ToolResult:
        """
        Execute live Firecrawl scrape.

        Makes an API call to Firecrawl to scrape a URL and returns
        clean extracted content in markdown format.

        Args:
            context: Execution context with URL in extra_params

        Returns:
            ToolResult with scraped content

        Raises:
            ToolExecutionError: On API errors or missing configuration
        """
        start_time = time.monotonic()

        settings = get_settings()
        api_key = settings.get_firecrawl_key()

        if not api_key:
            raise ToolExecutionError(
                "FIRECRAWL_API_KEY not configured",
                tool_name=self.name,
                is_retryable=False,
            )

        url = context.extra_params.get("url")
        if not url:
            raise ToolExecutionError(
                "URL required in extra_params",
                tool_name=self.name,
                is_retryable=False,
            )

        # Build request payload
        payload: dict[str, Any] = {
            "url": url,
            "formats": context.extra_params.get("formats", ["markdown"]),
        }

        # Add optional parameters
        if tags := context.extra_params.get("include_tags"):
            payload["includeTags"] = tags
        if tags := context.extra_params.get("exclude_tags"):
            payload["excludeTags"] = tags
        if wait := context.extra_params.get("wait_for"):
            payload["waitFor"] = wait

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        try:
            # Firecrawl can be slow for JS-heavy pages
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    FIRECRAWL_API_URL,
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                data = response.json()

            duration_ms = int((time.monotonic() - start_time) * 1000)

            # Extract content from response
            result_data = data.get("data", {})
            content = result_data.get("markdown", "")
            metadata = result_data.get("metadata", {})

            logger.debug(
                f"Firecrawl scrape completed: url={url}, "
                f"content_length={len(content)}, duration={duration_ms}ms"
            )

            return ToolResult(
                tool_name=self.name,
                status="success",
                data={
                    "url": url,
                    "content": content,
                    "metadata": metadata,
                },
                error=None,
                duration_ms=duration_ms,
            )

        except httpx.HTTPStatusError as e:
            is_retryable = e.response.status_code >= 500
            raise ToolExecutionError(
                f"Firecrawl API error: {e.response.status_code}",
                tool_name=self.name,
                is_retryable=is_retryable,
                details={"status_code": e.response.status_code, "url": url},
            ) from e

        except httpx.RequestError as e:
            raise ToolExecutionError(
                f"Firecrawl request failed: {e}",
                tool_name=self.name,
                is_retryable=True,
            ) from e

    async def execute_mock(self, context: ToolContext) -> ToolResult:
        """
        Execute with mock data from golden scenario.

        Loads frozen test data from the scenario's firecrawl_scrape.json file.
        Supports URL-specific responses via the "responses" format.

        Args:
            context: Execution context with scenario_id and URL in extra_params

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

        # Use URL as the query key for mock lookup
        url = context.extra_params.get("url", context.query)

        try:
            mock_data = self._mock_loader.get_tool_response(
                scenario_id=context.scenario_id,
                tool_name=self.name,
                query=url,
            )

            duration_ms = int((time.monotonic() - start_time) * 1000)

            logger.debug(
                f"Firecrawl mock execution: scenario={context.scenario_id}, "
                f"url={url}, duration={duration_ms}ms"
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
