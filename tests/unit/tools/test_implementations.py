"""Tests for tool implementations (tavily_search, firecrawl_scrape)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from research_agents.core.exceptions import ToolExecutionError
from research_agents.tools.base import ToolContext
from research_agents.tools.implementations.firecrawl_scrape import FirecrawlScrapeTool
from research_agents.tools.implementations.tavily_search import TavilySearchTool
from research_agents.tools.mock_loader import GOLDEN_SCENARIOS_DIR, MockDataLoader


class TestTavilySearchTool:
    """Tests for TavilySearchTool."""

    @pytest.fixture
    def tool(self) -> TavilySearchTool:
        """Create tool instance with real mock loader."""
        return TavilySearchTool(mock_loader=MockDataLoader(scenarios_dir=GOLDEN_SCENARIOS_DIR))

    @pytest.fixture
    def live_context(self) -> ToolContext:
        """Create context for live execution."""
        return ToolContext(
            run_id=uuid4(),
            query="test search query",
            persona={"role": "researcher"},
            is_test_mode=False,
        )

    @pytest.fixture
    def test_context(self) -> ToolContext:
        """Create context for test mode execution."""
        return ToolContext(
            run_id=uuid4(),
            query="What are the main features and pricing of competitor X?",
            persona={},
            is_test_mode=True,
            scenario_id="scenario_001_competitor_research",
        )

    def test_tool_properties(self, tool: TavilySearchTool) -> None:
        """Tool has correct name and description."""
        assert tool.name == "tavily_search"
        assert "search" in tool.description.lower()
        assert tool.requires_api_key is True

    def test_parameters_schema(self, tool: TavilySearchTool) -> None:
        """Tool has valid parameters schema."""
        schema = tool.parameters_schema
        assert schema["type"] == "object"
        assert "max_results" in schema["properties"]
        assert "search_depth" in schema["properties"]

    @pytest.mark.asyncio
    async def test_execute_mock(self, tool: TavilySearchTool, test_context: ToolContext) -> None:
        """execute_mock() returns data from golden scenario."""
        result = await tool.execute_mock(test_context)

        assert result["status"] == "success"
        assert result["tool_name"] == "tavily_search"
        assert "results" in result["data"]
        assert len(result["data"]["results"]) > 0
        assert result["duration_ms"] >= 0

    @pytest.mark.asyncio
    async def test_execute_mock_no_scenario(self, tool: TavilySearchTool) -> None:
        """execute_mock() raises error without scenario_id."""
        context = ToolContext(
            run_id=uuid4(),
            query="test",
            persona={},
            is_test_mode=True,
            scenario_id="nonexistent_scenario",
        )

        with pytest.raises(ToolExecutionError):
            await tool.execute_mock(context)

    @pytest.mark.asyncio
    async def test_execute_no_api_key(
        self, tool: TavilySearchTool, live_context: ToolContext
    ) -> None:
        """execute() raises error when API key not configured."""
        with patch(
            "research_agents.tools.implementations.tavily_search.get_settings"
        ) as mock_settings:
            mock_settings.return_value = MagicMock(get_tavily_key=MagicMock(return_value=None))

            with pytest.raises(ToolExecutionError, match="TAVILY_API_KEY"):
                await tool.execute(live_context)

    @pytest.mark.asyncio
    async def test_execute_success(self, tool: TavilySearchTool, live_context: ToolContext) -> None:
        """execute() returns results on successful API call."""
        mock_response = {
            "answer": "Test answer",
            "results": [{"title": "Test", "url": "https://test.com", "content": "Content"}],
        }

        with patch(
            "research_agents.tools.implementations.tavily_search.get_settings"
        ) as mock_settings:
            mock_settings.return_value = MagicMock(
                get_tavily_key=MagicMock(return_value="test-key")
            )

            with patch("httpx.AsyncClient") as mock_client_class:
                mock_client = AsyncMock()
                mock_response_obj = MagicMock()
                mock_response_obj.json.return_value = mock_response
                mock_response_obj.raise_for_status = MagicMock()
                mock_client.post = AsyncMock(return_value=mock_response_obj)
                mock_client_class.return_value.__aenter__ = AsyncMock(return_value=mock_client)
                mock_client_class.return_value.__aexit__ = AsyncMock()

                result = await tool.execute(live_context)

        assert result["status"] == "success"
        assert result["data"]["answer"] == "Test answer"
        assert len(result["data"]["results"]) == 1

    @pytest.mark.asyncio
    async def test_run_routes_correctly(
        self, tool: TavilySearchTool, test_context: ToolContext
    ) -> None:
        """run() routes to mock execution in test mode."""
        result = await tool.run(test_context)

        assert result["status"] == "success"
        assert "results" in result["data"]


class TestFirecrawlScrapeTool:
    """Tests for FirecrawlScrapeTool."""

    @pytest.fixture
    def tool(self) -> FirecrawlScrapeTool:
        """Create tool instance with real mock loader."""
        return FirecrawlScrapeTool(mock_loader=MockDataLoader(scenarios_dir=GOLDEN_SCENARIOS_DIR))

    @pytest.fixture
    def live_context(self) -> ToolContext:
        """Create context for live execution."""
        return ToolContext(
            run_id=uuid4(),
            query="scrape test",
            persona={},
            is_test_mode=False,
            extra_params={"url": "https://example.com"},
        )

    @pytest.fixture
    def test_context(self) -> ToolContext:
        """Create context for test mode execution."""
        return ToolContext(
            run_id=uuid4(),
            query="scrape competitor pricing",
            persona={},
            is_test_mode=True,
            scenario_id="scenario_001_competitor_research",
            extra_params={"url": "https://competitor-x.com/pricing"},
        )

    def test_tool_properties(self, tool: FirecrawlScrapeTool) -> None:
        """Tool has correct name and description."""
        assert tool.name == "firecrawl_scrape"
        assert "scrape" in tool.description.lower() or "extract" in tool.description.lower()
        assert tool.requires_api_key is True

    def test_parameters_schema(self, tool: FirecrawlScrapeTool) -> None:
        """Tool has valid parameters schema with required url."""
        schema = tool.parameters_schema
        assert schema["type"] == "object"
        assert "url" in schema["properties"]
        assert "url" in schema["required"]

    @pytest.mark.asyncio
    async def test_execute_mock(self, tool: FirecrawlScrapeTool, test_context: ToolContext) -> None:
        """execute_mock() returns data from golden scenario."""
        result = await tool.execute_mock(test_context)

        assert result["status"] == "success"
        assert result["tool_name"] == "firecrawl_scrape"
        assert "content" in result["data"]
        assert "Pricing" in result["data"]["content"]

    @pytest.mark.asyncio
    async def test_execute_no_api_key(
        self, tool: FirecrawlScrapeTool, live_context: ToolContext
    ) -> None:
        """execute() raises error when API key not configured."""
        with patch(
            "research_agents.tools.implementations.firecrawl_scrape.get_settings"
        ) as mock_settings:
            mock_settings.return_value = MagicMock(get_firecrawl_key=MagicMock(return_value=None))

            with pytest.raises(ToolExecutionError, match="FIRECRAWL_API_KEY"):
                await tool.execute(live_context)

    @pytest.mark.asyncio
    async def test_execute_no_url(self, tool: FirecrawlScrapeTool) -> None:
        """execute() raises error when URL not provided."""
        context = ToolContext(
            run_id=uuid4(),
            query="test",
            persona={},
            is_test_mode=False,
            extra_params={},  # No URL
        )

        with patch(
            "research_agents.tools.implementations.firecrawl_scrape.get_settings"
        ) as mock_settings:
            mock_settings.return_value = MagicMock(
                get_firecrawl_key=MagicMock(return_value="test-key")
            )

            with pytest.raises(ToolExecutionError, match="URL required"):
                await tool.execute(context)

    @pytest.mark.asyncio
    async def test_execute_success(
        self, tool: FirecrawlScrapeTool, live_context: ToolContext
    ) -> None:
        """execute() returns content on successful API call."""
        mock_response = {
            "data": {
                "markdown": "# Test Page\n\nContent here",
                "metadata": {"title": "Test Page"},
            }
        }

        with patch(
            "research_agents.tools.implementations.firecrawl_scrape.get_settings"
        ) as mock_settings:
            mock_settings.return_value = MagicMock(
                get_firecrawl_key=MagicMock(return_value="test-key")
            )

            with patch("httpx.AsyncClient") as mock_client_class:
                mock_client = AsyncMock()
                mock_response_obj = MagicMock()
                mock_response_obj.json.return_value = mock_response
                mock_response_obj.raise_for_status = MagicMock()
                mock_client.post = AsyncMock(return_value=mock_response_obj)
                mock_client_class.return_value.__aenter__ = AsyncMock(return_value=mock_client)
                mock_client_class.return_value.__aexit__ = AsyncMock()

                result = await tool.execute(live_context)

        assert result["status"] == "success"
        assert "# Test Page" in result["data"]["content"]

    @pytest.mark.asyncio
    async def test_run_routes_correctly(
        self, tool: FirecrawlScrapeTool, test_context: ToolContext
    ) -> None:
        """run() routes to mock execution in test mode."""
        result = await tool.run(test_context)

        assert result["status"] == "success"
        assert "content" in result["data"]


class TestToolDiscovery:
    """Tests for tool discovery."""

    def test_discover_tools_registers_implementations(self) -> None:
        """discover_tools() registers all implementations."""
        import importlib
        import sys

        from research_agents.tools.registry import ToolRegistry

        # Reset and remove cached imports to ensure fresh registration
        ToolRegistry.reset()

        # Remove cached modules to force re-registration
        modules_to_remove = [
            k for k in sys.modules if k.startswith("research_agents.tools.implementations")
        ]
        for mod in modules_to_remove:
            del sys.modules[mod]

        # Re-import to trigger registration
        import research_agents.tools.implementations  # noqa: F401

        importlib.reload(research_agents.tools.implementations)

        registry = ToolRegistry.get_instance()
        tools = registry.list_tools()

        assert "tavily_search" in tools
        assert "firecrawl_scrape" in tools

    def test_implementations_are_importable(self) -> None:
        """Tool implementations can be imported directly."""
        from research_agents.tools.implementations import (
            FirecrawlScrapeTool,
            TavilySearchTool,
        )

        assert TavilySearchTool is not None
        assert FirecrawlScrapeTool is not None
