"""Tests for tools/registry.py - ToolRegistry."""

from __future__ import annotations

import pytest

from research_agents.core.exceptions import ToolNotFoundError
from research_agents.tools.base import BaseTool, ToolContext
from research_agents.tools.registry import ToolRegistry


@pytest.fixture(autouse=True)
def reset_registry() -> None:
    """Reset registry before each test for isolation."""
    ToolRegistry.reset()
    yield
    ToolRegistry.reset()


class TestToolRegistry:
    """Tests for ToolRegistry singleton."""

    def test_singleton_pattern(self) -> None:
        """ToolRegistry follows singleton pattern."""
        registry1 = ToolRegistry.get_instance()
        registry2 = ToolRegistry.get_instance()
        assert registry1 is registry2

    def test_direct_instantiation_fails(self) -> None:
        """Cannot directly instantiate ToolRegistry after singleton exists."""
        ToolRegistry.get_instance()  # Create singleton
        with pytest.raises(RuntimeError, match="singleton"):
            ToolRegistry()

    def test_reset_clears_instance(self) -> None:
        """reset() clears the singleton instance."""
        registry1 = ToolRegistry.get_instance()
        ToolRegistry.reset()
        registry2 = ToolRegistry.get_instance()
        assert registry1 is not registry2

    def test_register_decorator(self) -> None:
        """@register decorator adds tool to registry."""

        @ToolRegistry.register("test_tool")
        class TestTool(BaseTool):
            @property
            def name(self) -> str:
                return "test_tool"

            @property
            def description(self) -> str:
                return "Test tool"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        registry = ToolRegistry.get_instance()
        assert "test_tool" in registry.list_tools()

    def test_get_returns_instance(self) -> None:
        """get() returns tool instance."""

        @ToolRegistry.register("get_test")
        class GetTestTool(BaseTool):
            @property
            def name(self) -> str:
                return "get_test"

            @property
            def description(self) -> str:
                return "Get test"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        registry = ToolRegistry.get_instance()
        tool = registry.get("get_test")
        assert isinstance(tool, GetTestTool)
        assert tool.name == "get_test"

    def test_get_caches_instance(self) -> None:
        """get() returns same instance on repeated calls."""

        @ToolRegistry.register("cached_tool")
        class CachedTool(BaseTool):
            @property
            def name(self) -> str:
                return "cached_tool"

            @property
            def description(self) -> str:
                return "Cached"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        registry = ToolRegistry.get_instance()
        tool1 = registry.get("cached_tool")
        tool2 = registry.get("cached_tool")
        assert tool1 is tool2

    def test_get_unknown_raises(self) -> None:
        """get() raises ToolNotFoundError for unknown tool."""
        registry = ToolRegistry.get_instance()
        with pytest.raises(ToolNotFoundError, match="nonexistent"):
            registry.get("nonexistent")

    def test_get_enabled_tools(self) -> None:
        """get_enabled_tools() returns list of tools."""

        @ToolRegistry.register("enabled1")
        class Enabled1(BaseTool):
            @property
            def name(self) -> str:
                return "enabled1"

            @property
            def description(self) -> str:
                return "Enabled 1"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        @ToolRegistry.register("enabled2")
        class Enabled2(BaseTool):
            @property
            def name(self) -> str:
                return "enabled2"

            @property
            def description(self) -> str:
                return "Enabled 2"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        registry = ToolRegistry.get_instance()
        tools = registry.get_enabled_tools(["enabled1", "enabled2"])
        assert len(tools) == 2
        assert [t.name for t in tools] == ["enabled1", "enabled2"]

    def test_get_enabled_tools_skips_unknown(self) -> None:
        """get_enabled_tools() skips unknown tools with warning."""

        @ToolRegistry.register("known_tool")
        class KnownTool(BaseTool):
            @property
            def name(self) -> str:
                return "known_tool"

            @property
            def description(self) -> str:
                return "Known"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        registry = ToolRegistry.get_instance()
        tools = registry.get_enabled_tools(["known_tool", "unknown_tool"])
        assert len(tools) == 1
        assert tools[0].name == "known_tool"

    def test_is_registered(self) -> None:
        """is_registered() checks if tool exists."""

        @ToolRegistry.register("check_tool")
        class CheckTool(BaseTool):
            @property
            def name(self) -> str:
                return "check_tool"

            @property
            def description(self) -> str:
                return "Check"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        registry = ToolRegistry.get_instance()
        assert registry.is_registered("check_tool") is True
        assert registry.is_registered("not_registered") is False

    def test_list_tools(self) -> None:
        """list_tools() returns all registered tool names."""

        @ToolRegistry.register("list_tool1")
        class ListTool1(BaseTool):
            @property
            def name(self) -> str:
                return "list_tool1"

            @property
            def description(self) -> str:
                return "List 1"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        @ToolRegistry.register("list_tool2")
        class ListTool2(BaseTool):
            @property
            def name(self) -> str:
                return "list_tool2"

            @property
            def description(self) -> str:
                return "List 2"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        registry = ToolRegistry.get_instance()
        tools = registry.list_tools()
        assert "list_tool1" in tools
        assert "list_tool2" in tools

    def test_get_tool_metadata(self) -> None:
        """get_tool_metadata() returns tool info dict."""

        @ToolRegistry.register("meta_tool")
        class MetaTool(BaseTool):
            @property
            def name(self) -> str:
                return "meta_tool"

            @property
            def description(self) -> str:
                return "Tool with metadata"

            @property
            def parameters_schema(self) -> dict:
                return {"type": "object", "properties": {"x": {"type": "integer"}}}

            @property
            def requires_api_key(self) -> bool:
                return False

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        registry = ToolRegistry.get_instance()
        metadata = registry.get_tool_metadata("meta_tool")

        assert metadata["name"] == "meta_tool"
        assert metadata["description"] == "Tool with metadata"
        assert metadata["requires_api_key"] is False
        assert "properties" in metadata["parameters_schema"]

    def test_clear_instances(self) -> None:
        """clear_instances() removes cached tool instances."""

        @ToolRegistry.register("clear_test")
        class ClearTestTool(BaseTool):
            @property
            def name(self) -> str:
                return "clear_test"

            @property
            def description(self) -> str:
                return "Clear test"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        registry = ToolRegistry.get_instance()
        tool1 = registry.get("clear_test")
        registry.clear_instances()
        tool2 = registry.get("clear_test")

        # New instance created after clear
        assert tool1 is not tool2

    def test_overwrite_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        """Registering same name twice logs warning."""

        @ToolRegistry.register("duplicate")
        class Duplicate1(BaseTool):
            @property
            def name(self) -> str:
                return "duplicate"

            @property
            def description(self) -> str:
                return "First"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        @ToolRegistry.register("duplicate")
        class Duplicate2(BaseTool):
            @property
            def name(self) -> str:
                return "duplicate"

            @property
            def description(self) -> str:
                return "Second"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        assert "Overwriting" in caplog.text
