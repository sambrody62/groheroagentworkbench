"""
Tool system for the research pipeline.

Provides a registry-based tool system with support for:
- Dynamic tool registration via decorators
- Live API execution
- Test mode with golden scenario mock data
- Lazy instantiation and caching

Usage:
    from research_agents.tools import ToolRegistry, discover_tools, BaseTool, ToolContext

    # Initialize tools at startup
    discover_tools()

    # Get tool instances
    registry = ToolRegistry.get_instance()
    tool = registry.get("tavily_search")

    # Execute
    context = ToolContext(
        run_id=uuid4(),
        query="competitor analysis",
        persona={},
        is_test_mode=False,
    )
    result = await tool.run(context)

Creating new tools:
    from research_agents.tools import BaseTool, ToolRegistry, ToolContext

    @ToolRegistry.register("my_tool")
    class MyTool(BaseTool):
        @property
        def name(self) -> str:
            return "my_tool"

        @property
        def description(self) -> str:
            return "My custom tool"

        async def execute(self, context: ToolContext) -> ToolResult:
            # Call external API
            ...

        async def execute_mock(self, context: ToolContext) -> ToolResult:
            # Return mock data from golden scenario
            ...
"""

from .base import BaseTool, ToolContext
from .mock_loader import MockDataLoader
from .registry import ToolRegistry, discover_tools

__all__ = [
    "BaseTool",
    "ToolContext",
    "ToolRegistry",
    "MockDataLoader",
    "discover_tools",
]
