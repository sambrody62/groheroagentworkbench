"""Tool registry with decorator-based registration."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .base import BaseTool

logger = logging.getLogger(__name__)


class ToolRegistry:
    """
    Singleton registry for research tools.

    Provides decorator-based registration and lookup of tool implementations.
    Tools are lazily instantiated on first access and cached thereafter.

    Usage:
        # Registration via decorator
        @ToolRegistry.register("tavily_search")
        class TavilySearchTool(BaseTool):
            ...

        # Lookup
        registry = ToolRegistry.get_instance()
        tool = registry.get("tavily_search")

        # Batch lookup for enabled tools
        tools = registry.get_enabled_tools(["tavily_search", "firecrawl_scrape"])

    Example integration with AgentTemplate:
        template = AgentTemplate(enabled_tools=["tavily_search"], ...)
        registry = ToolRegistry.get_instance()
        tools = registry.get_enabled_tools(template.enabled_tools)
    """

    _instance: ToolRegistry | None = None

    def __init__(self) -> None:
        """
        Initialize the registry.

        Use get_instance() instead of direct instantiation.
        """
        if ToolRegistry._instance is not None:
            raise RuntimeError("ToolRegistry is a singleton. Use ToolRegistry.get_instance()")
        self._tools: dict[str, type[BaseTool]] = {}
        self._instances: dict[str, BaseTool] = {}

    @classmethod
    def get_instance(cls) -> ToolRegistry:
        """
        Get the singleton registry instance.

        Creates the instance on first call.

        Returns:
            The global ToolRegistry instance
        """
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """
        Reset the registry singleton.

        Primarily used for testing to ensure clean state between tests.
        Clears all registered tools and cached instances.
        """
        cls._instance = None

    @classmethod
    def register(cls, name: str) -> Any:
        """
        Decorator to register a tool class.

        The decorated class must be a subclass of BaseTool.
        Registration happens at class definition time.

        Args:
            name: Unique tool identifier (e.g., "tavily_search")

        Returns:
            Decorator function

        Example:
            @ToolRegistry.register("tavily_search")
            class TavilySearchTool(BaseTool):
                ...
        """

        def decorator(tool_class: type[BaseTool]) -> type[BaseTool]:
            registry = cls.get_instance()
            if name in registry._tools:
                logger.warning(f"Overwriting tool registration: {name}")
            registry._tools[name] = tool_class
            logger.debug(f"Registered tool: {name}")
            return tool_class

        return decorator

    def get(self, name: str) -> BaseTool:
        """
        Get a tool instance by name.

        Instances are lazily created and cached for efficiency.

        Args:
            name: Tool identifier

        Returns:
            BaseTool instance

        Raises:
            ToolNotFoundError: If tool not registered
        """
        from research_agents.core.exceptions import ToolNotFoundError

        if name not in self._tools:
            raise ToolNotFoundError(name)

        if name not in self._instances:
            self._instances[name] = self._tools[name]()
            logger.debug(f"Instantiated tool: {name}")

        return self._instances[name]

    def get_enabled_tools(self, enabled_names: list[str]) -> list[BaseTool]:
        """
        Get multiple tool instances by name.

        Skips unknown tools with warning (graceful degradation).
        This allows the pipeline to continue even if some tools
        are not available.

        Args:
            enabled_names: List of tool identifiers

        Returns:
            List of BaseTool instances for valid names
        """
        tools = []
        for name in enabled_names:
            if name in self._tools:
                tools.append(self.get(name))
            else:
                logger.warning(f"Unknown tool requested, skipping: {name}")
        return tools

    def list_tools(self) -> list[str]:
        """
        List all registered tool names.

        Returns:
            List of tool identifiers
        """
        return list(self._tools.keys())

    def get_tool_metadata(self, name: str) -> dict[str, Any]:
        """
        Get tool metadata for UI/documentation.

        Args:
            name: Tool identifier

        Returns:
            Dict with name, description, parameters_schema, requires_api_key

        Raises:
            ToolNotFoundError: If tool not registered
        """
        tool = self.get(name)
        return {
            "name": tool.name,
            "description": tool.description,
            "parameters_schema": tool.parameters_schema,
            "requires_api_key": tool.requires_api_key,
        }

    def list_all_metadata(self) -> list[dict[str, Any]]:
        """
        Get metadata for all registered tools.

        Returns:
            List of metadata dicts for all tools
        """
        return [self.get_tool_metadata(name) for name in self._tools]

    def is_registered(self, name: str) -> bool:
        """
        Check if a tool is registered.

        Args:
            name: Tool identifier

        Returns:
            True if tool is registered
        """
        return name in self._tools

    def clear_instances(self) -> None:
        """
        Clear cached tool instances.

        Useful for testing or when configuration changes.
        Does not clear registrations.
        """
        self._instances.clear()
        logger.debug("Cleared tool instance cache")


def discover_tools() -> None:
    """
    Import all tool implementations to trigger registration.

    Call this once at application startup before using tools.
    The import triggers the @register decorator on each tool class.

    Example:
        from research_agents.tools import discover_tools

        # At startup
        discover_tools()

        # Now tools are available
        registry = ToolRegistry.get_instance()
        print(registry.list_tools())  # ["tavily_search", "firecrawl_scrape"]
    """
    # Import triggers @register decoration
    from . import implementations  # noqa: F401

    logger.info(f"Discovered tools: {ToolRegistry.get_instance().list_tools()}")
