"""Base abstractions for the tool system."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import UUID

if TYPE_CHECKING:
    from research_agents.core.state import ToolResult


@dataclass(frozen=True)
class ToolContext:
    """
    Immutable context passed to tool execution.

    Contains all information a tool needs to execute, including
    run metadata, query parameters, and test mode configuration.

    Attributes:
        run_id: Unique identifier for the current pipeline run
        query: The research query or search term
        persona: Target persona configuration dict
        is_test_mode: Whether to use mock data instead of live APIs
        scenario_id: Golden scenario ID for test mode (required if is_test_mode)
        extra_params: Tool-specific parameters beyond the base context
    """

    run_id: UUID
    query: str
    persona: dict[str, Any]
    is_test_mode: bool
    scenario_id: UUID | str | None = None
    extra_params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate context state."""
        if self.is_test_mode and self.scenario_id is None:
            raise ValueError("scenario_id is required when is_test_mode=True")


class BaseTool(ABC):
    """
    Abstract base class for all research tools.

    Subclasses must implement:
    - name: Unique tool identifier
    - description: Human-readable description
    - execute(): Live API execution
    - execute_mock(): Test mode with frozen data

    The run() method handles routing between live/mock based on context
    and applies retry logic.

    Example:
        @ToolRegistry.register("my_tool")
        class MyTool(BaseTool):
            @property
            def name(self) -> str:
                return "my_tool"

            @property
            def description(self) -> str:
                return "Does something useful"

            async def execute(self, context: ToolContext) -> ToolResult:
                # Call external API
                ...

            async def execute_mock(self, context: ToolContext) -> ToolResult:
                # Return mock data
                ...
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Unique tool identifier.

        Must match the name used in ToolRegistry.register() and
        the tool name in agent_templates.enabled_tools.
        """
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable tool description for UI and documentation."""
        ...

    @property
    def parameters_schema(self) -> dict[str, Any]:
        """
        JSON Schema for tool-specific parameters.

        Override to define custom parameters beyond the base context.
        These parameters should be passed via context.extra_params.

        Used for validation and UI generation in the Streamlit app.

        Returns:
            JSON Schema dict describing tool parameters
        """
        return {}

    @property
    def requires_api_key(self) -> bool:
        """
        Whether this tool requires an API key for live execution.

        Default True. Override to False for tools that don't need external APIs.
        """
        return True

    @abstractmethod
    async def execute(self, context: ToolContext) -> ToolResult:
        """
        Execute the tool with live API calls.

        This method is called when is_test_mode=False. It should make
        actual API calls to external services.

        Args:
            context: Execution context with query, persona, and parameters

        Returns:
            ToolResult with status="success" and data, or status="failed" and error

        Raises:
            ToolExecutionError: On execution failure (may be retried by run())
        """
        ...

    @abstractmethod
    async def execute_mock(self, context: ToolContext) -> ToolResult:
        """
        Execute with mock data from golden scenarios.

        This method is called when is_test_mode=True. It should load
        frozen test data from the golden scenario specified in context.

        Args:
            context: Execution context (must have scenario_id set)

        Returns:
            ToolResult with frozen mock data

        Raises:
            MockDataError: If mock data not found for this tool/scenario
            ToolExecutionError: On other execution failures
        """
        ...

    async def run(self, context: ToolContext) -> ToolResult:
        """
        Execute tool with automatic routing.

        Routes to execute_mock() in test mode, execute() otherwise.

        Note: Retry logic is applied at the tool_manager node level,
        not here, to allow for proper error logging and state updates.

        Args:
            context: Execution context

        Returns:
            ToolResult with execution outcome
        """
        if context.is_test_mode:
            return await self.execute_mock(context)
        return await self.execute(context)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name!r}>"
