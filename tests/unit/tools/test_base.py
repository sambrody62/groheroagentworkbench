"""Tests for tools/base.py - ToolContext and BaseTool."""

from __future__ import annotations

from uuid import uuid4

import pytest

from research_agents.tools.base import BaseTool, ToolContext


class TestToolContext:
    """Tests for ToolContext dataclass."""

    def test_create_context_live_mode(self) -> None:
        """ToolContext can be created for live execution."""
        ctx = ToolContext(
            run_id=uuid4(),
            query="test query",
            persona={"role": "researcher"},
            is_test_mode=False,
        )
        assert ctx.query == "test query"
        assert ctx.is_test_mode is False
        assert ctx.scenario_id is None
        assert ctx.extra_params == {}

    def test_create_context_test_mode(self) -> None:
        """ToolContext can be created for test mode with scenario_id."""
        scenario_id = uuid4()
        ctx = ToolContext(
            run_id=uuid4(),
            query="test query",
            persona={},
            is_test_mode=True,
            scenario_id=scenario_id,
        )
        assert ctx.is_test_mode is True
        assert ctx.scenario_id == scenario_id

    def test_test_mode_requires_scenario_id(self) -> None:
        """ToolContext raises ValueError if test mode without scenario_id."""
        with pytest.raises(ValueError, match="scenario_id is required"):
            ToolContext(
                run_id=uuid4(),
                query="test",
                persona={},
                is_test_mode=True,
                scenario_id=None,
            )

    def test_context_is_immutable(self) -> None:
        """ToolContext is frozen (immutable)."""
        ctx = ToolContext(
            run_id=uuid4(),
            query="test",
            persona={},
            is_test_mode=False,
        )
        with pytest.raises(AttributeError):
            ctx.query = "modified"  # type: ignore[misc]

    def test_extra_params(self) -> None:
        """ToolContext supports extra_params for tool-specific config."""
        ctx = ToolContext(
            run_id=uuid4(),
            query="test",
            persona={},
            is_test_mode=False,
            extra_params={"max_results": 5, "search_depth": "advanced"},
        )
        assert ctx.extra_params["max_results"] == 5
        assert ctx.extra_params["search_depth"] == "advanced"

    def test_string_scenario_id(self) -> None:
        """ToolContext accepts string scenario_id for filesystem scenarios."""
        ctx = ToolContext(
            run_id=uuid4(),
            query="test",
            persona={},
            is_test_mode=True,
            scenario_id="scenario_001_competitor_research",
        )
        assert ctx.scenario_id == "scenario_001_competitor_research"


class TestBaseTool:
    """Tests for BaseTool abstract class."""

    def test_cannot_instantiate_abstract(self) -> None:
        """BaseTool cannot be directly instantiated."""
        with pytest.raises(TypeError):
            BaseTool()  # type: ignore[abstract]

    def test_default_parameters_schema(self) -> None:
        """Default parameters_schema returns empty dict."""

        class MinimalTool(BaseTool):
            @property
            def name(self) -> str:
                return "minimal"

            @property
            def description(self) -> str:
                return "Minimal tool"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        tool = MinimalTool()
        assert tool.parameters_schema == {}
        assert tool.requires_api_key is True

    def test_repr(self) -> None:
        """BaseTool has meaningful repr."""

        class TestTool(BaseTool):
            @property
            def name(self) -> str:
                return "test_tool"

            @property
            def description(self) -> str:
                return "Test"

            async def execute(self, context: ToolContext) -> dict:
                return {}

            async def execute_mock(self, context: ToolContext) -> dict:
                return {}

        tool = TestTool()
        assert repr(tool) == "<TestTool name='test_tool'>"

    @pytest.mark.asyncio
    async def test_run_routes_to_execute(self) -> None:
        """run() calls execute() when not in test mode."""
        executed = []

        class TrackingTool(BaseTool):
            @property
            def name(self) -> str:
                return "tracking"

            @property
            def description(self) -> str:
                return "Tracking tool"

            async def execute(self, context: ToolContext) -> dict:
                executed.append("execute")
                return {
                    "tool_name": "tracking",
                    "status": "success",
                    "data": {},
                    "error": None,
                    "duration_ms": 0,
                }

            async def execute_mock(self, context: ToolContext) -> dict:
                executed.append("execute_mock")
                return {
                    "tool_name": "tracking",
                    "status": "success",
                    "data": {},
                    "error": None,
                    "duration_ms": 0,
                }

        tool = TrackingTool()
        ctx = ToolContext(
            run_id=uuid4(),
            query="test",
            persona={},
            is_test_mode=False,
        )
        await tool.run(ctx)
        assert executed == ["execute"]

    @pytest.mark.asyncio
    async def test_run_routes_to_mock(self) -> None:
        """run() calls execute_mock() when in test mode."""
        executed = []

        class TrackingTool(BaseTool):
            @property
            def name(self) -> str:
                return "tracking"

            @property
            def description(self) -> str:
                return "Tracking tool"

            async def execute(self, context: ToolContext) -> dict:
                executed.append("execute")
                return {
                    "tool_name": "tracking",
                    "status": "success",
                    "data": {},
                    "error": None,
                    "duration_ms": 0,
                }

            async def execute_mock(self, context: ToolContext) -> dict:
                executed.append("execute_mock")
                return {
                    "tool_name": "tracking",
                    "status": "success",
                    "data": {},
                    "error": None,
                    "duration_ms": 0,
                }

        tool = TrackingTool()
        ctx = ToolContext(
            run_id=uuid4(),
            query="test",
            persona={},
            is_test_mode=True,
            scenario_id="test_scenario",
        )
        await tool.run(ctx)
        assert executed == ["execute_mock"]
