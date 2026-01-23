"""End-to-end error handling tests.

Tests error scenarios:
1. Network failures
2. API rate limits
3. Malformed data
4. Partial failures and recovery
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from research_agents.core.state import ToolResult, create_initial_state
from research_agents.graph.builder import build_research_graph
from research_agents.providers.base import EmbeddingResponse, LLMResponse
from research_agents.tools.base import BaseTool, ToolContext
from research_agents.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from collections.abc import Generator


# =============================================================================
# Error-Simulating Tools
# =============================================================================


class NetworkErrorTool(BaseTool):
    """Tool that simulates network errors."""

    @property
    def name(self) -> str:
        return "network_error_tool"

    @property
    def description(self) -> str:
        return "Simulates network failures"

    @property
    def requires_api_key(self) -> bool:
        return False

    async def execute(self, context: ToolContext) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            status="failed",
            data=None,
            error="Connection timeout: Unable to reach external service",
            duration_ms=30000,  # Timeout duration
        )

    async def execute_mock(self, context: ToolContext) -> ToolResult:
        return await self.execute(context)


class RateLimitTool(BaseTool):
    """Tool that simulates rate limit errors."""

    @property
    def name(self) -> str:
        return "rate_limit_tool"

    @property
    def description(self) -> str:
        return "Simulates API rate limits"

    @property
    def requires_api_key(self) -> bool:
        return False

    async def execute(self, context: ToolContext) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            status="failed",
            data=None,
            error="Rate limit exceeded: Please retry in 60 seconds",
            duration_ms=100,
        )

    async def execute_mock(self, context: ToolContext) -> ToolResult:
        return await self.execute(context)


class MalformedDataTool(BaseTool):
    """Tool that returns malformed/unexpected data."""

    @property
    def name(self) -> str:
        return "malformed_data_tool"

    @property
    def description(self) -> str:
        return "Returns malformed data"

    @property
    def requires_api_key(self) -> bool:
        return False

    async def execute(self, context: ToolContext) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "results": "not a list",  # Should be a list
                "unexpected_field": 12345,
                "nested": {"deeply": {"invalid": None}},
            },
            error=None,
            duration_ms=50,
        )

    async def execute_mock(self, context: ToolContext) -> ToolResult:
        return await self.execute(context)


class PartialSuccessTool(BaseTool):
    """Tool that returns partial/incomplete data."""

    @property
    def name(self) -> str:
        return "partial_success_tool"

    @property
    def description(self) -> str:
        return "Returns partial data"

    @property
    def requires_api_key(self) -> bool:
        return False

    async def execute(self, context: ToolContext) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "results": [
                    {"title": "Valid Result", "url": "https://example.com", "content": "Valid content"},
                    # Missing required fields
                    {"title": "Incomplete Result"},
                    # Empty content
                    {"title": "Empty Content", "url": "https://example.com/2", "content": ""},
                ]
            },
            error=None,
            duration_ms=100,
        )

    async def execute_mock(self, context: ToolContext) -> ToolResult:
        return await self.execute(context)


class SuccessfulTool(BaseTool):
    """Tool that always succeeds."""

    @property
    def name(self) -> str:
        return "successful_tool"

    @property
    def description(self) -> str:
        return "Always succeeds"

    @property
    def requires_api_key(self) -> bool:
        return False

    async def execute(self, context: ToolContext) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "results": [
                    {
                        "title": "Good Result",
                        "url": "https://example.com/good",
                        "content": f"Reliable data about {context.query}",
                    }
                ]
            },
            error=None,
            duration_ms=50,
        )

    async def execute_mock(self, context: ToolContext) -> ToolResult:
        return await self.execute(context)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def reset_tool_registry() -> Generator[None, None, None]:
    """Reset tool registry before and after tests."""
    ToolRegistry.reset()
    yield
    ToolRegistry.reset()


@pytest.fixture
def error_tools_registered(reset_tool_registry: None) -> None:
    """Register error-simulating tools for testing."""
    registry = ToolRegistry.get_instance()
    registry._tools["network_error_tool"] = NetworkErrorTool
    registry._tools["rate_limit_tool"] = RateLimitTool
    registry._tools["malformed_data_tool"] = MalformedDataTool
    registry._tools["partial_success_tool"] = PartialSuccessTool
    registry._tools["successful_tool"] = SuccessfulTool


@pytest.fixture
def mock_llm_for_errors() -> MagicMock:
    """Create mock LLM that handles various scenarios."""
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content='[{"content": "Extracted from partial data", "source_url": "https://example.com", "source_type": "web_search", "confidence_score": 0.7, "relevance_score": 0.7}]',
            model="gpt-4o",
            input_tokens=200,
            output_tokens=100,
            finish_reason="stop",
            latency_ms=500.0,
        )
    )
    return mock_llm


@pytest.fixture
def mock_embedder_for_errors() -> MagicMock:
    """Create mock embedder for error tests."""
    mock_embedder = MagicMock()
    mock_embedder.embed_batch = AsyncMock(
        return_value=EmbeddingResponse(
            embeddings=[[0.1] * 1536],
            model="text-embedding-3-small",
            total_tokens=20,
            latency_ms=50.0,
        )
    )
    return mock_embedder


# =============================================================================
# Test Classes
# =============================================================================


class TestNetworkErrors:
    """Test handling of network-related failures."""

    @pytest.mark.asyncio
    async def test_all_tools_network_failure_routes_to_error(
        self,
        error_tools_registered: None,
    ) -> None:
        """When all tools fail with network errors, pipeline enters error state."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="Test network failures",
            instruction_prompt="Extract insights",
            enabled_tools=["network_error_tool"],
        )

        result = await graph.ainvoke(state)

        assert result["current_phase"] == "error"
        assert len(result["errors"]) > 0

        # Check error has been recorded (message format may vary)
        # The tool returns a "failed" status which should be captured
        assert any(e.get("type") or e.get("message") for e in result["errors"])

    @pytest.mark.asyncio
    async def test_mixed_network_success_continues(
        self,
        error_tools_registered: None,
        mock_llm_for_errors: MagicMock,
        mock_embedder_for_errors: MagicMock,
    ) -> None:
        """Pipeline continues when some tools succeed despite network errors."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="Test mixed results",
            instruction_prompt="Extract insights",
            enabled_tools=["network_error_tool", "successful_tool"],
        )

        mock_registry = MagicMock()
        mock_registry.get_llm.return_value = mock_llm_for_errors
        mock_registry.get_embedding.return_value = mock_embedder_for_errors

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            result = await graph.ainvoke(state)

        # Should complete despite one tool failing
        assert result["current_phase"] == "complete"

        # Should have results from successful tool
        successful_results = [r for r in result["tool_results"] if r["status"] == "success"]
        assert len(successful_results) >= 1


class TestRateLimits:
    """Test handling of API rate limits."""

    @pytest.mark.asyncio
    async def test_rate_limit_error_handled(
        self,
        error_tools_registered: None,
    ) -> None:
        """Rate limit errors are properly recorded."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="Test rate limits",
            instruction_prompt="Extract insights",
            enabled_tools=["rate_limit_tool"],
        )

        result = await graph.ainvoke(state)

        assert result["current_phase"] == "error"

        # Check error has been recorded
        assert len(result["errors"]) > 0

    @pytest.mark.asyncio
    async def test_llm_rate_limit_gracefully_handled(
        self,
        error_tools_registered: None,
        mock_embedder_for_errors: MagicMock,
    ) -> None:
        """LLM rate limit errors result in empty extraction, not crash."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="Test LLM rate limit",
            instruction_prompt="Extract insights",
            enabled_tools=["successful_tool"],
        )

        # Mock LLM to raise rate limit error
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(side_effect=Exception("Rate limit exceeded"))

        mock_registry = MagicMock()
        mock_registry.get_llm.return_value = mock_llm
        mock_registry.get_embedding.return_value = mock_embedder_for_errors

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            result = await graph.ainvoke(state)

        # Should complete (with empty claims) rather than crash
        assert result["current_phase"] == "complete"
        assert len(result["errors"]) > 0


class TestMalformedData:
    """Test handling of malformed or unexpected data."""

    @pytest.mark.asyncio
    async def test_malformed_tool_output_handled(
        self,
        error_tools_registered: None,
        mock_llm_for_errors: MagicMock,
        mock_embedder_for_errors: MagicMock,
    ) -> None:
        """Malformed tool output doesn't crash the pipeline."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="Test malformed data",
            instruction_prompt="Extract insights",
            enabled_tools=["malformed_data_tool", "successful_tool"],
        )

        mock_registry = MagicMock()
        mock_registry.get_llm.return_value = mock_llm_for_errors
        mock_registry.get_embedding.return_value = mock_embedder_for_errors

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            result = await graph.ainvoke(state)

        # Should complete - extraction should handle malformed data
        assert result["current_phase"] == "complete"

    @pytest.mark.asyncio
    async def test_llm_invalid_json_handled(
        self,
        error_tools_registered: None,
        mock_embedder_for_errors: MagicMock,
    ) -> None:
        """Invalid JSON from LLM is handled gracefully."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="Test invalid JSON",
            instruction_prompt="Extract insights",
            enabled_tools=["successful_tool"],
        )

        # Mock LLM to return invalid JSON
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(
            return_value=LLMResponse(
                content="This is not valid JSON at all {broken",
                model="gpt-4o",
                input_tokens=100,
                output_tokens=50,
                finish_reason="stop",
                latency_ms=500.0,
            )
        )

        mock_registry = MagicMock()
        mock_registry.get_llm.return_value = mock_llm
        mock_registry.get_embedding.return_value = mock_embedder_for_errors

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            result = await graph.ainvoke(state)

        # Should complete with error logged
        assert result["current_phase"] == "complete"
        assert len(result["extracted_claims"]) == 0  # No valid claims extracted

    @pytest.mark.asyncio
    async def test_partial_success_data_handled(
        self,
        error_tools_registered: None,
        mock_llm_for_errors: MagicMock,
        mock_embedder_for_errors: MagicMock,
    ) -> None:
        """Partial/incomplete tool results are handled."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="Test partial success",
            instruction_prompt="Extract insights",
            enabled_tools=["partial_success_tool"],
        )

        mock_registry = MagicMock()
        mock_registry.get_llm.return_value = mock_llm_for_errors
        mock_registry.get_embedding.return_value = mock_embedder_for_errors

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            result = await graph.ainvoke(state)

        # Should complete - LLM should filter/handle partial data
        assert result["current_phase"] == "complete"


class TestEmbeddingErrors:
    """Test handling of embedding generation failures."""

    @pytest.mark.asyncio
    async def test_embedding_failure_results_in_empty_findings(
        self,
        error_tools_registered: None,
        mock_llm_for_errors: MagicMock,
    ) -> None:
        """Embedding failures result in empty findings, not crash."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="Test embedding failure",
            instruction_prompt="Extract insights",
            enabled_tools=["successful_tool"],
        )

        # Mock embedder to raise exception
        mock_embedder = MagicMock()
        mock_embedder.embed_batch = AsyncMock(side_effect=Exception("Embedding API error"))

        mock_registry = MagicMock()
        mock_registry.get_llm.return_value = mock_llm_for_errors
        mock_registry.get_embedding.return_value = mock_embedder

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            result = await graph.ainvoke(state)

        # Should complete with empty findings
        assert result["current_phase"] == "complete"
        assert len(result["synthesized_findings"]) == 0
        assert len(result["errors"]) > 0


class TestRecoveryScenarios:
    """Test pipeline recovery and graceful degradation."""

    @pytest.mark.asyncio
    async def test_empty_tools_list_error(
        self,
        error_tools_registered: None,
    ) -> None:
        """Empty tools list results in error state."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="Test empty tools",
            instruction_prompt="Extract insights",
            enabled_tools=[],  # No tools
        )

        result = await graph.ainvoke(state)

        assert result["current_phase"] == "error"

    @pytest.mark.asyncio
    async def test_all_invalid_tools_error(
        self,
        error_tools_registered: None,
    ) -> None:
        """All invalid tool names results in error state."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="Test invalid tools",
            instruction_prompt="Extract insights",
            enabled_tools=["nonexistent_1", "nonexistent_2"],
        )

        result = await graph.ainvoke(state)

        assert result["current_phase"] == "error"

    @pytest.mark.asyncio
    async def test_graceful_degradation_with_partial_tools(
        self,
        error_tools_registered: None,
        mock_llm_for_errors: MagicMock,
        mock_embedder_for_errors: MagicMock,
    ) -> None:
        """Pipeline degrades gracefully when some tools are invalid."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="Test graceful degradation",
            instruction_prompt="Extract insights",
            enabled_tools=["nonexistent_tool", "successful_tool", "another_fake"],
        )

        mock_registry = MagicMock()
        mock_registry.get_llm.return_value = mock_llm_for_errors
        mock_registry.get_embedding.return_value = mock_embedder_for_errors

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            result = await graph.ainvoke(state)

        # Should complete with the one valid tool
        assert result["current_phase"] == "complete"
        successful = [r for r in result["tool_results"] if r["status"] == "success"]
        assert len(successful) >= 1
