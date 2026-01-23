"""Shared fixtures for integration tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from research_agents.core.state import ToolResult, create_initial_state
from research_agents.providers.base import EmbeddingResponse, LLMResponse
from research_agents.tools.base import BaseTool, ToolContext
from research_agents.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from collections.abc import Generator


# =============================================================================
# Mock Tool Implementation
# =============================================================================


class MockSearchTool(BaseTool):
    """Mock search tool for testing."""

    @property
    def name(self) -> str:
        return "mock_search"

    @property
    def description(self) -> str:
        return "Mock search tool for integration tests"

    @property
    def requires_api_key(self) -> bool:
        return False

    async def execute(self, context: ToolContext) -> ToolResult:
        """Return mock search results."""
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "results": [
                    {
                        "title": "Mock Result 1",
                        "url": "https://example.com/1",
                        "content": f"This is mock search content about {context.query}",
                    },
                    {
                        "title": "Mock Result 2",
                        "url": "https://example.com/2",
                        "content": "Another mock result with relevant information.",
                    },
                ]
            },
            error=None,
            duration_ms=50,
        )

    async def execute_mock(self, context: ToolContext) -> ToolResult:
        """Same as execute for mock tool."""
        return await self.execute(context)


class MockScrapeTool(BaseTool):
    """Mock scrape tool for testing."""

    @property
    def name(self) -> str:
        return "mock_scrape"

    @property
    def description(self) -> str:
        return "Mock scrape tool for integration tests"

    @property
    def requires_api_key(self) -> bool:
        return False

    async def execute(self, context: ToolContext) -> ToolResult:
        """Return mock scrape results."""
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "url": "https://example.com/page",
                "content": f"Full page content about {context.query}. "
                "This includes detailed information and analysis.",
            },
            error=None,
            duration_ms=100,
        )

    async def execute_mock(self, context: ToolContext) -> ToolResult:
        """Same as execute for mock tool."""
        return await self.execute(context)


class MockFailingTool(BaseTool):
    """Mock tool that always fails."""

    @property
    def name(self) -> str:
        return "mock_failing"

    @property
    def description(self) -> str:
        return "Mock tool that always fails"

    @property
    def requires_api_key(self) -> bool:
        return False

    async def execute(self, context: ToolContext) -> ToolResult:
        """Return failed result."""
        return ToolResult(
            tool_name=self.name,
            status="failed",
            data=None,
            error="Simulated permanent failure",
            duration_ms=10,
        )

    async def execute_mock(self, context: ToolContext) -> ToolResult:
        """Same as execute for mock tool."""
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
def mock_tools_registered(reset_tool_registry: None) -> None:
    """Register mock tools for testing."""
    registry = ToolRegistry.get_instance()
    registry._tools["mock_search"] = MockSearchTool
    registry._tools["mock_scrape"] = MockScrapeTool
    registry._tools["mock_failing"] = MockFailingTool


@pytest.fixture
def sample_state() -> dict[str, Any]:
    """Create sample initial state for testing."""
    state = create_initial_state(
        run_id=uuid4(),
        template_id=uuid4(),
        target_query="competitive analysis for tech startups",
        instruction_prompt="Extract key facts about competitors and market trends.",
        enabled_tools=["mock_search", "mock_scrape"],
        llm_provider="openai",
        llm_model="gpt-4o",
        embedding_model="openai/text-embedding-3-small",
    )
    return dict(state)


@pytest.fixture
def mock_llm_response() -> LLMResponse:
    """Create mock LLM response with extracted claims."""
    claims_json = """[
        {
            "content": "Company X has 45% market share in the enterprise segment",
            "source_url": "https://example.com/1",
            "source_type": "web_search",
            "confidence_score": 0.9,
            "relevance_score": 0.85
        },
        {
            "content": "The market is expected to grow 15% annually through 2025",
            "source_url": "https://example.com/2",
            "source_type": "web_search",
            "confidence_score": 0.8,
            "relevance_score": 0.9
        },
        {
            "content": "Key competitors include Company Y and Company Z",
            "source_url": "https://example.com/page",
            "source_type": "scrape",
            "confidence_score": 0.75,
            "relevance_score": 0.8
        }
    ]"""
    return LLMResponse(
        content=claims_json,
        model="gpt-4o",
        input_tokens=500,
        output_tokens=200,
        finish_reason="stop",
        latency_ms=1500.0,
    )


@pytest.fixture
def mock_embedding_response() -> EmbeddingResponse:
    """Create mock embedding response."""
    # Create mock embeddings (3 claims = 3 vectors of 1536 dims)
    embeddings = [
        [0.1] * 1536,  # Claim 1
        [0.2] * 1536,  # Claim 2
        [0.15] * 1536,  # Claim 3 (similar to claim 1)
    ]
    return EmbeddingResponse(
        embeddings=embeddings,
        model="text-embedding-3-small",
        total_tokens=50,
        latency_ms=100.0,
    )


@pytest.fixture
def mock_severity_response() -> LLMResponse:
    """Create mock severity classification response."""
    return LLMResponse(
        content="medium",
        model="gpt-4o",
        input_tokens=100,
        output_tokens=1,
        finish_reason="stop",
        latency_ms=200.0,
    )


@pytest.fixture(autouse=True)
def mock_finalize_repos() -> Generator[dict[str, MagicMock], None, None]:
    """Mock all repositories used by finalize_run node.

    This fixture is autouse=True to automatically apply to all integration tests
    since the finalize node needs database mocks to complete successfully.
    """
    with (
        patch("research_agents.graph.nodes.finalize.get_runs_repo") as mock_runs,
        patch("research_agents.graph.nodes.finalize.get_executions_repo") as mock_exec,
        patch("research_agents.graph.nodes.finalize.get_findings_repo") as mock_findings,
        patch("research_agents.graph.nodes.finalize.get_insights_repo") as mock_insights,
        patch("research_agents.graph.nodes.finalize.VectorStore") as mock_vector,
    ):
        # Mock runs repo
        runs_repo = MagicMock()
        runs_repo.update_status = AsyncMock(return_value=None)
        mock_runs.return_value = runs_repo

        # Mock executions repo
        exec_repo = MagicMock()
        exec_repo.create_many_from_results = AsyncMock(return_value=[])
        mock_exec.return_value = exec_repo

        # Mock findings repo
        findings_repo = MagicMock()
        findings_repo.find_duplicate = AsyncMock(return_value=None)
        findings_repo.create_with_embedding = AsyncMock(return_value=None)
        mock_findings.return_value = findings_repo

        # Mock insights repo
        insights_repo = MagicMock()
        insights_repo.create_many_batch = AsyncMock(return_value=[])
        mock_insights.return_value = insights_repo

        # Mock vector store - return embeddings matching input length
        vector_store = MagicMock()
        async def mock_embed_texts(texts: list[str]) -> list[list[float]]:
            return [[0.1 + i * 0.01] * 1536 for i in range(len(texts))]
        vector_store.embed_texts = AsyncMock(side_effect=mock_embed_texts)
        mock_vector.return_value = vector_store

        yield {
            "runs": runs_repo,
            "executions": exec_repo,
            "findings": findings_repo,
            "insights": insights_repo,
            "vector_store": vector_store,
        }
