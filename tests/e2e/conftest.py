"""Shared fixtures for end-to-end tests."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from research_agents.core.state import ToolResult, create_initial_state
from research_agents.db.models import AgentRun, AgentTemplate
from research_agents.providers.base import EmbeddingResponse, LLMResponse
from research_agents.tools.base import BaseTool, ToolContext
from research_agents.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from collections.abc import Generator


# =============================================================================
# Mock Tool Implementations for E2E Tests
# =============================================================================


class E2ESearchTool(BaseTool):
    """E2E search tool that returns realistic data."""

    @property
    def name(self) -> str:
        return "tavily_search"

    @property
    def description(self) -> str:
        return "E2E search tool"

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
                        "title": "Competitor Analysis: TechCorp",
                        "url": "https://techcrunch.com/competitor-analysis",
                        "content": f"TechCorp has captured 35% market share in the {context.query} space. "
                        "Their key differentiator is AI-powered automation.",
                    },
                    {
                        "title": "Market Report 2026",
                        "url": "https://marketwatch.com/report-2026",
                        "content": "The market is expected to grow 25% annually through 2028. "
                        "Key players include TechCorp, DataInc, and AIStart.",
                    },
                    {
                        "title": "Industry Analysis",
                        "url": "https://forbes.com/industry-analysis",
                        "content": "Customer acquisition costs have risen 40% year over year. "
                        "Companies are focusing on retention strategies.",
                    },
                ]
            },
            error=None,
            duration_ms=150,
        )

    async def execute_mock(self, context: ToolContext) -> ToolResult:
        return await self.execute(context)


class E2EScrapeTool(BaseTool):
    """E2E scrape tool that returns realistic data."""

    @property
    def name(self) -> str:
        return "firecrawl_scrape"

    @property
    def description(self) -> str:
        return "E2E scrape tool"

    @property
    def requires_api_key(self) -> bool:
        return False

    async def execute(self, context: ToolContext) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "url": "https://competitor-site.com",
                "content": "Competitor pricing starts at $99/month. "
                "Enterprise plans include dedicated support. "
                f"Their focus areas include {context.query}.",
            },
            error=None,
            duration_ms=200,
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
def e2e_tools_registered(reset_tool_registry: None) -> None:
    """Register E2E tools for testing."""
    registry = ToolRegistry.get_instance()
    registry._tools["tavily_search"] = E2ESearchTool
    registry._tools["firecrawl_scrape"] = E2EScrapeTool


@pytest.fixture
def mock_template() -> AgentTemplate:
    """Create a mock template for E2E tests."""
    now = datetime.now(UTC)
    return AgentTemplate(
        id=uuid4(),
        name="E2E Test Template",
        description="Template for end-to-end testing",
        instruction_prompt="Extract key competitive insights and market trends.",
        target_persona="Market analyst focused on technology sector",
        enabled_tools=["tavily_search", "firecrawl_scrape"],
        negative_constraints=[],
        embedding_model="openai/text-embedding-3-small",
        llm_provider="openai",
        llm_model="gpt-4o",
        similarity_threshold=0.85,
        source_weights={"web_search": 1.0, "scrape": 0.9},
        max_iterations=10,
        cross_run_context="none",
        is_active=True,
        version=1,
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def mock_run(mock_template: AgentTemplate) -> AgentRun:
    """Create a mock run for E2E tests."""
    now = datetime.now(UTC)
    return AgentRun(
        id=uuid4(),
        template_id=mock_template.id,
        input_query="Analyze competitive landscape for AI customer service",
        status="running",
        is_test_mode=False,
        golden_scenario_id=None,
        cross_run_context="none",
        parent_run_id=None,
        error_log=[],
        total_tokens_used=0,
        total_execution_time_ms=None,
        created_at=now,
    )


@pytest.fixture
def mock_llm_extraction_response() -> LLMResponse:
    """Mock LLM response for claim extraction."""
    claims_json = """[
        {
            "content": "TechCorp has captured 35% market share in the AI customer service space",
            "source_url": "https://techcrunch.com/competitor-analysis",
            "source_type": "web_search",
            "confidence_score": 0.92,
            "relevance_score": 0.95
        },
        {
            "content": "Market expected to grow 25% annually through 2028",
            "source_url": "https://marketwatch.com/report-2026",
            "source_type": "web_search",
            "confidence_score": 0.88,
            "relevance_score": 0.90
        },
        {
            "content": "Customer acquisition costs have risen 40% year over year",
            "source_url": "https://forbes.com/industry-analysis",
            "source_type": "web_search",
            "confidence_score": 0.85,
            "relevance_score": 0.80
        },
        {
            "content": "Competitor pricing starts at $99/month with enterprise options",
            "source_url": "https://competitor-site.com",
            "source_type": "scrape",
            "confidence_score": 0.95,
            "relevance_score": 0.85
        }
    ]"""
    return LLMResponse(
        content=claims_json,
        model="gpt-4o",
        input_tokens=800,
        output_tokens=350,
        finish_reason="stop",
        latency_ms=2500.0,
    )


@pytest.fixture
def mock_embedding_response() -> EmbeddingResponse:
    """Mock embedding response for synthesis."""
    # 4 claims = 4 embeddings
    # Make first two similar, third different, fourth different
    embeddings = [
        [0.9, 0.1, 0.0] + [0.0] * 1533,  # Claim 1: market share
        [0.85, 0.15, 0.0] + [0.0] * 1533,  # Claim 2: market growth (similar topic)
        [0.1, 0.1, 0.9] + [0.0] * 1533,  # Claim 3: costs (different)
        [0.2, 0.8, 0.1] + [0.0] * 1533,  # Claim 4: pricing (different)
    ]
    return EmbeddingResponse(
        embeddings=embeddings,
        model="text-embedding-3-small",
        total_tokens=80,
        latency_ms=150.0,
    )


@pytest.fixture
def mock_severity_response() -> LLMResponse:
    """Mock severity classification response."""
    return LLMResponse(
        content="high",
        model="gpt-4o",
        input_tokens=100,
        output_tokens=1,
        finish_reason="stop",
        latency_ms=200.0,
    )


@pytest.fixture
def mock_providers(
    mock_llm_extraction_response: LLMResponse,
    mock_embedding_response: EmbeddingResponse,
    mock_severity_response: LLMResponse,
) -> Generator[dict[str, MagicMock], None, None]:
    """Mock all providers for E2E testing."""
    # Create mock LLM with call counter for different responses
    mock_llm = MagicMock()
    call_count = {"value": 0}

    async def llm_generate(*args, **kwargs):
        call_count["value"] += 1
        # First call is extraction, subsequent calls are severity
        if call_count["value"] == 1:
            return mock_llm_extraction_response
        return mock_severity_response

    mock_llm.generate = AsyncMock(side_effect=llm_generate)

    # Create mock embedding provider
    mock_embedder = MagicMock()
    mock_embedder.embed_batch = AsyncMock(return_value=mock_embedding_response)

    # Create mock registry
    mock_registry = MagicMock()
    mock_registry.get_llm.return_value = mock_llm
    mock_registry.get_embedding.return_value = mock_embedder

    yield {
        "llm": mock_llm,
        "embedder": mock_embedder,
        "registry": mock_registry,
    }


@pytest.fixture(autouse=True)
def mock_db_operations() -> Generator[dict[str, MagicMock], None, None]:
    """Mock all database operations for E2E tests."""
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

        # Mock vector store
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
