"""Tests for individual graph nodes."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from research_agents.core.state import (
    AtomicClaim,
    SynthesizedFinding,
    ToolResult,
    create_initial_state,
)
from research_agents.graph.nodes.error_handler import (
    FailureType,
    _classify_failure,
    error_handler,
)
from research_agents.graph.nodes.finalize import finalize_run
from research_agents.graph.nodes.initialize import initialize_run


class TestInitializeNode:
    """Tests for initialize_run node."""

    @pytest.fixture
    def mock_registry(self) -> MagicMock:
        """Create mock tool registry."""
        registry = MagicMock()
        registry.is_registered.side_effect = lambda name: name in [
            "tavily_search",
            "firecrawl_scrape",
        ]
        return registry

    @pytest.mark.asyncio
    async def test_validates_enabled_tools(self, mock_registry: MagicMock) -> None:
        """Should validate enabled tools against registry."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["tavily_search", "unknown_tool"],
        )

        with (
            patch(
                "research_agents.graph.nodes.initialize.ToolRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch("research_agents.graph.nodes.initialize.discover_tools"),
        ):
            result = await initialize_run(state)

        # Should only include valid tools
        assert "tavily_search" in result["pending_tools"]
        assert "unknown_tool" not in result["pending_tools"]

    @pytest.mark.asyncio
    async def test_sets_phase_to_tool_execution(self, mock_registry: MagicMock) -> None:
        """Should set current_phase to tool_execution."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["tavily_search"],
        )

        with (
            patch(
                "research_agents.graph.nodes.initialize.ToolRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch("research_agents.graph.nodes.initialize.discover_tools"),
        ):
            result = await initialize_run(state)

        assert result["current_phase"] == "tool_execution"

    @pytest.mark.asyncio
    async def test_returns_error_when_no_valid_tools(self, mock_registry: MagicMock) -> None:
        """Should return error when no valid tools found."""
        mock_registry.is_registered.return_value = False

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["unknown_tool"],
        )

        with (
            patch(
                "research_agents.graph.nodes.initialize.ToolRegistry.get_instance",
                return_value=mock_registry,
            ),
            patch("research_agents.graph.nodes.initialize.discover_tools"),
        ):
            result = await initialize_run(state)

        assert result["pending_tools"] == []
        assert len(result["errors"]) > 0
        assert result["errors"][0]["type"] == "initialization_error"


class TestFinalizeNode:
    """Tests for finalize_run node."""

    @pytest.fixture
    def mock_repos(self):
        """Mock all repositories used by finalize_run."""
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

    @pytest.mark.asyncio
    async def test_sets_phase_to_complete(self, mock_repos) -> None:
        """Should set current_phase to complete."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["tavily_search"],
        )
        state = dict(state)
        state["tool_results"] = [
            ToolResult(
                tool_name="tavily_search",
                status="success",
                data={"results": []},
                error=None,
                duration_ms=100,
            )
        ]
        state["extracted_claims"] = [
            AtomicClaim(
                content="Test claim",
                source_url="https://example.com",
                source_type="web_search",
                confidence_score=0.8,
                relevance_score=0.9,
            )
        ]
        state["synthesized_findings"] = [
            SynthesizedFinding(
                title="Test finding",
                description="Test description",
                frequency_score=1.0,
                severity="medium",
                confidence_score=0.8,
                evidence_sources=["https://example.com"],
                cluster_id="abc123",
            )
        ]

        result = await finalize_run(state)  # type: ignore[arg-type]

        assert result["current_phase"] == "complete"

    @pytest.mark.asyncio
    async def test_handles_empty_results(self, mock_repos) -> None:
        """Should handle empty results gracefully."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["tavily_search"],
        )

        result = await finalize_run(state)

        assert result["current_phase"] == "complete"


class TestErrorHandlerNode:
    """Tests for error_handler node."""

    def test_classify_failure_all_tools_failed(self) -> None:
        """Should classify as ALL_TOOLS_FAILED when no tools succeeded."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test",
            instruction_prompt="test",
            enabled_tools=["tavily_search"],
        )
        state = dict(state)
        state["tool_results"] = [
            ToolResult(
                tool_name="tavily_search",
                status="failed",
                data=None,
                error="API error",
                duration_ms=100,
            )
        ]
        state["errors"] = []

        failure_type = _classify_failure(state)  # type: ignore[arg-type]
        assert failure_type == FailureType.ALL_TOOLS_FAILED

    def test_classify_failure_initialization_failed(self) -> None:
        """Should classify as INITIALIZATION_FAILED for init errors."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test",
            instruction_prompt="test",
            enabled_tools=["tavily_search"],
        )
        state = dict(state)
        state["errors"] = [{"type": "initialization_error", "message": "No tools"}]

        failure_type = _classify_failure(state)  # type: ignore[arg-type]
        assert failure_type == FailureType.INITIALIZATION_FAILED

    def test_classify_failure_extraction_failed(self) -> None:
        """Should classify as EXTRACTION_FAILED for extraction errors."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test",
            instruction_prompt="test",
            enabled_tools=["tavily_search"],
        )
        state = dict(state)
        state["tool_results"] = [
            ToolResult(
                tool_name="tavily_search",
                status="success",
                data={"results": []},
                error=None,
                duration_ms=100,
            )
        ]
        state["extracted_claims"] = []
        state["errors"] = [{"type": "extraction_failed", "message": "LLM error"}]

        failure_type = _classify_failure(state)  # type: ignore[arg-type]
        assert failure_type == FailureType.EXTRACTION_FAILED

    @pytest.mark.asyncio
    async def test_error_handler_sets_phase_to_error(self) -> None:
        """Should set current_phase to error."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test",
            instruction_prompt="test",
            enabled_tools=["tavily_search"],
        )
        state = dict(state)
        state["tool_results"] = [
            ToolResult(
                tool_name="tavily_search",
                status="failed",
                data=None,
                error="API error",
                duration_ms=100,
            )
        ]
        state["errors"] = [{"type": "tool_execution_failed", "message": "API error"}]

        result = await error_handler(state)  # type: ignore[arg-type]

        assert result["current_phase"] == "error"
        assert len(result["errors"]) > 0
        assert result["errors"][0]["type"] == "pipeline_failure"

    @pytest.mark.asyncio
    async def test_error_handler_includes_failure_type(self) -> None:
        """Should include failure type in error summary."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test",
            instruction_prompt="test",
            enabled_tools=["tavily_search"],
        )
        state = dict(state)
        state["tool_results"] = []
        state["errors"] = [{"type": "initialization_error", "message": "No tools"}]

        result = await error_handler(state)  # type: ignore[arg-type]

        assert result["errors"][0]["failure_type"] == FailureType.INITIALIZATION_FAILED.value
