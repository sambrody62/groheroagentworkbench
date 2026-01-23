"""End-to-end integration tests for the research pipeline."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from research_agents.core.state import create_initial_state
from research_agents.graph.builder import build_research_graph
from research_agents.providers.base import EmbeddingResponse, LLMResponse


class TestFullPipelineIntegration:
    """End-to-end tests for the full pipeline."""

    @pytest.fixture
    def mock_llm_provider(self) -> MagicMock:
        """Create mock LLM provider."""
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(
            return_value=LLMResponse(
                content="""[
                    {
                        "content": "Test claim from search results",
                        "source_url": "https://example.com/1",
                        "source_type": "web_search",
                        "confidence_score": 0.9,
                        "relevance_score": 0.85
                    },
                    {
                        "content": "Another test claim with high confidence",
                        "source_url": "https://example.com/2",
                        "source_type": "web_search",
                        "confidence_score": 0.85,
                        "relevance_score": 0.8
                    }
                ]""",
                model="gpt-4o",
                input_tokens=500,
                output_tokens=200,
                finish_reason="stop",
                latency_ms=1500.0,
            )
        )
        return mock_llm

    @pytest.fixture
    def mock_embedding_provider(self) -> MagicMock:
        """Create mock embedding provider."""
        mock_embedder = MagicMock()
        mock_embedder.embed_batch = AsyncMock(
            return_value=EmbeddingResponse(
                embeddings=[
                    [0.1] * 1536,
                    [0.2] * 1536,
                ],
                model="text-embedding-3-small",
                total_tokens=50,
                latency_ms=100.0,
            )
        )
        return mock_embedder

    @pytest.fixture
    def mock_severity_llm(self) -> MagicMock:
        """Create mock LLM for severity classification."""
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(
            return_value=LLMResponse(
                content="medium",
                model="gpt-4o",
                input_tokens=100,
                output_tokens=1,
                finish_reason="stop",
                latency_ms=200.0,
            )
        )
        return mock_llm

    @pytest.mark.asyncio
    async def test_pipeline_completes_with_mock_tools(
        self,
        mock_tools_registered: None,
        mock_llm_provider: MagicMock,
        mock_embedding_provider: MagicMock,
    ) -> None:
        """Pipeline should complete successfully with mock tools."""
        # Build the graph
        graph = build_research_graph()

        # Create initial state
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="competitive analysis for tech startups",
            instruction_prompt="Extract key facts about competitors.",
            enabled_tools=["mock_search", "mock_scrape"],
            llm_provider="openai",
            llm_model="gpt-4o",
            embedding_model="openai/text-embedding-3-small",
        )

        # Mock the provider registry
        mock_registry = MagicMock()
        mock_registry.get_llm.return_value = mock_llm_provider
        mock_registry.get_embedding.return_value = mock_embedding_provider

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

        # Verify pipeline completed
        assert result["current_phase"] == "complete"

        # Verify tool execution
        assert len(result["tool_results"]) >= 1
        successful_tools = [r for r in result["tool_results"] if r["status"] == "success"]
        assert len(successful_tools) >= 1

        # Verify claim extraction
        assert len(result["extracted_claims"]) >= 1

        # Verify synthesis
        assert len(result["synthesized_findings"]) >= 1

    @pytest.mark.asyncio
    async def test_pipeline_handles_all_tools_failing(self, mock_tools_registered: None) -> None:
        """Pipeline should route to error_handler when all tools fail."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["mock_failing"],
        )

        result = await graph.ainvoke(state)

        # Should end in error phase
        assert result["current_phase"] == "error"

        # Should have recorded errors
        assert len(result["errors"]) > 0

    @pytest.mark.asyncio
    async def test_pipeline_continues_with_partial_tool_success(
        self,
        mock_tools_registered: None,
        mock_llm_provider: MagicMock,
        mock_embedding_provider: MagicMock,
    ) -> None:
        """Pipeline should continue when at least one tool succeeds."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["mock_search", "mock_failing"],
        )

        mock_registry = MagicMock()
        mock_registry.get_llm.return_value = mock_llm_provider
        mock_registry.get_embedding.return_value = mock_embedding_provider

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


class TestPipelineEdgeCases:
    """Tests for pipeline edge cases and error handling."""

    @pytest.mark.asyncio
    async def test_pipeline_handles_no_valid_tools(self) -> None:
        """Pipeline should handle when no tools are valid."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["nonexistent_tool"],
        )

        result = await graph.ainvoke(state)

        # Should end in error phase
        assert result["current_phase"] == "error"

    @pytest.mark.asyncio
    async def test_pipeline_handles_extraction_failure(self, mock_tools_registered: None) -> None:
        """Pipeline should handle LLM extraction failures gracefully."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["mock_search"],
        )

        # Mock LLM to raise exception
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(side_effect=Exception("LLM API error"))

        mock_registry = MagicMock()
        mock_registry.get_llm.return_value = mock_llm

        # Also need to mock embedding for synthesis
        mock_embedder = MagicMock()
        mock_embedder.embed_batch = AsyncMock(
            return_value=EmbeddingResponse(
                embeddings=[],
                model="text-embedding-3-small",
                total_tokens=0,
                latency_ms=0.0,
            )
        )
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

        # Should still complete (with empty claims)
        assert result["current_phase"] == "complete"
        assert len(result["errors"]) > 0
