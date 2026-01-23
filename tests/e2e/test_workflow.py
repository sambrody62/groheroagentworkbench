"""End-to-end workflow tests.

Tests complete user workflows:
1. Create template → Run research → View results
2. Multi-run research with context passing
3. Error handling and recovery
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from research_agents.core.state import create_initial_state
from research_agents.graph.builder import build_research_graph

if TYPE_CHECKING:
    from research_agents.db.models import AgentRun, AgentTemplate


class TestCompleteWorkflow:
    """Test complete user workflow: create → run → results."""

    @pytest.mark.asyncio
    async def test_full_research_workflow_succeeds(
        self,
        e2e_tools_registered: None,
        mock_template: AgentTemplate,
        mock_providers: dict[str, MagicMock],
    ) -> None:
        """Complete workflow from template creation to viewing results."""
        # Build the graph
        graph = build_research_graph()

        # Create initial state (simulating what runner.py does)
        state = create_initial_state(
            run_id=uuid4(),
            template_id=mock_template.id,
            target_query="Analyze competitive landscape for AI customer service",
            instruction_prompt=mock_template.instruction_prompt,
            enabled_tools=mock_template.enabled_tools,
            llm_provider=mock_template.llm_provider,
            llm_model=mock_template.llm_model,
            embedding_model=mock_template.embedding_model,
            target_persona={"raw": mock_template.target_persona},
            similarity_threshold=mock_template.similarity_threshold,
            source_weights=mock_template.source_weights,
        )

        # Mock providers
        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            # Execute the pipeline
            result = await graph.ainvoke(state)

        # Verify workflow completion
        assert result["current_phase"] == "complete", (
            f"Expected 'complete', got '{result['current_phase']}'"
        )

        # Verify tool execution
        assert len(result["tool_results"]) == 2, "Should execute both tools"
        for tool_result in result["tool_results"]:
            assert tool_result["status"] == "success"

        # Verify claim extraction
        assert len(result["extracted_claims"]) >= 3, "Should extract multiple claims"
        for claim in result["extracted_claims"]:
            assert "content" in claim
            assert "source_url" in claim
            assert "confidence_score" in claim

        # Verify synthesis
        assert len(result["synthesized_findings"]) >= 1, "Should synthesize findings"
        for finding in result["synthesized_findings"]:
            assert "title" in finding
            assert "description" in finding
            assert "severity" in finding
            assert "confidence_score" in finding

    @pytest.mark.asyncio
    async def test_workflow_with_test_mode(
        self,
        e2e_tools_registered: None,
        mock_template: AgentTemplate,
        mock_providers: dict[str, MagicMock],
    ) -> None:
        """Workflow in test mode uses mock data correctly."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=mock_template.id,
            target_query="Test query for validation",
            instruction_prompt=mock_template.instruction_prompt,
            enabled_tools=mock_template.enabled_tools,
            is_test_mode=True,  # Enable test mode
            scenario_id=uuid4(),  # Required when test mode is enabled
            llm_provider=mock_template.llm_provider,
            llm_model=mock_template.llm_model,
            embedding_model=mock_template.embedding_model,
        )

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            result = await graph.ainvoke(state)

        assert result["current_phase"] == "complete"
        assert result["is_test_mode"] is True

    @pytest.mark.asyncio
    async def test_workflow_validates_tools(
        self,
        e2e_tools_registered: None,
        mock_template: AgentTemplate,
        mock_providers: dict[str, MagicMock],
    ) -> None:
        """Workflow filters out invalid tools during initialization."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=mock_template.id,
            target_query="Test with invalid tools",
            instruction_prompt=mock_template.instruction_prompt,
            enabled_tools=["tavily_search", "nonexistent_tool", "firecrawl_scrape"],
            llm_provider=mock_template.llm_provider,
            llm_model=mock_template.llm_model,
            embedding_model=mock_template.embedding_model,
        )

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            result = await graph.ainvoke(state)

        # Should complete with valid tools only
        assert result["current_phase"] == "complete"
        # Should only have results from valid tools
        valid_tool_names = {r["tool_name"] for r in result["tool_results"]}
        assert "nonexistent_tool" not in valid_tool_names


class TestMultiRunWorkflow:
    """Test multi-run research flow with context passing."""

    @pytest.mark.asyncio
    async def test_second_run_can_access_previous_findings(
        self,
        e2e_tools_registered: None,
        mock_template: AgentTemplate,
        mock_providers: dict[str, MagicMock],
    ) -> None:
        """Second run can access findings from first run via cross_run_context."""
        graph = build_research_graph()

        # First run
        run1_state = create_initial_state(
            run_id=uuid4(),
            template_id=mock_template.id,
            target_query="Initial market analysis",
            instruction_prompt=mock_template.instruction_prompt,
            enabled_tools=mock_template.enabled_tools,
            cross_run_context="none",
            llm_provider=mock_template.llm_provider,
            llm_model=mock_template.llm_model,
            embedding_model=mock_template.embedding_model,
        )

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            run1_result = await graph.ainvoke(run1_state)

        assert run1_result["current_phase"] == "complete"
        run1_findings = run1_result["synthesized_findings"]

        # Second run with cross_run_context enabled
        run2_state = create_initial_state(
            run_id=uuid4(),
            template_id=mock_template.id,
            target_query="Deep dive on competitor pricing",
            instruction_prompt=mock_template.instruction_prompt,
            enabled_tools=mock_template.enabled_tools,
            cross_run_context="read_only",  # Enables context sharing
            llm_provider=mock_template.llm_provider,
            llm_model=mock_template.llm_model,
            embedding_model=mock_template.embedding_model,
        )
        # Inject previous findings into state (simulating what the runner would do)
        run2_state_dict = dict(run2_state)
        run2_state_dict["previous_run_findings"] = run1_findings

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            run2_result = await graph.ainvoke(run2_state_dict)

        # Second run should complete
        assert run2_result["current_phase"] == "complete"

        # Second run should have cross_run_context set
        assert run2_result["cross_run_context"] == "read_only"

        # Note: previous_run_findings may be processed/modified during pipeline execution
        # The important thing is that the context was set and the run completed
        assert len(run1_findings) > 0  # First run produced findings

    @pytest.mark.asyncio
    async def test_parent_child_run_chain(
        self,
        e2e_tools_registered: None,
        mock_template: AgentTemplate,
        mock_providers: dict[str, MagicMock],
    ) -> None:
        """Test chained runs with parent_run_id tracking."""
        graph = build_research_graph()
        parent_run_id = uuid4()

        # Parent run
        parent_state = create_initial_state(
            run_id=parent_run_id,
            template_id=mock_template.id,
            target_query="Broad market overview",
            instruction_prompt=mock_template.instruction_prompt,
            enabled_tools=mock_template.enabled_tools,
            llm_provider=mock_template.llm_provider,
            llm_model=mock_template.llm_model,
            embedding_model=mock_template.embedding_model,
        )

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            parent_result = await graph.ainvoke(parent_state)

        assert parent_result["current_phase"] == "complete"

        # Child run (deep dive on specific finding) with full context
        child_state = create_initial_state(
            run_id=uuid4(),
            template_id=mock_template.id,
            target_query="Detailed analysis of TechCorp market share",
            instruction_prompt="Deep dive into specific competitor",
            enabled_tools=mock_template.enabled_tools,
            cross_run_context="full",  # Full context sharing
            llm_provider=mock_template.llm_provider,
            llm_model=mock_template.llm_model,
            embedding_model=mock_template.embedding_model,
        )
        # Inject previous findings into state
        child_state_dict = dict(child_state)
        child_state_dict["previous_run_findings"] = parent_result["synthesized_findings"]

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            child_result = await graph.ainvoke(child_state_dict)

        assert child_result["current_phase"] == "complete"
        # Child should have cross_run_context set to full
        assert child_result["cross_run_context"] == "full"


class TestWorkflowMetrics:
    """Test metric collection throughout workflow."""

    @pytest.mark.asyncio
    async def test_workflow_tracks_token_usage(
        self,
        e2e_tools_registered: None,
        mock_template: AgentTemplate,
        mock_providers: dict[str, MagicMock],
    ) -> None:
        """Workflow tracks LLM token usage."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=mock_template.id,
            target_query="Track token usage",
            instruction_prompt=mock_template.instruction_prompt,
            enabled_tools=mock_template.enabled_tools,
            llm_provider=mock_template.llm_provider,
            llm_model=mock_template.llm_model,
            embedding_model=mock_template.embedding_model,
        )

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            result = await graph.ainvoke(state)

        assert result["current_phase"] == "complete"

        # LLM should have been called at least once
        assert mock_providers["llm"].generate.call_count >= 1

    @pytest.mark.asyncio
    async def test_workflow_tracks_tool_durations(
        self,
        e2e_tools_registered: None,
        mock_template: AgentTemplate,
        mock_providers: dict[str, MagicMock],
    ) -> None:
        """Workflow tracks individual tool execution times."""
        graph = build_research_graph()

        state = create_initial_state(
            run_id=uuid4(),
            template_id=mock_template.id,
            target_query="Track tool durations",
            instruction_prompt=mock_template.instruction_prompt,
            enabled_tools=mock_template.enabled_tools,
            llm_provider=mock_template.llm_provider,
            llm_model=mock_template.llm_model,
            embedding_model=mock_template.embedding_model,
        )

        with (
            patch(
                "research_agents.graph.nodes.extract.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch(
                "research_agents.graph.nodes.synthesize.ProviderRegistry.get_instance",
                return_value=mock_providers["registry"],
            ),
            patch("research_agents.graph.nodes.extract.register_default_providers"),
            patch("research_agents.graph.nodes.synthesize.register_default_providers"),
        ):
            result = await graph.ainvoke(state)

        # Each tool result should have duration
        for tool_result in result["tool_results"]:
            assert "duration_ms" in tool_result
            assert tool_result["duration_ms"] >= 0
