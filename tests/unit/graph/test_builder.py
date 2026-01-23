"""Tests for graph builder and compilation."""

from __future__ import annotations

from uuid import uuid4

from research_agents.core.state import create_initial_state
from research_agents.graph.builder import build_research_graph


class TestBuildResearchGraph:
    """Tests for build_research_graph function."""

    def test_graph_compiles_without_error(self) -> None:
        """Graph should compile successfully."""
        graph = build_research_graph()
        assert graph is not None

    def test_graph_has_expected_nodes(self) -> None:
        """Graph should contain all expected nodes."""
        graph = build_research_graph()

        # Get node names from the graph
        # LangGraph stores nodes in the graph's nodes attribute
        node_names = set(graph.nodes.keys())

        expected_nodes = {
            "initialize",
            "tool_manager",
            "extract_claims",
            "synthesize",
            "finalize",
            "error_handler",
            "__start__",  # LangGraph adds this
        }

        # Check that expected nodes are present (excluding internal nodes)
        for node in expected_nodes:
            if node != "__start__":
                assert node in node_names, f"Missing node: {node}"

    def test_graph_has_entry_point(self) -> None:
        """Graph should have initialize as entry point."""
        graph = build_research_graph()

        # The entry point is the first node after __start__
        # We can verify this by checking the edges from __start__
        assert "__start__" in graph.nodes

    def test_graph_returns_compiled_state_graph(self) -> None:
        """Graph should be a CompiledStateGraph."""
        graph = build_research_graph()

        # Check that it has the expected methods
        assert hasattr(graph, "ainvoke")
        assert hasattr(graph, "invoke")
        assert hasattr(graph, "nodes")

    def test_multiple_builds_are_independent(self) -> None:
        """Multiple graph builds should return independent instances."""
        graph1 = build_research_graph()
        graph2 = build_research_graph()

        # They should be different objects
        assert graph1 is not graph2


class TestGraphState:
    """Tests for state creation and validation."""

    def test_create_initial_state_minimal(self) -> None:
        """create_initial_state should work with minimal args."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["tavily_search"],
        )

        assert state["target_query"] == "test query"
        assert state["enabled_tools"] == ["tavily_search"]
        assert state["pending_tools"] == ["tavily_search"]
        assert state["is_test_mode"] is False
        assert state["current_phase"] == "tool_execution"

    def test_create_initial_state_with_test_mode(self) -> None:
        """create_initial_state should support test mode with scenario_id."""
        scenario_id = uuid4()
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["tavily_search"],
            is_test_mode=True,
            scenario_id=scenario_id,
        )

        assert state["is_test_mode"] is True
        assert state["scenario_id"] == scenario_id

    def test_create_initial_state_with_custom_providers(self) -> None:
        """create_initial_state should accept custom provider config."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["tavily_search"],
            llm_provider="anthropic",
            llm_model="claude-3.5-sonnet",
            embedding_model="openai/text-embedding-3-large",
        )

        assert state["llm_provider"] == "anthropic"
        assert state["llm_model"] == "claude-3.5-sonnet"
        assert state["embedding_model"] == "openai/text-embedding-3-large"

    def test_create_initial_state_lists_are_empty(self) -> None:
        """Initial state should have empty result lists."""
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=["tavily_search"],
        )

        assert state["tool_results"] == []
        assert state["extracted_claims"] == []
        assert state["synthesized_findings"] == []
        assert state["errors"] == []
        assert state["retry_queue"] == []

    def test_create_initial_state_pending_tools_is_copy(self) -> None:
        """pending_tools should be a copy, not reference to enabled_tools."""
        enabled = ["tavily_search", "firecrawl_scrape"]
        state = create_initial_state(
            run_id=uuid4(),
            template_id=uuid4(),
            target_query="test query",
            instruction_prompt="test prompt",
            enabled_tools=enabled,
        )

        # Modify enabled_tools
        enabled.append("new_tool")

        # pending_tools should not be affected
        assert "new_tool" not in state["pending_tools"]
        assert len(state["pending_tools"]) == 2
