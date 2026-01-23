"""LangGraph pipeline for research agent execution.

This module provides the core pipeline infrastructure:
- Graph builder for constructing the research workflow
- Node implementations for each pipeline stage
- Routing logic for conditional execution
- Prompt templates for LLM interactions

Usage:
    from research_agents.graph import build_research_graph
    from research_agents.core.state import create_initial_state

    # Build and compile the graph
    graph = build_research_graph()

    # Create initial state and run
    state = create_initial_state(...)
    result = await graph.ainvoke(state)
"""

from .builder import build_research_graph

__all__ = ["build_research_graph"]
