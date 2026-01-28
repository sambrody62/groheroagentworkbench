"""Graph builder for the research pipeline.

This module constructs the LangGraph StateGraph that orchestrates
the research pipeline execution.

The pipeline flow (10-axis GAQF):
    initialize -> tool_manager -> [retry_router] -> extract_claims -> rerank -> analyze -> synthesize -> finalize
                      ^                |
                      |                v
                      +--- retry ------+
                                       |
                                       v
                                 error_handler -> END

Nodes:
- initialize: Entry point, loads template and sets up state
- tool_manager: Executes pending tools in parallel
- extract_claims: Extracts atomic claims from tool results
- rerank: Reranks claims using configured reranker (Axis R, optional)
- analyze: Enriches claims with NLP analysis (Axis A, optional)
- synthesize: Clusters and scores claims into findings
- finalize: Persists results and completes the run
- error_handler: Handles unrecoverable errors
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from langgraph.graph import END, StateGraph

from research_agents.core.state import ResearchState

from .nodes import (
    analyze_claims,
    error_handler,
    extract_claims,
    finalize_run,
    initialize_run,
    rerank_claims,
    synthesize_findings,
    tool_manager,
)
from .routing import retry_router

if TYPE_CHECKING:
    from typing import Any

    from langgraph.graph.state import CompiledStateGraph

logger = logging.getLogger(__name__)


def build_research_graph() -> CompiledStateGraph[Any]:
    """
    Build and compile the research pipeline graph.

    Creates a StateGraph with the following nodes:
    - initialize: Entry point, loads template and sets up state
    - tool_manager: Executes pending tools in parallel
    - extract_claims: Extracts atomic claims from tool results
    - rerank: Reranks claims using configured reranker (Axis R)
    - analyze: Enriches claims with NLP analysis (Axis A)
    - synthesize: Clusters and scores claims into findings
    - finalize: Persists results and completes the run
    - error_handler: Handles unrecoverable errors

    Routing logic:
    - After tool_manager: retry_router decides next step
      - If retry_queue not empty: back to tool_manager
      - If all tools failed: error_handler
      - Otherwise: extract_claims

    Returns:
        Compiled StateGraph ready for execution via ainvoke()

    Example:
        graph = build_research_graph()
        state = create_initial_state(...)
        result = await graph.ainvoke(state)
    """
    logger.info("Building research pipeline graph")

    # Create graph with ResearchState type
    graph: StateGraph[ResearchState] = StateGraph(ResearchState)

    # Add all nodes
    graph.add_node("initialize", initialize_run)
    graph.add_node("tool_manager", tool_manager)
    graph.add_node("extract_claims", extract_claims)
    graph.add_node("rerank", rerank_claims)  # Axis R: Reranking
    graph.add_node("analyze", analyze_claims)  # Axis A: Analysis
    graph.add_node("synthesize", synthesize_findings)
    graph.add_node("finalize", finalize_run)
    graph.add_node("error_handler", error_handler)

    # Set entry point
    graph.set_entry_point("initialize")

    # Add edges
    # initialize -> tool_manager (always)
    graph.add_edge("initialize", "tool_manager")

    # tool_manager -> conditional routing based on retry needs
    graph.add_conditional_edges(
        "tool_manager",
        retry_router,
        {
            "tool_manager": "tool_manager",  # Retry needed
            "extract_claims": "extract_claims",  # Proceed to extraction
            "error_handler": "error_handler",  # All tools failed
        },
    )

    # Linear flow after extraction: extract -> rerank -> analyze -> synthesize
    graph.add_edge("extract_claims", "rerank")
    graph.add_edge("rerank", "analyze")
    graph.add_edge("analyze", "synthesize")
    graph.add_edge("synthesize", "finalize")

    # Terminal edges
    graph.add_edge("finalize", END)
    graph.add_edge("error_handler", END)

    # Compile the graph
    compiled = graph.compile()
    logger.info("Research pipeline graph compiled successfully")

    return compiled
