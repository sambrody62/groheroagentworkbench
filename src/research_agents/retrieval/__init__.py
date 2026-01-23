"""Retrieval module for vector search and cross-run context.

This module provides:
- VectorStore: High-level interface for embedding and similarity search
- CrossRunContextManager: Axis R implementation for cross-run context modes

Example:
    from research_agents.retrieval import VectorStore, CrossRunContextManager

    # Vector search
    vector_store = VectorStore("openai/text-embedding-3-small")
    similar = await vector_store.search_findings("competitor analysis")

    # Cross-run context
    config = CrossRunConfig(mode="read_only")
    context_mgr = CrossRunContextManager(config)
    previous = await context_mgr.get_previous_findings(template_id, run_id)
"""

from .cross_run_context import CrossRunConfig, CrossRunContextManager
from .vector_store import VectorStore

__all__ = [
    "VectorStore",
    "CrossRunConfig",
    "CrossRunContextManager",
]
