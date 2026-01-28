"""Pipeline node implementations.

Nodes are the processing units of the LangGraph pipeline.
Each node takes a ResearchState and returns state updates.

Available nodes:
- initialize: Entry point that sets up the pipeline state
- tool_manager: Executes pending tools in parallel
- extract: Extracts atomic claims from tool results using LLM
- rerank: Reranks claims using configured reranker (Axis R)
- analyze: Enriches claims with NLP analysis (Axis A)
- synthesize: Clusters claims and generates synthesized findings
- finalize: Persists results and completes the run
- error_handler: Handles unrecoverable errors
"""

from .analyze import analyze_claims
from .error_handler import error_handler
from .extract import extract_claims
from .finalize import finalize_run
from .initialize import initialize_run
from .rerank import rerank_claims
from .synthesize import synthesize_findings
from .tool_manager import tool_manager

__all__ = [
    "initialize_run",
    "tool_manager",
    "extract_claims",
    "rerank_claims",
    "analyze_claims",
    "synthesize_findings",
    "finalize_run",
    "error_handler",
]
