"""LangGraph state definition for the research pipeline."""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, Literal, TypedDict
from uuid import UUID

# --- Supporting Types ---


class ToolResult(TypedDict):
    """Result from a tool execution."""

    tool_name: str
    status: Literal["success", "failed", "skipped"]
    data: dict[str, Any] | None
    error: str | None
    duration_ms: int


class AtomicClaim(TypedDict):
    """Single extracted claim from tool results."""

    content: str
    source_url: str | None
    source_type: str
    confidence_score: float
    relevance_score: float
    # Analysis enrichments (optional, added by analyze node)
    sentiment: dict[str, Any] | None
    entities: list[dict[str, Any]] | None
    emotions: dict[str, Any] | None


class SynthesizedFinding(TypedDict):
    """Clustered and scored finding."""

    title: str
    description: str
    frequency_score: float
    severity: Literal["critical", "high", "medium", "low", "informational"]
    confidence_score: float
    evidence_sources: list[str]
    cluster_id: str | None


# --- Main State ---


class ResearchState(TypedDict, total=False):
    """
    Central state for the research pipeline.

    All list fields use `Annotated[..., add]` reducers for LangGraph
    accumulation semantics.
    """

    # Run Configuration (required)
    run_id: UUID
    template_id: UUID
    is_test_mode: bool
    scenario_id: UUID | str | None  # Golden scenario ID for test mode
    cross_run_context: Literal["none", "read_only", "full"]

    # Input (required)
    target_query: str
    target_persona: dict[str, Any]
    instruction_prompt: str

    # Provider Config (Axis M + E)
    llm_provider: str
    llm_model: str
    embedding_model: str

    # Tool Config (Axis T)
    enabled_tools: list[str]
    pending_tools: list[str]
    retry_queue: list[tuple[str, int]]  # (tool_name, retry_count)

    # Results (with reducers for accumulation)
    tool_results: Annotated[list[ToolResult], add]
    extracted_claims: Annotated[list[AtomicClaim], add]
    synthesized_findings: Annotated[list[SynthesizedFinding], add]

    # Execution Control
    current_phase: Literal["tool_execution", "extraction", "synthesis", "complete", "error"]
    errors: Annotated[list[dict[str, Any]], add]

    # Cross-Run Context (Axis R)
    previous_run_findings: list[SynthesizedFinding]

    # Synthesis Config (Axis S)
    clustering_config: dict[str, Any]
    source_weights: dict[str, float]

    # Reranking Config (Axis R)
    reranker_model: str | None

    # Analysis Config (Axis A)
    analysis_models: list[str]

    # Fine-tuning Config (Axis F) - reserved for future use
    finetune_datasets: list[str]


# --- State Helpers ---


def create_initial_state(
    run_id: UUID,
    template_id: UUID,
    target_query: str,
    instruction_prompt: str,
    enabled_tools: list[str],
    *,
    is_test_mode: bool = False,
    scenario_id: UUID | str | None = None,
    cross_run_context: Literal["none", "read_only", "full"] = "none",
    target_persona: dict[str, Any] | None = None,
    llm_provider: str = "openai",
    llm_model: str = "gpt-4o",
    embedding_model: str = "openai/text-embedding-3-small",
    similarity_threshold: float = 0.85,
    source_weights: dict[str, float] | None = None,
    reranker_model: str | None = None,
    analysis_models: list[str] | None = None,
    finetune_datasets: list[str] | None = None,
) -> ResearchState:
    """Factory function to create initial pipeline state.

    Args:
        run_id: Unique identifier for this research run.
        template_id: ID of the research template being used.
        target_query: The research query to investigate.
        instruction_prompt: System prompt for LLM guidance.
        enabled_tools: List of tool names to use in the pipeline.
        is_test_mode: Whether running in golden scenario test mode.
        scenario_id: ID of golden scenario when is_test_mode is True.
        cross_run_context: Level of context sharing across runs.
        target_persona: User persona configuration for personalization.
        llm_provider: LLM provider name (default: "openai").
        llm_model: Model name to use (default: "gpt-4o").
        embedding_model: Embedding model for similarity (default: "openai/text-embedding-3-small").
        similarity_threshold: Threshold for claim clustering (default: 0.85).
        source_weights: Optional weights for different source types.

    Returns:
        Initialized ResearchState with default values and empty accumulators.
    """
    return ResearchState(
        run_id=run_id,
        template_id=template_id,
        is_test_mode=is_test_mode,
        scenario_id=scenario_id,
        cross_run_context=cross_run_context,
        target_query=target_query,
        target_persona=target_persona or {},
        instruction_prompt=instruction_prompt,
        llm_provider=llm_provider,
        llm_model=llm_model,
        embedding_model=embedding_model,
        enabled_tools=enabled_tools,
        pending_tools=enabled_tools.copy(),
        retry_queue=[],
        tool_results=[],
        extracted_claims=[],
        synthesized_findings=[],
        current_phase="tool_execution",
        errors=[],
        previous_run_findings=[],
        clustering_config={"similarity_threshold": similarity_threshold},
        source_weights=source_weights or {},
        reranker_model=reranker_model,
        analysis_models=analysis_models or [],
        finetune_datasets=finetune_datasets or [],
    )
