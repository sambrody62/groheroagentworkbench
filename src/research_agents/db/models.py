"""Pydantic models for database tables."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

# --- Base Model ---


class DBModel(BaseModel):
    """Base model with common configuration."""

    model_config = ConfigDict(
        from_attributes=True,
        populate_by_name=True,
        json_schema_extra={"examples": []},
    )


# --- 1. Agent Templates ---


class AgentTemplateBase(DBModel):
    """Base fields for agent template."""

    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = None

    # Axis P: Prompts
    instruction_prompt: str = Field(..., min_length=1)

    # Axis C: Context
    target_persona: str | None = None

    # Axis T: Tools
    enabled_tools: list[str] = Field(default_factory=list)
    negative_constraints: list[str] = Field(default_factory=list)

    # Axis E: Embeddings
    embedding_model: str = "openai/text-embedding-3-small"

    # Axis M: Model
    llm_provider: Literal["openai", "anthropic"] = "openai"
    llm_model: str = "gpt-4o"

    # Axis S: Synthesis
    similarity_threshold: float = Field(0.85, ge=0.0, le=1.0)
    source_weights: dict[str, float] = Field(default_factory=dict)

    # Axis R: Reranking
    reranker_model: str | None = None

    # Axis A: Analysis
    analysis_models: list[str] = Field(default_factory=list)

    # Axis F: Fine-tuning
    finetune_datasets: list[str] = Field(default_factory=list)

    # Execution Config
    max_iterations: int = Field(10, ge=1, le=100)
    cross_run_context: Literal["none", "read_only", "full"] = "none"

    is_active: bool = True


class AgentTemplateCreate(AgentTemplateBase):
    """Fields for creating a new template."""

    pass


class AgentTemplateUpdate(DBModel):
    """Fields for updating a template (all optional)."""

    name: str | None = None
    description: str | None = None
    instruction_prompt: str | None = None
    target_persona: str | None = None
    enabled_tools: list[str] | None = None
    negative_constraints: list[str] | None = None
    embedding_model: str | None = None
    llm_provider: Literal["openai", "anthropic"] | None = None
    llm_model: str | None = None
    similarity_threshold: float | None = None
    source_weights: dict[str, float] | None = None
    reranker_model: str | None = None
    analysis_models: list[str] | None = None
    finetune_datasets: list[str] | None = None
    max_iterations: int | None = None
    cross_run_context: Literal["none", "read_only", "full"] | None = None
    is_active: bool | None = None


class AgentTemplate(AgentTemplateBase):
    """Complete template model with DB fields."""

    id: UUID
    version: int = 1
    created_at: datetime
    updated_at: datetime


# --- 2. Agent Runs ---


class AgentRunBase(DBModel):
    """Base fields for agent run."""

    template_id: UUID
    input_query: str = Field(..., min_length=1)
    is_test_mode: bool = False
    golden_scenario_id: UUID | None = None
    cross_run_context: Literal["none", "read_only", "full"] | None = None
    parent_run_id: UUID | None = None


class AgentRunCreate(AgentRunBase):
    """Fields for creating a new run."""

    pass


class AgentRunUpdate(DBModel):
    """Fields for updating a run."""

    status: Literal["running", "completed", "partial", "failed"] | None = None
    error_log: list[dict[str, Any]] | None = None
    total_tokens_used: int | None = None
    total_execution_time_ms: int | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


class AgentRun(AgentRunBase):
    """Complete run model with DB fields."""

    id: UUID
    status: Literal["running", "completed", "partial", "failed"] = "running"
    error_log: list[dict[str, Any]] = Field(default_factory=list)
    total_tokens_used: int = 0
    total_execution_time_ms: int | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


# --- 3. Golden Scenarios (Phase 3, stub for now) ---


class GoldenScenarioBase(DBModel):
    """Base fields for golden scenario."""

    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = None
    input_query: str = Field(..., min_length=1)
    template_id: UUID
    mock_tool_outputs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    expected_insights: list[dict[str, Any]] = Field(default_factory=list)
    expected_findings: list[dict[str, Any]] = Field(default_factory=list)
    is_active: bool = True
    # Source tracking for experiment-promoted scenarios
    source_experiment_id: UUID | None = None
    source_run_id: UUID | None = None


class GoldenScenario(GoldenScenarioBase):
    """Complete scenario model with DB fields."""

    id: UUID
    created_at: datetime


class GoldenScenarioCreate(GoldenScenarioBase):
    """Model for creating a golden scenario."""

    pass


# --- 4. Atomic Findings (Phase 5, stub for now) ---


class AtomicFindingBase(DBModel):
    """Base fields for atomic finding."""

    run_id: UUID
    content: str = Field(..., min_length=1)
    source_url: str | None = None
    source_type: str = Field(..., min_length=1)
    source_metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None  # vector(1536)
    embedding_model: str | None = None
    confidence_score: float | None = Field(None, ge=0.0, le=1.0)
    relevance_score: float | None = Field(None, ge=0.0, le=1.0)
    is_duplicate: bool = False
    duplicate_of: UUID | None = None


class AtomicFinding(AtomicFindingBase):
    """Complete finding model with DB fields."""

    id: UUID
    content_hash: str  # Generated column
    extracted_at: datetime


# --- 5. Synthesized Insights (Phase 5, stub for now) ---


class SynthesizedInsightBase(DBModel):
    """Base fields for synthesized insight."""

    run_id: UUID
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    frequency_score: float = Field(1.0, ge=0.0)
    severity: Literal["critical", "high", "medium", "low", "informational"] = "medium"
    confidence_score: float | None = Field(None, ge=0.0, le=1.0)
    evidence_finding_ids: list[UUID] = Field(default_factory=list)
    evidence_sources: list[dict[str, Any]] = Field(default_factory=list)
    embedding: list[float] | None = None
    cluster_id: str | None = None


class SynthesizedInsight(SynthesizedInsightBase):
    """Complete insight model with DB fields."""

    id: UUID
    created_at: datetime


# --- 6. Tool Executions (Phase 5, stub for now) ---


class ToolExecutionBase(DBModel):
    """Base fields for tool execution."""

    run_id: UUID
    tool_name: str = Field(..., min_length=1)
    status: Literal["pending", "running", "success", "failed", "skipped"] = "pending"
    input_params: dict[str, Any] = Field(default_factory=dict)
    output_data: dict[str, Any] | None = None
    error_message: str | None = None
    retry_count: int = 0


class ToolExecutionUpdate(DBModel):
    """Fields for updating a tool execution."""

    status: Literal["pending", "running", "success", "failed", "skipped"] | None = None
    output_data: dict[str, Any] | None = None
    error_message: str | None = None
    retry_count: int | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_ms: int | None = None


class ToolExecution(ToolExecutionBase):
    """Complete execution model with DB fields."""

    id: UUID
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_ms: int | None = None


# --- 7. Experiments (A/B Testing) ---

# Type alias for the 10 GAQF axes
AxisCode = Literal["P", "C", "T", "X", "E", "S", "M", "R", "A", "F"]

# Status types for experiments
ExperimentStatus = Literal["draft", "running", "completed", "archived"]


class WinnerRatings(DBModel):
    """Structured ratings for experiment winner selection."""

    actionability: int = Field(..., ge=1, le=5, description="How actionable are the insights?")
    novelty: int = Field(..., ge=1, le=5, description="How novel/unexpected are the findings?")
    accuracy: int = Field(..., ge=1, le=5, description="How accurate/factual are the results?")
    relevance: int = Field(..., ge=1, le=5, description="How relevant to the query?")
    efficiency: int = Field(..., ge=1, le=5, description="How efficient (tokens/time)?")
    notes: str | None = Field(None, description="Optional notes about the selection")


class ExperimentBase(DBModel):
    """Base fields for experiment."""

    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = None
    base_template_id: UUID | None = None
    varied_axis: AxisCode
    input_query: str = Field(..., min_length=1)
    golden_scenario_id: UUID | None = None


class ExperimentCreate(ExperimentBase):
    """Fields for creating a new experiment."""

    pass


class ExperimentUpdate(DBModel):
    """Fields for updating an experiment."""

    name: str | None = None
    description: str | None = None
    status: ExperimentStatus | None = None
    winner_variant_id: UUID | None = None
    winner_ratings: WinnerRatings | None = None
    completed_at: datetime | None = None


class Experiment(ExperimentBase):
    """Complete experiment model with DB fields."""

    id: UUID
    status: ExperimentStatus = "draft"
    winner_variant_id: UUID | None = None
    winner_ratings: WinnerRatings | None = None
    created_at: datetime
    completed_at: datetime | None = None


# --- 8. Experiment Variants ---


class ExperimentVariantBase(DBModel):
    """Base fields for experiment variant."""

    experiment_id: UUID
    name: str = Field(..., min_length=1, max_length=255)
    axis_value: dict[str, Any] = Field(..., description="Override value for the varied axis")
    is_control: bool = False


class ExperimentVariantCreate(ExperimentVariantBase):
    """Fields for creating a new variant."""

    pass


class ExperimentVariantUpdate(DBModel):
    """Fields for updating a variant."""

    name: str | None = None
    axis_value: dict[str, Any] | None = None
    run_id: UUID | None = None
    is_control: bool | None = None


class ExperimentVariant(ExperimentVariantBase):
    """Complete variant model with DB fields."""

    id: UUID
    run_id: UUID | None = None
    created_at: datetime
