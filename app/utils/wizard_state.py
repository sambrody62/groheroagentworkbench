"""Wizard state management for AI-assisted agent template creation."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class WizardStep(str, Enum):
    """Steps in the AI-assisted wizard flow."""

    WELCOME = "welcome"
    RESEARCH_GOALS = "research_goals"
    NAME = "name"  # New step for naming the template
    AUDIENCE = "audience"
    TOOLS = "tools"
    MODEL = "model"
    SYNTHESIS = "synthesis"
    REVIEW = "review"
    COMPLETE = "complete"

    @property
    def display_name(self) -> str:
        """Human-readable step name."""
        names = {
            WizardStep.WELCOME: "Welcome",
            WizardStep.RESEARCH_GOALS: "Research Goals",
            WizardStep.NAME: "Name",
            WizardStep.AUDIENCE: "Audience",
            WizardStep.TOOLS: "Tools",
            WizardStep.MODEL: "Model",
            WizardStep.SYNTHESIS: "Synthesis",
            WizardStep.REVIEW: "Review",
            WizardStep.COMPLETE: "Complete",
        }
        return names.get(self, self.value.replace("_", " ").title())

    @property
    def step_number(self) -> int:
        """1-based step number for progress display."""
        steps = list(WizardStep)
        return steps.index(self) + 1

    @classmethod
    def total_steps(cls) -> int:
        """Total number of steps in the wizard."""
        return len(cls)


class ChatMessage(BaseModel):
    """A single message in the wizard conversation."""

    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant", "system"] = Field(
        ..., description="The role of the message sender"
    )
    content: str = Field(..., description="The message content")
    timestamp: float = Field(..., description="Unix timestamp when message was created")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata (e.g., config updates extracted from message)",
    )


class WizardConfig(BaseModel):
    """Accumulated configuration from wizard conversation.

    Maps to AgentTemplateCreate fields that will be populated
    through the conversation.
    """

    model_config = ConfigDict(validate_assignment=True)

    # Basic info
    name: str | None = None
    description: str | None = None

    # Axis P: Prompts
    instruction_prompt: str | None = None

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
    similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    source_weights: dict[str, float] = Field(default_factory=dict)

    # Axis R: Reranking
    reranker_model: str | None = None

    # Axis A: Analysis
    analysis_models: list[str] = Field(default_factory=list)

    # Axis F: Fine-tuning
    finetune_datasets: list[str] = Field(default_factory=list)

    # Execution Config
    max_iterations: int = Field(default=10, ge=1, le=100)
    cross_run_context: Literal["none", "read_only", "full"] = "none"

    def is_complete(self) -> bool:
        """Check if all required fields are populated."""
        return bool(self.name and self.instruction_prompt)

    def to_create_dict(self) -> dict[str, Any]:
        """Convert to dict suitable for AgentTemplateCreate."""
        data = self.model_dump(exclude_none=True)
        # Ensure required fields have defaults if not set
        if not data.get("enabled_tools"):
            data["enabled_tools"] = []
        if not data.get("negative_constraints"):
            data["negative_constraints"] = []
        if not data.get("source_weights"):
            data["source_weights"] = {}
        if not data.get("analysis_models"):
            data["analysis_models"] = []
        if not data.get("finetune_datasets"):
            data["finetune_datasets"] = []
        return data


class WizardState(BaseModel):
    """Complete state for the wizard conversation."""

    model_config = ConfigDict(validate_assignment=True)

    # Conversation history
    messages: list[ChatMessage] = Field(default_factory=list)

    # Current step in the wizard flow
    current_step: WizardStep = WizardStep.WELCOME

    # Accumulated configuration
    config: WizardConfig = Field(default_factory=WizardConfig)

    # AI-inferred metadata
    inferred_domain: str | None = Field(
        default=None, description="Research domain inferred from conversation"
    )
    suggested_tools: list[str] = Field(
        default_factory=list, description="Tools suggested based on domain"
    )
    generated_prompt: str | None = Field(
        default=None, description="AI-generated instruction prompt"
    )

    def add_message(
        self,
        role: Literal["user", "assistant", "system"],
        content: str,
        timestamp: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add a message to the conversation history."""
        message = ChatMessage(
            role=role,
            content=content,
            timestamp=timestamp,
            metadata=metadata or {},
        )
        self.messages.append(message)

    def get_conversation_for_api(self) -> list[dict[str, str]]:
        """Get conversation in format suitable for Claude API."""
        return [{"role": msg.role, "content": msg.content} for msg in self.messages]

    def advance_step(self) -> None:
        """Move to the next step in the wizard."""
        steps = list(WizardStep)
        current_idx = steps.index(self.current_step)
        if current_idx < len(steps) - 1:
            self.current_step = steps[current_idx + 1]

    def go_back_step(self) -> None:
        """Move to the previous step in the wizard."""
        steps = list(WizardStep)
        current_idx = steps.index(self.current_step)
        if current_idx > 0:
            self.current_step = steps[current_idx - 1]

    def reset(self) -> None:
        """Reset wizard to initial state."""
        self.messages = []
        self.current_step = WizardStep.WELCOME
        self.config = WizardConfig()
        self.inferred_domain = None
        self.suggested_tools = []
        self.generated_prompt = None


def create_initial_state() -> WizardState:
    """Create a fresh wizard state."""
    return WizardState()
