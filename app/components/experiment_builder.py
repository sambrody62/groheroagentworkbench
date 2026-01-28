"""Experiment builder components for creating and configuring A/B tests.

Provides UI components for:
- Experiment metadata (name, description)
- Base template selection
- Axis selection (which of 10 GAQF axes to vary)
- Axis-specific variant inputs (smart UI per axis type)
- Variant list management (add/remove variants)
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from uuid import UUID

import streamlit as st

from research_agents.db.models import AxisCode
from research_agents.experiments.runner import AXIS_TO_FIELDS
from research_agents.tools import ToolRegistry, discover_tools

if TYPE_CHECKING:
    from research_agents.db.models import AgentTemplate, Experiment

# Axis display info: code -> (name, emoji, description)
AXIS_INFO: dict[AxisCode, tuple[str, str, str]] = {
    "P": ("Prompt", "📝", "Instruction prompts and negative constraints"),
    "C": ("Persona/Context", "👤", "Target persona and domain context"),
    "T": ("Tools", "🔧", "Enabled tools and tool configuration"),
    "X": ("Cross-Run Context", "🔗", "Context sharing mode between runs"),
    "E": ("Embedding", "📊", "Embedding model selection"),
    "S": ("Synthesis", "🧩", "Similarity threshold and source weights"),
    "M": ("Model", "🤖", "LLM provider and model selection"),
    "R": ("Reranking", "🔄", "Reranker model selection"),
    "A": ("Analysis", "🧠", "Analysis models"),
    "F": ("Fine-tuning", "🎓", "Fine-tuning datasets"),
}


def experiment_metadata_form(
    experiment: Experiment | None = None,
) -> dict[str, Any]:
    """
    Form for experiment name and description.

    Args:
        experiment: Existing experiment to edit, or None for new

    Returns:
        Dict with 'name', 'description', 'input_query' fields
    """
    st.markdown("### 📋 Experiment Details")

    name = st.text_input(
        "Experiment Name",
        value=experiment.name if experiment else "",
        placeholder="e.g., Model Comparison: GPT-4o vs Claude",
        help="Unique name for this experiment",
    )

    description = st.text_area(
        "Description (optional)",
        value=experiment.description or "" if experiment else "",
        placeholder="Describe what you're testing and why",
        height=80,
    )

    input_query = st.text_area(
        "Research Query",
        value=experiment.input_query if experiment else "",
        placeholder="What research question should the agent investigate?",
        height=100,
        help="The query that will be used for all variants",
    )

    return {
        "name": name.strip(),
        "description": description.strip() if description.strip() else None,
        "input_query": input_query.strip(),
    }


def template_selector_for_experiment(
    templates: list[AgentTemplate],
    current_template_id: UUID | None = None,
) -> UUID | None:
    """
    Dropdown to select base template for experiment.

    Args:
        templates: List of available templates
        current_template_id: Currently selected template ID

    Returns:
        Selected template ID or None
    """
    st.markdown("### 🔧 Base Template")
    st.caption(
        "Select the template to use as baseline. The control variant will use this template unchanged."
    )

    if not templates:
        st.warning("No templates available. Create a template first.")
        return None

    options: dict[str, UUID] = {t.name: t.id for t in templates}
    option_names = list(options.keys())

    # Find current selection index
    default_idx = 0
    if current_template_id:
        for i, t in enumerate(templates):
            if t.id == current_template_id:
                default_idx = i
                break

    selected_name = st.selectbox(
        "Base Template",
        options=option_names,
        index=default_idx,
        label_visibility="collapsed",
    )

    return options.get(selected_name)


def axis_selector(
    current_axis: AxisCode | None = None,
) -> AxisCode | None:
    """
    Dropdown to select which axis to vary in the experiment.

    Args:
        current_axis: Currently selected axis

    Returns:
        Selected axis code
    """
    st.markdown("### 🎯 Varied Axis")
    st.caption("Select which axis to test variations on. Only one axis can vary per experiment.")

    # Build options with emoji and description
    options: dict[str, AxisCode] = {}
    for code, (name, emoji, desc) in AXIS_INFO.items():
        display = f"{emoji} {name} ({code}) - {desc}"
        options[display] = code

    option_names = list(options.keys())

    # Find current selection index
    default_idx = 0
    if current_axis:
        for i, code in enumerate(options.values()):
            if code == current_axis:
                default_idx = i
                break

    selected_display = st.selectbox(
        "Axis to Vary",
        options=option_names,
        index=default_idx,
        label_visibility="collapsed",
    )

    return options.get(selected_display)


def get_template_value_for_axis(
    template: AgentTemplate | None,
    axis: AxisCode,
) -> dict[str, Any]:
    """
    Extract the current value for an axis from a template.

    Args:
        template: Template to extract from
        axis: Which axis to get values for

    Returns:
        Dict with field values for the axis
    """
    if not template:
        return {}

    fields = AXIS_TO_FIELDS.get(axis, [])
    result = {}
    for field in fields:
        if hasattr(template, field):
            result[field] = getattr(template, field)
    return result


def axis_value_input(
    axis: AxisCode,
    variant_index: int,
    is_control: bool,
    default_value: dict[str, Any] | None = None,
    template: AgentTemplate | None = None,
) -> dict[str, Any]:
    """
    Render axis-specific input UI for a variant.

    Args:
        axis: Which axis this input is for
        variant_index: Index of the variant (for unique keys)
        is_control: Whether this is the control variant
        default_value: Default values for the fields
        template: Base template for context

    Returns:
        Dict with axis field values
    """
    default_value = default_value or {}
    key_prefix = f"variant_{variant_index}"

    if is_control:
        st.info("🔒 Control variant uses base template values unchanged")
        # Return template values for control
        return get_template_value_for_axis(template, axis)

    # Axis-specific input UIs
    if axis == "M":
        return _model_axis_input(key_prefix, default_value)
    elif axis == "P":
        return _prompt_axis_input(key_prefix, default_value)
    elif axis == "C":
        return _persona_axis_input(key_prefix, default_value)
    elif axis == "T":
        return _tools_axis_input(key_prefix, default_value)
    elif axis == "X":
        return _context_axis_input(key_prefix, default_value)
    elif axis == "E":
        return _embedding_axis_input(key_prefix, default_value)
    elif axis == "S":
        return _synthesis_axis_input(key_prefix, default_value)
    elif axis == "R":
        return _reranking_axis_input(key_prefix, default_value)
    elif axis == "A":
        return _analysis_axis_input(key_prefix, default_value)
    elif axis == "F":
        return _finetuning_axis_input(key_prefix, default_value)
    else:
        st.warning(f"Unknown axis: {axis}")
        return {}


def _model_axis_input(key_prefix: str, default_value: dict[str, Any]) -> dict[str, Any]:
    """Input for Model (M) axis - provider and model selection."""
    col1, col2 = st.columns(2)

    providers = ["openai", "anthropic"]
    default_provider = default_value.get("llm_provider", "openai")
    provider_idx = providers.index(default_provider) if default_provider in providers else 0

    with col1:
        llm_provider = st.selectbox(
            "Provider",
            options=providers,
            index=provider_idx,
            key=f"{key_prefix}_provider",
        )

    models = {
        "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"],
        "anthropic": ["claude-sonnet-4-20250514", "claude-3-5-haiku-20241022"],
    }
    provider_models = models.get(llm_provider, [])
    default_model = default_value.get("llm_model", provider_models[0] if provider_models else "")
    model_idx = provider_models.index(default_model) if default_model in provider_models else 0

    with col2:
        llm_model = st.selectbox(
            "Model",
            options=provider_models,
            index=model_idx,
            key=f"{key_prefix}_model",
        )

    return {"llm_provider": llm_provider, "llm_model": llm_model}


def _prompt_axis_input(key_prefix: str, default_value: dict[str, Any]) -> dict[str, Any]:
    """Input for Prompt (P) axis - instruction prompt and constraints."""
    instruction_prompt = st.text_area(
        "Instruction Prompt",
        value=default_value.get("instruction_prompt", ""),
        height=150,
        key=f"{key_prefix}_prompt",
        placeholder="You are a research agent. Given the query...",
    )

    constraints_str = st.text_input(
        "Negative Constraints (comma-separated)",
        value=", ".join(default_value.get("negative_constraints", [])),
        key=f"{key_prefix}_constraints",
        placeholder="press releases, marketing content",
    )
    negative_constraints = [c.strip() for c in constraints_str.split(",") if c.strip()]

    return {
        "instruction_prompt": instruction_prompt,
        "negative_constraints": negative_constraints,
    }


def _persona_axis_input(key_prefix: str, default_value: dict[str, Any]) -> dict[str, Any]:
    """Input for Persona/Context (C) axis."""
    target_persona = st.text_area(
        "Target Persona (JSON)",
        value=default_value.get("target_persona", ""),
        height=100,
        key=f"{key_prefix}_persona",
        placeholder='{"role": "Product Manager", "industry": "SaaS", "interests": [...]}',
    )

    # Validate JSON
    if target_persona.strip():
        try:
            json.loads(target_persona)
        except json.JSONDecodeError:
            st.warning("⚠️ Invalid JSON format")

    return {"target_persona": target_persona if target_persona.strip() else None}


def _tools_axis_input(key_prefix: str, default_value: dict[str, Any]) -> dict[str, Any]:
    """Input for Tools (T) axis - tool selection."""
    # Discover available tools
    discover_tools()
    registry = ToolRegistry.get_instance()
    available_tools = registry.list_all_metadata()
    tool_names = [t["name"] for t in available_tools]

    default_enabled = default_value.get("enabled_tools", [])

    enabled_tools = st.multiselect(
        "Enabled Tools",
        options=tool_names,
        default=[t for t in default_enabled if t in tool_names],
        key=f"{key_prefix}_tools",
    )

    constraints_str = st.text_input(
        "Negative Constraints (comma-separated)",
        value=", ".join(default_value.get("negative_constraints", [])),
        key=f"{key_prefix}_tool_constraints",
    )
    negative_constraints = [c.strip() for c in constraints_str.split(",") if c.strip()]

    return {"enabled_tools": enabled_tools, "negative_constraints": negative_constraints}


def _context_axis_input(key_prefix: str, default_value: dict[str, Any]) -> dict[str, Any]:
    """Input for Cross-Run Context (X) axis."""
    options = ["none", "read_only", "full"]
    default_val = default_value.get("cross_run_context", "none")
    default_idx = options.index(default_val) if default_val in options else 0

    cross_run_context = st.selectbox(
        "Cross-Run Context Mode",
        options=options,
        index=default_idx,
        key=f"{key_prefix}_context",
        help="none: No context sharing | read_only: Read from previous | full: Read and write",
    )

    return {"cross_run_context": cross_run_context}


def _embedding_axis_input(key_prefix: str, default_value: dict[str, Any]) -> dict[str, Any]:
    """Input for Embedding (E) axis."""
    options = [
        "openai/text-embedding-3-small",
        "openai/text-embedding-3-large",
        "sentence-transformers/all-MiniLM-L6-v2",
    ]
    default_val = default_value.get("embedding_model", options[0])
    default_idx = options.index(default_val) if default_val in options else 0

    embedding_model = st.selectbox(
        "Embedding Model",
        options=options,
        index=default_idx,
        key=f"{key_prefix}_embedding",
    )

    return {"embedding_model": embedding_model}


def _synthesis_axis_input(key_prefix: str, default_value: dict[str, Any]) -> dict[str, Any]:
    """Input for Synthesis (S) axis - similarity and source weights."""
    similarity_threshold = st.slider(
        "Similarity Threshold",
        min_value=0.0,
        max_value=1.0,
        value=default_value.get("similarity_threshold", 0.85),
        step=0.05,
        key=f"{key_prefix}_similarity",
    )

    st.caption("Source Weights (JSON)")
    source_weights_str = st.text_input(
        "Source Weights",
        value=json.dumps(default_value.get("source_weights", {})),
        key=f"{key_prefix}_weights",
        placeholder='{"reddit": 1.5, "official": 1.0}',
        label_visibility="collapsed",
    )

    try:
        source_weights = json.loads(source_weights_str) if source_weights_str.strip() else {}
    except json.JSONDecodeError:
        st.warning("⚠️ Invalid JSON for source weights")
        source_weights = {}

    return {"similarity_threshold": similarity_threshold, "source_weights": source_weights}


def _reranking_axis_input(key_prefix: str, default_value: dict[str, Any]) -> dict[str, Any]:
    """Input for Reranking (R) axis."""
    options = [
        None,
        "cohere/rerank-english-v3.0",
        "cohere/rerank-multilingual-v3.0",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ]
    display_options = ["None (disabled)"] + [o for o in options if o]
    default_val = default_value.get("reranker_model")

    default_idx = 0
    if default_val and default_val in options:
        default_idx = options.index(default_val)

    selected = st.selectbox(
        "Reranker Model",
        options=display_options,
        index=default_idx,
        key=f"{key_prefix}_reranker",
    )

    reranker_model = None if selected == "None (disabled)" else selected

    return {"reranker_model": reranker_model}


def _analysis_axis_input(key_prefix: str, default_value: dict[str, Any]) -> dict[str, Any]:
    """Input for Analysis (A) axis - analysis models."""
    analysis_str = st.text_input(
        "Analysis Models (comma-separated)",
        value=", ".join(default_value.get("analysis_models", [])),
        key=f"{key_prefix}_analysis",
        placeholder="sentiment-analysis, topic-extraction",
    )
    analysis_models = [m.strip() for m in analysis_str.split(",") if m.strip()]

    return {"analysis_models": analysis_models}


def _finetuning_axis_input(key_prefix: str, default_value: dict[str, Any]) -> dict[str, Any]:
    """Input for Fine-tuning (F) axis - datasets."""
    datasets_str = st.text_input(
        "Fine-tuning Datasets (comma-separated)",
        value=", ".join(default_value.get("finetune_datasets", [])),
        key=f"{key_prefix}_finetune",
        placeholder="dataset-id-1, dataset-id-2",
    )
    finetune_datasets = [d.strip() for d in datasets_str.split(",") if d.strip()]

    return {"finetune_datasets": finetune_datasets}


def variant_list_manager(
    variants: list[dict[str, Any]],
    axis: AxisCode,
    template: AgentTemplate | None = None,
) -> list[dict[str, Any]]:
    """
    Manage the list of variants with add/remove functionality.

    Args:
        variants: Current list of variant dicts with 'name', 'axis_value', 'is_control'
        axis: Which axis is being varied
        template: Base template for default values

    Returns:
        Updated list of variants
    """
    st.markdown("### 🔀 Variants")
    st.caption("Define the variants to test. Control uses the base template unchanged.")

    # Initialize with control if empty
    if not variants:
        control_value = get_template_value_for_axis(template, axis) if template else {}
        variants = [
            {
                "name": "Control",
                "axis_value": control_value,
                "is_control": True,
            }
        ]

    # Store variants in session for management
    session_key = "experiment_variants"
    if session_key not in st.session_state:
        st.session_state[session_key] = variants

    current_variants = st.session_state[session_key]

    # Display each variant
    updated_variants = []
    for i, variant in enumerate(current_variants):
        is_control = variant.get("is_control", False)
        with st.expander(
            f"{'🔒 ' if is_control else '🔀 '}{variant.get('name', f'Variant {i}')}",
            expanded=True,
        ):
            col1, col2 = st.columns([3, 1])
            with col1:
                name = st.text_input(
                    "Variant Name",
                    value=variant.get("name", ""),
                    key=f"variant_name_{i}",
                    disabled=is_control,
                )
            with col2:
                if not is_control and st.button("🗑️ Remove", key=f"remove_variant_{i}"):
                    st.session_state[session_key] = [
                        v for j, v in enumerate(current_variants) if j != i
                    ]
                    st.rerun()

            # Axis-specific input
            axis_value = axis_value_input(
                axis=axis,
                variant_index=i,
                is_control=is_control,
                default_value=variant.get("axis_value", {}),
                template=template,
            )

            updated_variants.append(
                {
                    "name": name,
                    "axis_value": axis_value,
                    "is_control": is_control,
                }
            )

    # Add variant button
    if st.button("➕ Add Variant", type="secondary"):
        new_variant = {
            "name": f"Variant {len(current_variants)}",
            "axis_value": {},
            "is_control": False,
        }
        st.session_state[session_key] = current_variants + [new_variant]
        st.rerun()

    # Update session state with any edits
    st.session_state[session_key] = updated_variants

    return updated_variants


def clear_variant_session_state() -> None:
    """Clear variant session state when creating a new experiment."""
    if "experiment_variants" in st.session_state:
        del st.session_state["experiment_variants"]
