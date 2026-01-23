"""Template editor components for the Build page."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from uuid import UUID

import streamlit as st

from research_agents.tools import ToolRegistry, discover_tools

if TYPE_CHECKING:
    from research_agents.db.models import AgentTemplate


def template_selector(templates: list[AgentTemplate]) -> UUID | None:
    """Dropdown to select existing template or create new."""
    options: dict[str, UUID | None] = {"➕ New Template": None}
    options.update({t.name: t.id for t in templates})

    selected_name = st.selectbox(
        "Select Template",
        options=list(options.keys()),
        index=0,
    )
    return options[selected_name] if selected_name else None


def prompt_tab(template: AgentTemplate | None) -> dict[str, Any]:
    """Prompt configuration tab (Axis P)."""
    st.markdown("### 📝 Instruction Prompt")
    st.caption("Define the research instructions for the agent.")

    instruction_prompt = st.text_area(
        "Instruction Prompt",
        value=template.instruction_prompt if template else "",
        height=200,
        placeholder="You are a research agent. Given the query, extract key insights about...",
    )

    st.markdown("### 🚫 Negative Constraints")
    st.caption("Patterns or topics to exclude from results.")

    # Tag-style input for constraints
    constraints_str = st.text_input(
        "Constraints (comma-separated)",
        value=", ".join(template.negative_constraints) if template else "",
        placeholder="press releases, marketing content, opinion pieces",
    )
    negative_constraints = [c.strip() for c in constraints_str.split(",") if c.strip()]

    return {
        "instruction_prompt": instruction_prompt,
        "negative_constraints": negative_constraints,
    }


def persona_tab(template: AgentTemplate | None) -> dict[str, Any]:
    """Persona/Context configuration tab (Axis C)."""
    st.markdown("### 👤 Target Persona")
    st.caption("Define the target audience and domain context.")

    # Preset buttons
    st.markdown("**Quick Presets:**")
    col1, col2, col3 = st.columns(3)

    presets = {
        "Product Manager": json.dumps(
            {
                "role": "Product Manager",
                "industry": "SaaS",
                "interests": ["competitive intelligence", "user feedback", "market trends"],
            },
            indent=2,
        ),
        "Developer": json.dumps(
            {
                "role": "Software Developer",
                "industry": "Technology",
                "interests": ["technical comparisons", "API features", "performance benchmarks"],
            },
            indent=2,
        ),
        "Executive": json.dumps(
            {
                "role": "C-Level Executive",
                "industry": "Enterprise",
                "interests": ["market positioning", "strategic insights", "ROI analysis"],
            },
            indent=2,
        ),
    }

    current_persona = template.target_persona if template else ""

    with col1:
        if st.button("Product Manager", use_container_width=True):
            st.session_state["persona_preset"] = presets["Product Manager"]
    with col2:
        if st.button("Developer", use_container_width=True):
            st.session_state["persona_preset"] = presets["Developer"]
    with col3:
        if st.button("Executive", use_container_width=True):
            st.session_state["persona_preset"] = presets["Executive"]

    # Use preset if just clicked
    if "persona_preset" in st.session_state:
        current_persona = st.session_state.pop("persona_preset")

    st.markdown("**Persona Configuration (JSON):**")
    target_persona = st.text_area(
        "Target Persona",
        value=current_persona,
        height=150,
        placeholder='{"role": "...", "industry": "...", "interests": [...]}',
        label_visibility="collapsed",
    )

    # Validate JSON if provided
    if target_persona.strip():
        try:
            json.loads(target_persona)
        except json.JSONDecodeError:
            st.warning("⚠️ Invalid JSON format")

    return {"target_persona": target_persona if target_persona.strip() else None}


def tools_tab(template: AgentTemplate | None) -> dict[str, Any]:
    """Tools configuration tab (Axis T)."""
    # Discover and load tools
    discover_tools()
    registry = ToolRegistry.get_instance()
    available_tools = registry.list_all_metadata()

    st.markdown("### 🔧 Enabled Tools")

    # Tool selection
    tool_names = [t["name"] for t in available_tools]
    enabled = template.enabled_tools if template else []

    enabled_tools = st.multiselect(
        "Select tools to enable",
        options=tool_names,
        default=[t for t in enabled if t in tool_names],
    )

    # Display tool cards
    if available_tools:
        st.markdown("### 📋 Tool Details")
        for tool in available_tools:
            is_enabled = tool["name"] in enabled_tools
            with st.expander(
                f"{'✅' if is_enabled else '⬜'} **{tool['name']}**",
                expanded=is_enabled,
            ):
                st.markdown(tool.get("description", "No description available."))
                if tool.get("requires_api_key"):
                    st.info("🔑 Requires API key configuration")
                if tool.get("parameters_schema"):
                    st.markdown("**Parameters:**")
                    st.json(tool["parameters_schema"])
    else:
        st.info("No tools registered. Run tool discovery to populate the registry.")

    return {"enabled_tools": enabled_tools}


def model_tab(template: AgentTemplate | None) -> dict[str, Any]:
    """Model configuration tab (Axis M + E)."""
    st.markdown("### 🤖 LLM Configuration")

    col1, col2 = st.columns(2)
    with col1:
        providers = ["openai", "anthropic"]
        default_provider_idx = 0
        if template and template.llm_provider in providers:
            default_provider_idx = providers.index(template.llm_provider)

        llm_provider = st.selectbox(
            "Provider",
            options=providers,
            index=default_provider_idx,
        )

    with col2:
        models = {
            "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"],
            "anthropic": ["claude-sonnet-4-20250514", "claude-3-5-haiku-20241022"],
        }
        provider_models = models.get(llm_provider, [])

        default_model_idx = 0
        if template and template.llm_model in provider_models:
            default_model_idx = provider_models.index(template.llm_model)

        llm_model = st.selectbox(
            "Model",
            options=provider_models,
            index=default_model_idx,
        )

    st.markdown("### 🔢 Embedding Model")
    embedding_options = [
        "openai/text-embedding-3-small",
        "openai/text-embedding-3-large",
        "sentence-transformers/all-MiniLM-L6-v2",
    ]

    default_embedding_idx = 0
    if template and template.embedding_model in embedding_options:
        default_embedding_idx = embedding_options.index(template.embedding_model)

    embedding_model = st.selectbox(
        "Embedding Model",
        options=embedding_options,
        index=default_embedding_idx,
    )

    return {
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "embedding_model": embedding_model,
    }


def synthesis_tab(template: AgentTemplate | None) -> dict[str, Any]:
    """Synthesis configuration tab (Axis S + R)."""
    st.markdown("### 🧩 Clustering Configuration")

    similarity_threshold = st.slider(
        "Similarity Threshold",
        min_value=0.0,
        max_value=1.0,
        value=template.similarity_threshold if template else 0.85,
        step=0.05,
        help="Minimum cosine similarity for clustering findings",
    )

    st.markdown("### ⚖️ Source Weights")
    st.caption("Weight multipliers for different source types (default: 1.0)")

    # Source weight editor
    default_weights = template.source_weights if template else {}
    source_types = ["reddit", "twitter", "g2", "capterra", "news", "official", "github"]

    weights: dict[str, float] = {}
    cols = st.columns(4)
    for i, source in enumerate(source_types):
        with cols[i % 4]:
            weights[source] = st.number_input(
                source,
                min_value=0.0,
                max_value=5.0,
                value=default_weights.get(source, 1.0),
                step=0.1,
                key=f"weight_{source}",
            )

    st.markdown("### 🔄 Cross-Run Context")
    context_options = ["none", "read_only", "full"]
    default_context_idx = 0
    if template and template.cross_run_context in context_options:
        default_context_idx = context_options.index(template.cross_run_context)

    cross_run_context = st.radio(
        "Context Mode",
        options=context_options,
        index=default_context_idx,
        help="""
        - **none**: Each run is independent
        - **read_only**: Access previous findings but don't merge
        - **full**: Merge with previous run's findings
        """,
        horizontal=True,
    )

    st.markdown("### ⚙️ Execution Limits")
    max_iterations = st.number_input(
        "Max Iterations",
        min_value=1,
        max_value=100,
        value=template.max_iterations if template else 10,
        help="Maximum tool execution iterations",
    )

    return {
        "similarity_threshold": similarity_threshold,
        "source_weights": {k: v for k, v in weights.items() if v != 1.0},  # Only non-default
        "cross_run_context": cross_run_context,
        "max_iterations": max_iterations,
    }


def template_name_description(template: AgentTemplate | None) -> dict[str, Any]:
    """Template name and description fields."""
    col1, col2 = st.columns([1, 2])

    with col1:
        name = st.text_input(
            "Template Name",
            value=template.name if template else "",
            placeholder="my-research-template",
        )

    with col2:
        description = st.text_input(
            "Description (optional)",
            value=template.description if template else "",
            placeholder="Brief description of this template's purpose",
        )

    return {"name": name, "description": description if description else None}
