"""Config preview components for the wizard."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import streamlit as st

if TYPE_CHECKING:
    from app.utils.wizard_state import WizardConfig

# =============================================================================
# Axis Configuration
# =============================================================================

AXIS_CONFIG: dict[str, dict[str, Any]] = {
    "P": {
        "name": "Prompts",
        "icon": "📝",
        "field": "instruction_prompt",
        "display_field": "instruction_prompt",
    },
    "C": {
        "name": "Context",
        "icon": "🎯",
        "field": "target_persona",
        "display_field": "target_persona",
    },
    "T": {
        "name": "Tools",
        "icon": "🔧",
        "field": "enabled_tools",
        "display_field": "enabled_tools",
    },
    "M": {
        "name": "Model",
        "icon": "🤖",
        "fields": ["llm_provider", "llm_model"],
        "display_field": "llm_model",
    },
    "E": {
        "name": "Embeddings",
        "icon": "📊",
        "field": "embedding_model",
        "display_field": "embedding_model",
    },
    "S": {
        "name": "Synthesis",
        "icon": "🔗",
        "field": "similarity_threshold",
        "display_field": "similarity_threshold",
    },
    "R": {
        "name": "Reranking",
        "icon": "🔄",
        "field": "reranker_model",
        "display_field": "reranker_model",
    },
    "A": {
        "name": "Analysis",
        "icon": "🧠",
        "field": "analysis_models",
        "display_field": "analysis_models",
    },
    "F": {
        "name": "Fine-tuning",
        "icon": "🎓",
        "field": "finetune_datasets",
        "display_field": "finetune_datasets",
    },
}


# =============================================================================
# Config Preview
# =============================================================================

def render_config_preview(
    config: WizardConfig,
    show_empty: bool = True,
    compact: bool = False,
) -> None:
    """
    Render a preview of the accumulated configuration.

    Shows all configuration fields with their current values,
    highlighting what has been set vs what's still empty.

    Args:
        config: Current wizard configuration
        show_empty: Whether to show empty/unset fields
        compact: Use compact layout
    """
    st.markdown("### 📋 Configuration Preview")

    config_dict = config.model_dump()

    # Group fields by category
    categories = {
        "Basic Info": ["name", "description"],
        "Research": ["instruction_prompt", "target_persona"],
        "Tools": ["enabled_tools", "negative_constraints"],
        "Model": ["llm_provider", "llm_model", "embedding_model"],
        "Synthesis": ["similarity_threshold", "source_weights"],
        "Execution": ["max_iterations", "cross_run_context"],
    }

    for category, fields in categories.items():
        # Check if any fields in this category have values
        has_values = any(
            _has_value(config_dict.get(f))
            for f in fields
        )

        if not has_values and not show_empty:
            continue

        if compact:
            _render_category_compact(category, fields, config_dict, show_empty)
        else:
            _render_category_expanded(category, fields, config_dict, show_empty)


def _has_value(value: object) -> bool:
    """Check if a value is set (not None, empty string, or empty list)."""
    if value is None:
        return False
    if isinstance(value, str) and not value.strip():
        return False
    if isinstance(value, list) and len(value) == 0:
        return False
    return not (isinstance(value, dict) and len(value) == 0)


def _render_category_compact(
    category: str,
    fields: list[str],
    config_dict: dict[str, Any],
    show_empty: bool,
) -> None:
    """Render a category in compact mode."""
    st.markdown(f"**{category}**")

    for field in fields:
        value = config_dict.get(field)
        if not _has_value(value) and not show_empty:
            continue

        display_value = _format_value(value)
        icon = "✅" if _has_value(value) else "⬜"

        st.caption(f"{icon} {_humanize_field(field)}: {display_value}")


def _render_category_expanded(
    category: str,
    fields: list[str],
    config_dict: dict[str, Any],
    show_empty: bool,
) -> None:
    """Render a category in expanded mode."""
    with st.expander(category, expanded=True):
        for field in fields:
            value = config_dict.get(field)
            if not _has_value(value) and not show_empty:
                continue

            display_value = _format_value(value)
            icon = "✅" if _has_value(value) else "⬜"

            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown(f"{icon} **{_humanize_field(field)}**")
            with col2:
                if isinstance(value, str) and len(value) > 50:
                    st.text_area(
                        label=field,
                        value=display_value,
                        height=100,
                        disabled=True,
                        label_visibility="collapsed",
                    )
                else:
                    st.markdown(display_value)


def _format_value(value: object) -> str:
    """Format a config value for display."""
    if value is None:
        return "_Not set_"
    if isinstance(value, list):
        if len(value) == 0:
            return "_None selected_"
        return ", ".join(str(v) for v in value)
    if isinstance(value, dict):
        if len(value) == 0:
            return "_Default_"
        return ", ".join(f"{k}: {v}" for k, v in value.items())
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, str) and not value.strip():
        return "_Not set_"
    return str(value)


def _humanize_field(field: str) -> str:
    """Convert field name to human-readable format."""
    humanized = {
        "instruction_prompt": "Instruction Prompt",
        "target_persona": "Target Persona",
        "enabled_tools": "Enabled Tools",
        "negative_constraints": "Negative Constraints",
        "llm_provider": "LLM Provider",
        "llm_model": "LLM Model",
        "embedding_model": "Embedding Model",
        "similarity_threshold": "Similarity Threshold",
        "source_weights": "Source Weights",
        "max_iterations": "Max Iterations",
        "cross_run_context": "Cross-Run Context",
        "reranker_model": "Reranker Model",
        "analysis_models": "Analysis Models",
        "finetune_datasets": "Fine-tune Datasets",
    }
    return humanized.get(field, field.replace("_", " ").title())


# =============================================================================
# Axis Progress
# =============================================================================

def render_axis_progress(config: WizardConfig) -> None:
    """
    Render a visual progress indicator for the 7-Axis GAQF framework.

    Shows which axes have been configured with icons and status.

    Args:
        config: Current wizard configuration
    """
    st.markdown("### 🎯 10-Axis Progress")

    config_dict = config.model_dump()

    # Check each axis status
    axis_status = {}
    for axis, info in AXIS_CONFIG.items():
        if "fields" in info:
            # Multiple fields (like Model)
            has_value = all(
                _has_value(config_dict.get(f))
                for f in info["fields"]
            )
        else:
            has_value = _has_value(config_dict.get(info["field"]))

        axis_status[axis] = has_value

    # Render progress bar
    completed = sum(1 for s in axis_status.values() if s)
    total = len(AXIS_CONFIG)
    progress = completed / total

    st.progress(progress, text=f"{completed}/{total} axes configured")

    # Render axis indicators in a row
    cols = st.columns(len(AXIS_CONFIG))
    for i, (axis, info) in enumerate(AXIS_CONFIG.items()):
        with cols[i]:
            is_set = axis_status[axis]
            status_icon = "✅" if is_set else "⬜"
            st.markdown(
                f"<div style='text-align: center'>"
                f"<span style='font-size: 1.5em'>{info['icon']}</span><br/>"
                f"<strong>{axis}</strong><br/>"
                f"{status_icon}"
                f"</div>",
                unsafe_allow_html=True,
            )


def render_axis_detail(
    axis: str,
    config: WizardConfig,
) -> None:
    """
    Render detailed view for a specific axis.

    Args:
        axis: Axis letter (P, C, T, R, E, S, M)
        config: Current wizard configuration
    """
    if axis not in AXIS_CONFIG:
        st.warning(f"Unknown axis: {axis}")
        return

    info = AXIS_CONFIG[axis]
    config_dict = config.model_dump()

    st.markdown(f"### {info['icon']} Axis {axis}: {info['name']}")

    if "fields" in info:
        for field in info["fields"]:
            value = config_dict.get(field)
            st.markdown(f"**{_humanize_field(field)}:** {_format_value(value)}")
    else:
        field = info["field"]
        value = config_dict.get(field)
        st.markdown(f"**{_humanize_field(field)}:** {_format_value(value)}")


# =============================================================================
# Summary Card
# =============================================================================

def render_config_summary_card(config: WizardConfig) -> None:
    """
    Render a compact summary card of the configuration.

    Useful for sidebar display or final review.

    Args:
        config: Current wizard configuration
    """
    st.markdown("### 📝 Summary")

    # Name and description
    if config.name:
        st.markdown(f"**Name:** {config.name}")
    if config.description:
        st.caption(config.description)

    # Key settings in metrics
    col1, col2 = st.columns(2)

    with col1:
        tool_count = len(config.enabled_tools)
        st.metric("Tools", tool_count)

    with col2:
        model_display = config.llm_model or "Not set"
        st.metric("Model", model_display)

    # Completeness check
    if config.is_complete():
        st.success("✅ Ready to create!")
    else:
        missing = []
        if not config.name:
            missing.append("name")
        if not config.instruction_prompt:
            missing.append("instruction prompt")
        st.warning(f"Missing: {', '.join(missing)}")
