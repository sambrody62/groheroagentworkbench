"""Progress indicator component for the wizard steps."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import streamlit as st

if TYPE_CHECKING:
    from app.utils.wizard_state import WizardStep

# =============================================================================
# Step Configuration
# =============================================================================

STEP_CONFIG = {
    "welcome": {"icon": "👋", "label": "Welcome"},
    "research_goals": {"icon": "🎯", "label": "Goals"},
    "audience": {"icon": "👥", "label": "Audience"},
    "tools": {"icon": "🔧", "label": "Tools"},
    "model": {"icon": "🤖", "label": "Model"},
    "synthesis": {"icon": "🔗", "label": "Synthesis"},
    "review": {"icon": "📋", "label": "Review"},
    "complete": {"icon": "✅", "label": "Complete"},
}

# Steps to display in progress (excluding welcome and complete)
PROGRESS_STEPS = [
    "research_goals",
    "audience",
    "tools",
    "model",
    "synthesis",
    "review",
]


# =============================================================================
# Progress Bar
# =============================================================================

def render_progress(
    current_step: WizardStep,
    show_labels: bool = True,
    compact: bool = False,
) -> None:
    """
    Render a horizontal progress indicator showing wizard steps.

    Args:
        current_step: Current step in the wizard
        show_labels: Whether to show step labels
        compact: Use compact layout (no labels, smaller icons)
    """
    current_step_value = current_step.value

    # Handle welcome and complete specially
    if current_step_value == "welcome":
        st.info("👋 Welcome! Let's create your research agent.")
        return

    if current_step_value == "complete":
        st.success("✅ All done! Your template is ready to create.")
        return

    # Find current step index
    try:
        current_idx = PROGRESS_STEPS.index(current_step_value)
    except ValueError:
        current_idx = 0

    # Render progress bar
    progress = (current_idx + 1) / len(PROGRESS_STEPS)
    st.progress(progress)

    if compact:
        _render_compact_steps(current_idx)
    else:
        _render_full_steps(current_idx, show_labels)


def _render_full_steps(current_idx: int, show_labels: bool) -> None:
    """Render full-width step indicators."""
    cols = st.columns(len(PROGRESS_STEPS))

    for i, step in enumerate(PROGRESS_STEPS):
        config = STEP_CONFIG[step]

        with cols[i]:
            # Determine state icon
            if i < current_idx:
                state_icon = "✅"
            elif i == current_idx:
                state_icon = "🔵"
            else:
                state_icon = "⬜"

            # Build display
            if show_labels:
                st.markdown(
                    f"<div style='text-align: center'>"
                    f"<span style='font-size: 1.2em'>{config['icon']}</span><br/>"
                    f"<small>{config['label']}</small><br/>"
                    f"{state_icon}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div style='text-align: center'>"
                    f"{config['icon']} {state_icon}"
                    f"</div>",
                    unsafe_allow_html=True,
                )


def _render_compact_steps(current_idx: int) -> None:
    """Render compact step indicators."""
    steps_display = []

    for i, step in enumerate(PROGRESS_STEPS):
        config = STEP_CONFIG[step]

        if i < current_idx:
            steps_display.append("✅")
        elif i == current_idx:
            steps_display.append(f"🔵 {config['label']}")
        else:
            steps_display.append("⬜")

    st.markdown(" → ".join(steps_display))


# =============================================================================
# Step Info
# =============================================================================

def render_step_header(current_step: WizardStep) -> None:
    """
    Render a header showing the current step with icon and description.

    Args:
        current_step: Current wizard step
    """
    step_value = current_step.value
    config = STEP_CONFIG.get(step_value, {"icon": "📝", "label": step_value})

    step_descriptions = {
        "welcome": "Let's set up your research agent together!",
        "research_goals": "Tell me about your research objectives",
        "audience": "Who is this research for?",
        "tools": "Select the data sources to use",
        "model": "Choose the AI model to power your agent",
        "synthesis": "Configure how findings are synthesized",
        "review": "Review and finalize your configuration",
        "complete": "Your template is ready!",
    }

    description = step_descriptions.get(step_value, "")

    st.markdown(f"## {config['icon']} {config['label']}")
    if description:
        st.caption(description)


def render_step_navigation(
    current_step: WizardStep,
    on_back: Callable[[], Any] | None = None,
    on_skip: Callable[[], Any] | None = None,
    can_go_back: bool = True,
    can_skip: bool = False,
) -> None:
    """
    Render navigation buttons for manual step control.

    Args:
        current_step: Current step
        on_back: Callback for back button
        on_skip: Callback for skip button
        can_go_back: Whether back button should be enabled
        can_skip: Whether skip button should be shown
    """
    step_value = current_step.value

    # Don't show navigation on welcome or complete
    if step_value in ("welcome", "complete"):
        return

    cols = st.columns([1, 1, 1])

    with cols[0]:
        if (
            can_go_back
            and step_value != PROGRESS_STEPS[0]
            and st.button("← Back", key="wizard_nav_back")
            and on_back
        ):
            on_back()

    with cols[2]:
        if can_skip and st.button("Skip →", key="wizard_nav_skip") and on_skip:
            on_skip()


# =============================================================================
# Breadcrumb Style
# =============================================================================

def render_breadcrumb(current_step: WizardStep) -> None:
    """
    Render a breadcrumb-style progress indicator.

    Shows: Welcome > Goals > Audience > ... > [Current]

    Args:
        current_step: Current wizard step
    """
    step_value = current_step.value

    # Build breadcrumb parts
    parts = []

    for step in PROGRESS_STEPS:
        config = STEP_CONFIG[step]

        if step == step_value:
            # Current step - bold
            parts.append(f"**{config['label']}**")
            break
        else:
            # Past step - link style
            parts.append(config["label"])

    breadcrumb = " › ".join(parts)
    st.markdown(f"🏠 {breadcrumb}")


# =============================================================================
# Stepper Style (Vertical)
# =============================================================================

def render_vertical_stepper(current_step: WizardStep) -> None:
    """
    Render a vertical stepper showing all steps.

    Useful for sidebar display.

    Args:
        current_step: Current wizard step
    """
    step_value = current_step.value

    try:
        current_idx = PROGRESS_STEPS.index(step_value)
    except ValueError:
        current_idx = -1 if step_value == "welcome" else len(PROGRESS_STEPS)

    for i, step in enumerate(PROGRESS_STEPS):
        config = STEP_CONFIG[step]

        if i < current_idx:
            icon = "✅"
            style = "color: green"
        elif i == current_idx:
            icon = "🔵"
            style = "font-weight: bold"
        else:
            icon = "⬜"
            style = "color: gray"

        # Tree-style connector
        connector = "├─" if i < len(PROGRESS_STEPS) - 1 else "└─"

        st.markdown(
            f"<div style='{style}'>{connector} {icon} {config['label']}</div>",
            unsafe_allow_html=True,
        )
