"""Create Page - AI-assisted wizard for agent template creation."""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Add src and app to path for imports
_project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_project_root / "src"))
sys.path.insert(0, str(_project_root))

import streamlit as st

from app.components.wizard import (
    inject_auto_scroll_script,
    inject_focus_input_script,
    render_axis_progress,
    render_chat_history,
    render_config_preview,
    render_loading_state,
    render_progress,
    render_quick_actions,
    render_skeleton_message,
)
from app.components.wizard.progress_indicator import render_vertical_stepper
from app.services import create_template, get_wizard_assistant
from app.services.ai_assistant import WizardAIError
from app.utils.session import SessionManager
from app.utils.wizard_state import WizardState, WizardStep, create_initial_state
from research_agents.db.models import AgentTemplateCreate

# =============================================================================
# Page Configuration
# =============================================================================

st.set_page_config(
    page_title="Create - Research Agents",
    page_icon="✨",
    layout="wide",
)


# =============================================================================
# Session State Initialization
# =============================================================================

def _get_wizard_state() -> WizardState:
    """Get or initialize the wizard state from session."""
    state = SessionManager.get_wizard_state()
    if state is None:
        state = create_initial_state()
        SessionManager.set_wizard_state(state)
    return state


def _reset_wizard_state() -> None:
    """Reset the wizard to initial state."""
    SessionManager.reset_wizard_state()


# =============================================================================
# Message Handlers
# =============================================================================

def _handle_user_message(message: str, wizard_state: WizardState) -> None:
    """
    Process a user message and get AI response.

    Args:
        message: The user's message text
        wizard_state: Current wizard state
    """
    if not message.strip():
        return

    # Add user message to state
    wizard_state.add_message(
        role="user",
        content=message,
        timestamp=time.time(),
    )

    # Mark that we're waiting for AI response
    SessionManager.set_wizard_waiting_for_ai(True)


def _process_ai_response(wizard_state: WizardState) -> bool:
    """
    Get AI response for the current conversation.

    Args:
        wizard_state: Current wizard state

    Returns:
        True if response was successful, False if error occurred
    """
    try:
        assistant = get_wizard_assistant()

        # Get response from AI
        messages = wizard_state.get_conversation_for_api()
        response_text, config_updates = assistant.get_response(
            messages=messages,
            current_step=wizard_state.current_step,
            config=wizard_state.config,
        )

        # Apply config updates
        if config_updates:
            for key, value in config_updates.items():
                if hasattr(wizard_state.config, key):
                    setattr(wizard_state.config, key, value)

        # Add assistant message to state
        wizard_state.add_message(
            role="assistant",
            content=response_text,
            timestamp=time.time(),
            metadata={"config_updates": config_updates} if config_updates else {},
        )

        # Determine if we should advance the step
        next_step = assistant.determine_next_step(
            current_step=wizard_state.current_step,
            config=wizard_state.config,
        )
        if next_step != wizard_state.current_step:
            wizard_state.current_step = next_step

        # Clear any previous error state
        SessionManager.set("wizard_last_error", None)
        return True

    except WizardAIError as e:
        # Custom error with retry context
        error_msg = e.user_message
        SessionManager.set("wizard_last_error", {
            "message": error_msg,
            "is_retryable": e.is_retryable,
            "retry_count": e.retry_count,
        })
        wizard_state.add_message(
            role="assistant",
            content=f"⚠️ {error_msg}",
            timestamp=time.time(),
            metadata={"error": str(e), "is_retryable": e.is_retryable},
        )
        return False

    except Exception as e:
        # Generic error handling
        error_msg = "I encountered an unexpected error. Please try again."
        SessionManager.set("wizard_last_error", {
            "message": error_msg,
            "is_retryable": True,
            "retry_count": 0,
        })
        wizard_state.add_message(
            role="assistant",
            content=f"⚠️ {error_msg}",
            timestamp=time.time(),
            metadata={"error": str(e)},
        )
        return False

    finally:
        # Clear waiting flag
        SessionManager.set_wizard_waiting_for_ai(False)


def _add_welcome_message(wizard_state: WizardState) -> None:
    """Add the initial welcome message to the conversation."""
    assistant = get_wizard_assistant()
    welcome_text = assistant.generate_welcome_message()

    wizard_state.add_message(
        role="assistant",
        content=welcome_text,
        timestamp=time.time(),
    )

    # Move to research goals step
    wizard_state.current_step = WizardStep.RESEARCH_GOALS


# =============================================================================
# Template Creation
# =============================================================================

def _create_template_from_wizard(wizard_state: WizardState) -> bool:
    """
    Create a template from the wizard configuration.

    Args:
        wizard_state: Current wizard state with accumulated config

    Returns:
        True if template was created successfully
    """
    try:
        assistant = get_wizard_assistant()

        # Generate final config
        final_config = assistant.generate_final_config(
            messages=wizard_state.get_conversation_for_api(),
            current_config=wizard_state.config,
        )

        # Create template
        template_data = AgentTemplateCreate(**final_config)
        result = create_template(template_data)

        # Store template ID and navigate
        SessionManager.set_selected_template_id(result.id)
        wizard_state.current_step = WizardStep.COMPLETE

        st.success(f"Template '{result.name}' created successfully!")
        return True

    except Exception as e:
        st.error(f"Error creating template: {e}")
        return False


# =============================================================================
# Quick Action Handler
# =============================================================================

def _handle_quick_action(action_text: str, wizard_state: WizardState) -> None:
    """
    Handle a quick action button click.

    Args:
        action_text: The text value of the quick action
        wizard_state: Current wizard state
    """
    # Special handling for review step actions
    if wizard_state.current_step == WizardStep.REVIEW and "Create" in action_text:
        SessionManager.set_wizard_create_pending(True)
        return

    # Otherwise treat as user message
    _handle_user_message(action_text, wizard_state)


# =============================================================================
# Main Page Layout
# =============================================================================

def main() -> None:
    """Main page entry point."""
    # Initialize session
    SessionManager.init()
    wizard_state = _get_wizard_state()

    # Check for pending retry
    pending_retry = SessionManager.get("wizard_pending_retry")
    if pending_retry:
        SessionManager.set("wizard_pending_retry", False)
        SessionManager.set_wizard_waiting_for_ai(True)

    # Add welcome message if conversation is empty
    if not wizard_state.messages:
        _add_welcome_message(wizard_state)

    # Process pending AI response with skeleton loading
    is_waiting = SessionManager.is_wizard_waiting_for_ai()
    if is_waiting:
        # Show skeleton loading state while processing
        with st.container():
            render_loading_state("Generating response...")
            render_skeleton_message()

        # Process in the background
        success = _process_ai_response(wizard_state)

        # If success, trigger auto-scroll
        if success:
            inject_auto_scroll_script()

        st.rerun()

    # Handle template creation
    if SessionManager.is_wizard_create_pending():
        SessionManager.set_wizard_create_pending(False)
        with st.spinner("Creating template..."):
            if _create_template_from_wizard(wizard_state):
                time.sleep(0.5)  # Brief pause to show success
                st.switch_page("pages/1_build.py")
        st.rerun()

    # =========================
    # Header
    # =========================
    st.title("Create with AI Assistant")
    st.markdown(
        "I'll help you create a research agent template through a friendly conversation. "
        "Just tell me about your research goals!"
    )

    # Progress indicator
    render_progress(wizard_state.current_step, compact=True)

    st.divider()

    # =========================
    # Two-column Layout
    # =========================
    col_chat, col_preview = st.columns([2, 1])

    # =========================
    # Left Column: Chat Interface
    # =========================
    with col_chat:
        st.markdown("### Chat")

        # Chat history in scrollable container with auto-scroll
        chat_container = st.container(height=450)
        with chat_container:
            render_chat_history(wizard_state.messages)

            # Show retry button if there was an error
            last_error = SessionManager.get("wizard_last_error")
            if last_error and last_error.get("is_retryable"):
                col1, col2, col3 = st.columns([2, 1, 2])
                with col2:
                    if st.button(
                        "🔄 Retry",
                        key="retry_btn",
                        use_container_width=True,
                        help="Try generating a response again",
                    ):
                        SessionManager.set("wizard_pending_retry", True)
                        st.rerun()

        # Auto-scroll to bottom after new messages
        inject_auto_scroll_script()

        # Quick actions for current step
        render_quick_actions(
            current_step=wizard_state.current_step,
            on_select=lambda text: _handle_quick_action(text, wizard_state),
            disabled=is_waiting,
        )

        # Chat input with focus management
        user_input = st.chat_input(
            placeholder="Type your message..." if not is_waiting else "Please wait...",
            disabled=is_waiting,
            key="wizard_chat_input",
        )

        if user_input:
            _handle_user_message(user_input, wizard_state)
            st.rerun()

        # Focus input after page load
        if not is_waiting:
            inject_focus_input_script()

    # =========================
    # Right Column: Config Preview
    # =========================
    with col_preview:
        # Axis progress
        render_axis_progress(wizard_state.config)

        st.divider()

        # Config preview
        render_config_preview(
            config=wizard_state.config,
            show_empty=False,
            compact=True,
        )

        # Completion status
        st.divider()

        if wizard_state.config.is_complete():
            st.success("✅ Ready to create template!")
            if st.button(
                "Create Template",
                type="primary",
                use_container_width=True,
                key="create_template_btn",
            ):
                SessionManager.set_wizard_create_pending(True)
                st.rerun()
        else:
            missing = []
            if not wizard_state.config.name:
                missing.append("name")
            if not wizard_state.config.instruction_prompt:
                missing.append("instruction prompt")
            st.info(f"📝 Still needed: {', '.join(missing)}")

    # =========================
    # Sidebar: Actions & Navigation
    # =========================
    with st.sidebar:
        st.markdown("### Wizard Actions")

        # Step indicator
        st.markdown("##### Progress")
        render_vertical_stepper(wizard_state.current_step)

        st.divider()

        # Action buttons
        if st.button(
            "🔄 Start Over",
            use_container_width=True,
            key="restart_wizard_btn",
            help="Reset the wizard and start fresh",
        ):
            _reset_wizard_state()
            st.rerun()

        if st.button(
            "⏩ Skip to Build Page",
            use_container_width=True,
            key="skip_to_build_btn",
            help="Go directly to the template builder",
        ):
            st.switch_page("pages/1_build.py")

        st.divider()

        # Debug info (collapsed)
        with st.expander("🔧 Debug Info", expanded=False):
            st.markdown(f"**Current Step:** {wizard_state.current_step.display_name}")
            st.markdown(f"**Messages:** {len(wizard_state.messages)}")
            st.markdown(f"**Config Complete:** {wizard_state.config.is_complete()}")

            if wizard_state.config.name:
                st.markdown(f"**Name:** {wizard_state.config.name}")
            if wizard_state.config.llm_model:
                st.markdown(f"**Model:** {wizard_state.config.llm_model}")
            if wizard_state.config.enabled_tools:
                st.markdown(f"**Tools:** {', '.join(wizard_state.config.enabled_tools)}")

            # Show last error if any
            last_error = SessionManager.get("wizard_last_error")
            if last_error:
                st.markdown(f"**Last Error:** {last_error.get('message', 'Unknown')}")


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    main()
else:
    main()
