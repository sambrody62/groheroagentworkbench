"""Chat interface components for the wizard conversation."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING

import streamlit as st
import streamlit.components.v1 as components

if TYPE_CHECKING:
    from app.utils.wizard_state import ChatMessage, WizardStep

# =============================================================================
# Quick Actions Configuration
# =============================================================================

STEP_QUICK_ACTIONS: dict[str, list[dict[str, str]]] = {
    "welcome": [],  # No quick actions on welcome
    "research_goals": [
        {"label": "📊 Market Research", "value": "I want to do market research and competitive analysis"},
        {"label": "📚 Technical Docs", "value": "I need to research technical documentation and APIs"},
        {"label": "🎓 Academic Research", "value": "I want to find academic papers and scholarly sources"},
    ],
    "audience": [
        {"label": "👔 Business Analyst", "value": "The research is for business analysts evaluating opportunities"},
        {"label": "🔬 Technical Researcher", "value": "The research is for technical teams investigating solutions"},
        {"label": "📈 Market Analyst", "value": "The research is for market analysts tracking trends"},
        {"label": "🎯 General", "value": "Keep it general purpose for various research needs"},
    ],
    "tools": [
        {"label": "🔍 Web Search Only", "value": "Just use web search (Tavily)"},
        {"label": "🔍+📄 Search + Scrape", "value": "Use both web search and page scraping for deeper analysis"},
    ],
    "model": [
        {"label": "⚡ GPT-4o (Fast)", "value": "Use GPT-4o for a good balance of speed and quality"},
        {"label": "🧠 Claude Sonnet", "value": "Use Claude 3.5 Sonnet for nuanced analysis"},
        {"label": "💰 GPT-4o-mini (Budget)", "value": "Use GPT-4o-mini for cost-effective research"},
    ],
    "synthesis": [
        {"label": "✅ Use Defaults", "value": "The default synthesis settings (0.85 threshold) sound good"},
        {"label": "🔒 Stricter (0.9)", "value": "Use stricter duplicate detection (0.9 threshold)"},
        {"label": "🔓 Looser (0.75)", "value": "Use looser duplicate detection (0.75 threshold) to capture more"},
    ],
    "review": [
        {"label": "✨ Create Template", "value": "Looks good! Create the template"},
        {"label": "✏️ Make Changes", "value": "I'd like to make some changes before creating"},
    ],
    "complete": [],
}


# =============================================================================
# Chat History Display
# =============================================================================

def render_chat_history(messages: list[ChatMessage]) -> None:
    """
    Render the chat conversation history.

    Displays messages in a chat-like format with different styling
    for user vs assistant messages.

    Args:
        messages: List of ChatMessage objects to display
    """
    for msg in messages:
        if msg.role == "system":
            # Skip system messages in display
            continue

        with st.chat_message(msg.role):
            st.markdown(msg.content)

            # Show timestamp in subtle text
            timestamp = datetime.fromtimestamp(msg.timestamp)
            st.caption(timestamp.strftime("%I:%M %p"))


def render_chat_history_container(
    messages: list[ChatMessage],
    container_height: int = 400,
) -> None:
    """
    Render chat history in a scrollable container.

    Args:
        messages: List of ChatMessage objects to display
        container_height: Height of the container in pixels
    """
    with st.container(height=container_height):
        render_chat_history(messages)


# =============================================================================
# Chat Input
# =============================================================================

def render_chat_input(
    on_submit: Callable[[str], None],
    placeholder: str = "Type your message...",
    key: str = "wizard_chat_input",
    disabled: bool = False,
) -> str | None:
    """
    Render the chat input field.

    Args:
        on_submit: Callback function when user submits a message
        placeholder: Placeholder text for the input
        key: Streamlit widget key
        disabled: Whether the input is disabled

    Returns:
        The submitted message text, or None if no submission
    """
    user_input: str | None = st.chat_input(
        placeholder=placeholder,
        key=key,
        disabled=disabled,
    )

    if user_input:
        on_submit(user_input)
        return user_input

    return None


def render_text_input(
    placeholder: str = "Type your message...",
    key: str = "wizard_text_input",
    disabled: bool = False,
) -> str:
    """
    Render a text input field (alternative to chat_input).

    Useful when you need more control over the input behavior.

    Args:
        placeholder: Placeholder text
        key: Streamlit widget key
        disabled: Whether input is disabled

    Returns:
        Current value of the text input
    """
    result: str = st.text_input(
        label="Message",
        placeholder=placeholder,
        key=key,
        disabled=disabled,
        label_visibility="collapsed",
    )
    return result


# =============================================================================
# Quick Actions
# =============================================================================

def render_quick_actions(
    current_step: WizardStep,
    on_select: Callable[[str], None],
    disabled: bool = False,
) -> None:
    """
    Render quick action buttons for the current step.

    Quick actions provide one-click responses for common user intents
    at each step of the wizard.

    Args:
        current_step: Current wizard step (determines which actions to show)
        on_select: Callback when a quick action is selected
        disabled: Whether buttons are disabled
    """
    actions = STEP_QUICK_ACTIONS.get(current_step.value, [])

    if not actions:
        return

    st.markdown("##### 💡 Quick Actions")

    # Display actions in columns for better layout
    cols = st.columns(len(actions))

    for i, action in enumerate(actions):
        with cols[i]:
            if st.button(
                action["label"],
                key=f"quick_action_{current_step.value}_{i}",
                disabled=disabled,
                use_container_width=True,
            ):
                on_select(action["value"])


def render_quick_actions_vertical(
    current_step: WizardStep,
    on_select: Callable[[str], None],
    disabled: bool = False,
) -> None:
    """
    Render quick action buttons vertically.

    Alternative layout for narrow containers or when there are many actions.

    Args:
        current_step: Current wizard step
        on_select: Callback when a quick action is selected
        disabled: Whether buttons are disabled
    """
    actions = STEP_QUICK_ACTIONS.get(current_step.value, [])

    if not actions:
        return

    st.markdown("##### 💡 Quick Actions")

    for i, action in enumerate(actions):
        if st.button(
            action["label"],
            key=f"quick_action_v_{current_step.value}_{i}",
            disabled=disabled,
            use_container_width=True,
        ):
            on_select(action["value"])


# =============================================================================
# Typing Indicator & Loading States
# =============================================================================

def render_typing_indicator() -> None:
    """Render a typing indicator while waiting for AI response."""
    with st.chat_message("assistant"):
        st.markdown("_Thinking..._")


def render_loading_spinner(message: str = "Getting response...") -> None:
    """
    Render a loading spinner with message.

    Args:
        message: Loading message to display
    """
    with st.spinner(message):
        st.empty()


def render_skeleton_message() -> None:
    """
    Render a skeleton loading state for a chat message.

    Displays animated placeholder content while AI response is loading.
    """
    with st.chat_message("assistant"):
        # Animated skeleton with CSS
        st.markdown(
            """
            <style>
            @keyframes skeleton-pulse {
                0% { opacity: 0.4; }
                50% { opacity: 0.8; }
                100% { opacity: 0.4; }
            }
            .skeleton-line {
                background: linear-gradient(90deg, #e0e0e0 25%, #f0f0f0 50%, #e0e0e0 75%);
                background-size: 200% 100%;
                animation: skeleton-pulse 1.5s ease-in-out infinite;
                border-radius: 4px;
                margin-bottom: 8px;
            }
            </style>
            <div class="skeleton-line" style="height: 16px; width: 85%;"></div>
            <div class="skeleton-line" style="height: 16px; width: 70%;"></div>
            <div class="skeleton-line" style="height: 16px; width: 60%;"></div>
            """,
            unsafe_allow_html=True,
        )


def render_loading_state(message: str = "Generating response...") -> None:
    """
    Render a complete loading state with skeleton and status message.

    Args:
        message: Status message to display
    """
    st.markdown(
        f"""
        <div style="display: flex; align-items: center; gap: 8px; padding: 8px 0; color: #666;">
            <div class="spinner" style="width: 16px; height: 16px; border: 2px solid #ddd; border-top-color: #3b82f6; border-radius: 50%; animation: spin 1s linear infinite;"></div>
            <span>{message}</span>
        </div>
        <style>
        @keyframes spin {{ to {{ transform: rotate(360deg); }} }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# Error Display
# =============================================================================

def render_error_message(
    error: str,
    on_retry: Callable[[], None] | None = None,
    key: str = "error_retry",
) -> None:
    """
    Render an error message with optional retry button.

    Args:
        error: Error message to display
        on_retry: Optional callback for retry action
        key: Streamlit widget key for retry button
    """
    st.error(f"⚠️ {error}")

    if on_retry is not None:
        col1, col2 = st.columns([3, 1])
        with col2:
            if st.button("🔄 Retry", key=key, use_container_width=True):
                on_retry()


def render_api_error(
    error_type: str,
    details: str | None = None,
    on_retry: Callable[[], None] | None = None,
) -> None:
    """
    Render a formatted API error with context.

    Args:
        error_type: Type of error (e.g., "API Error", "Network Error")
        details: Optional error details
        on_retry: Optional callback for retry action
    """
    with st.chat_message("assistant"):
        st.markdown(
            f"""
            **{error_type}**

            I encountered an issue while generating a response.
            {f'Details: {details}' if details else ''}

            Please try again or rephrase your message.
            """,
        )
        if on_retry is not None and st.button("🔄 Try Again", key="api_error_retry"):
            on_retry()


# =============================================================================
# Auto-Scroll & Focus Management
# =============================================================================

def inject_auto_scroll_script() -> None:
    """
    Inject JavaScript to auto-scroll chat to bottom after new messages.

    Should be called after rendering chat history.
    """
    # Use an HTML component with JavaScript for auto-scroll
    components.html(
        """
        <script>
        // Find the chat container and scroll to bottom
        const scrollContainers = window.parent.document.querySelectorAll('[data-testid="stVerticalBlock"]');
        scrollContainers.forEach(container => {
            if (container.scrollHeight > container.clientHeight) {
                container.scrollTop = container.scrollHeight;
            }
        });
        </script>
        """,
        height=0,
        width=0,
    )


def inject_focus_input_script() -> None:
    """
    Inject JavaScript to focus the chat input after loading.

    Helps with keyboard navigation and accessibility.
    """
    components.html(
        """
        <script>
        // Focus the chat input field
        setTimeout(() => {
            const inputs = window.parent.document.querySelectorAll('input[data-testid="stChatInput"]');
            if (inputs.length > 0) {
                inputs[0].focus();
            }
        }, 100);
        </script>
        """,
        height=0,
        width=0,
    )


# =============================================================================
# Accessibility Enhancements
# =============================================================================

def render_chat_history_accessible(
    messages: list[ChatMessage],
    aria_label: str = "Chat conversation",
) -> None:
    """
    Render chat history with enhanced accessibility attributes.

    Args:
        messages: List of ChatMessage objects to display
        aria_label: ARIA label for the chat region
    """
    # Add ARIA landmark for screen readers
    st.markdown(
        f'<div role="log" aria-label="{aria_label}" aria-live="polite">',
        unsafe_allow_html=True,
    )

    for msg in messages:
        if msg.role == "system":
            continue

        with st.chat_message(msg.role):
            # Add role announcement for screen readers
            role_label = "You" if msg.role == "user" else "AI Assistant"
            st.markdown(
                f'<span class="sr-only">Message from {role_label}:</span>',
                unsafe_allow_html=True,
            )
            st.markdown(msg.content)

            # Show timestamp with accessible format
            timestamp = datetime.fromtimestamp(msg.timestamp)
            st.caption(
                timestamp.strftime("%I:%M %p"),
                help=f"Sent at {timestamp.strftime('%B %d, %Y at %I:%M %p')}",
            )

    st.markdown("</div>", unsafe_allow_html=True)

    # Add screen reader only styles
    st.markdown(
        """
        <style>
        .sr-only {
            position: absolute;
            width: 1px;
            height: 1px;
            padding: 0;
            margin: -1px;
            overflow: hidden;
            clip: rect(0, 0, 0, 0);
            white-space: nowrap;
            border: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_quick_actions_accessible(
    current_step: WizardStep,
    on_select: Callable[[str], None],
    disabled: bool = False,
) -> None:
    """
    Render quick action buttons with enhanced accessibility.

    Args:
        current_step: Current wizard step
        on_select: Callback when a quick action is selected
        disabled: Whether buttons are disabled
    """
    actions = STEP_QUICK_ACTIONS.get(current_step.value, [])

    if not actions:
        return

    # Use fieldset for semantic grouping
    st.markdown(
        """
        <fieldset style="border: none; padding: 0; margin: 0;">
        <legend class="sr-only">Quick action suggestions</legend>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### 💡 Quick Actions")

    # Display actions in columns
    cols = st.columns(len(actions))

    for i, action in enumerate(actions):
        with cols[i]:
            if st.button(
                action["label"],
                key=f"quick_action_a11y_{current_step.value}_{i}",
                disabled=disabled,
                use_container_width=True,
                help=action["value"],  # Show full text on hover
            ):
                on_select(action["value"])

    st.markdown("</fieldset>", unsafe_allow_html=True)
