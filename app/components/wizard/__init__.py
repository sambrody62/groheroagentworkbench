"""Wizard UI components for AI-assisted agent template creation."""

from __future__ import annotations

from .chat_interface import (
    inject_auto_scroll_script,
    inject_focus_input_script,
    render_api_error,
    render_chat_history,
    render_chat_history_accessible,
    render_chat_input,
    render_error_message,
    render_loading_state,
    render_quick_actions,
    render_quick_actions_accessible,
    render_skeleton_message,
)
from .config_preview import (
    render_axis_progress,
    render_config_preview,
)
from .progress_indicator import (
    render_progress,
)

__all__ = [
    # Chat interface
    "render_chat_history",
    "render_chat_history_accessible",
    "render_chat_input",
    "render_quick_actions",
    "render_quick_actions_accessible",
    # Loading states
    "render_skeleton_message",
    "render_loading_state",
    # Error handling
    "render_error_message",
    "render_api_error",
    # Auto-scroll & focus
    "inject_auto_scroll_script",
    "inject_focus_input_script",
    # Config preview
    "render_config_preview",
    "render_axis_progress",
    # Progress indicator
    "render_progress",
]
