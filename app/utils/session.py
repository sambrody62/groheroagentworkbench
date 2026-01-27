"""Session state management for Streamlit application."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID

import streamlit as st

if TYPE_CHECKING:
    from app.utils.wizard_state import WizardState


class SessionManager:
    """
    Centralized session state management.

    Provides type-safe access to session state variables.
    """

    # Define all session keys with defaults
    _DEFAULTS: dict[str, Any] = {
        # Navigation
        "current_page": "home",
        "last_page": None,
        # Template editor
        "selected_template_id": None,
        "template_draft": {},
        "template_dirty": False,
        # Run execution
        "current_run_id": None,
        "run_query_draft": "",
        "run_test_mode": False,
        # Results viewer
        "selected_run_ids": [],
        "results_filter_template": None,
        "results_filter_status": None,
        "results_filter_date_range": None,
        # Comparison
        "comparison_run_ids": [],
        "comparison_axis_weights": {},
        # UI state
        "sidebar_expanded": True,
        "dark_mode": False,
        # Cache
        "templates_cache": None,
        "templates_cache_time": None,
        "runs_cache": None,
        "runs_cache_time": None,
        # Wizard state (AI chat questionnaire)
        "wizard_state": None,
        "wizard_waiting_for_ai": False,
        "wizard_create_pending": False,
    }

    @classmethod
    def init(cls) -> None:
        """Initialize session state with defaults."""
        for key, default in cls._DEFAULTS.items():
            if key not in st.session_state:
                st.session_state[key] = default

    @classmethod
    def get(cls, key: str) -> Any:
        """Get session state value."""
        cls.init()
        return st.session_state.get(key, cls._DEFAULTS.get(key))

    @classmethod
    def set(cls, key: str, value: Any) -> None:
        """Set session state value."""
        cls.init()
        st.session_state[key] = value

    @classmethod
    def update(cls, **kwargs: Any) -> None:
        """Update multiple session state values."""
        cls.init()
        for key, value in kwargs.items():
            st.session_state[key] = value

    # Type-safe accessors

    @classmethod
    def get_selected_template_id(cls) -> UUID | None:
        """Get the selected template ID."""
        val = cls.get("selected_template_id")
        if val is None:
            return None
        return UUID(val) if isinstance(val, str) else val

    @classmethod
    def set_selected_template_id(cls, template_id: UUID | None) -> None:
        """Set the selected template ID."""
        cls.set("selected_template_id", str(template_id) if template_id else None)

    @classmethod
    def get_current_run_id(cls) -> UUID | None:
        """Get the current run ID."""
        val = cls.get("current_run_id")
        if val is None:
            return None
        return UUID(val) if isinstance(val, str) else val

    @classmethod
    def set_current_run_id(cls, run_id: UUID | None) -> None:
        """Set the current run ID."""
        cls.set("current_run_id", str(run_id) if run_id else None)

    @classmethod
    def get_comparison_run_ids(cls) -> list[UUID]:
        """Get the comparison run IDs."""
        vals = cls.get("comparison_run_ids") or []
        return [UUID(v) if isinstance(v, str) else v for v in vals]

    @classmethod
    def add_comparison_run(cls, run_id: UUID) -> None:
        """Add a run to the comparison list."""
        current = cls.get_comparison_run_ids()
        if run_id not in current:
            current.append(run_id)
            cls.set("comparison_run_ids", [str(r) for r in current])

    @classmethod
    def remove_comparison_run(cls, run_id: UUID) -> None:
        """Remove a run from the comparison list."""
        current = cls.get_comparison_run_ids()
        if run_id in current:
            current.remove(run_id)
            cls.set("comparison_run_ids", [str(r) for r in current])

    @classmethod
    def clear_comparison(cls) -> None:
        """Clear the comparison run list."""
        cls.set("comparison_run_ids", [])

    # Wizard state accessors

    @classmethod
    def get_wizard_state(cls) -> WizardState | None:
        """Get the current wizard state."""
        state = cls.get("wizard_state")
        if state is None:
            return None
        # Runtime check since session state returns Any
        from app.utils.wizard_state import WizardState

        if isinstance(state, WizardState):
            return state
        return None

    @classmethod
    def set_wizard_state(cls, state: WizardState | None) -> None:
        """Set the wizard state."""
        cls.set("wizard_state", state)

    @classmethod
    def reset_wizard_state(cls) -> None:
        """Reset wizard to initial state."""
        cls.set("wizard_state", None)
        cls.set("wizard_waiting_for_ai", False)
        cls.set("wizard_create_pending", False)

    @classmethod
    def is_wizard_waiting_for_ai(cls) -> bool:
        """Check if wizard is waiting for AI response."""
        return bool(cls.get("wizard_waiting_for_ai"))

    @classmethod
    def set_wizard_waiting_for_ai(cls, waiting: bool) -> None:
        """Set wizard AI waiting state."""
        cls.set("wizard_waiting_for_ai", waiting)

    @classmethod
    def is_wizard_create_pending(cls) -> bool:
        """Check if wizard has a pending template creation."""
        return bool(cls.get("wizard_create_pending"))

    @classmethod
    def set_wizard_create_pending(cls, pending: bool) -> None:
        """Set wizard create pending state."""
        cls.set("wizard_create_pending", pending)


# Convenience functions
def init_session() -> None:
    """Initialize session state."""
    SessionManager.init()


def get_session(key: str) -> Any:
    """Get a session state value."""
    return SessionManager.get(key)


def set_session(key: str, value: Any) -> None:
    """Set a session state value."""
    SessionManager.set(key, value)
