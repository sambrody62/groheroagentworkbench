"""Progress polling utilities for run monitoring."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from uuid import UUID

import streamlit as st

from .runner import get_run_status_sync

if TYPE_CHECKING:
    pass


def poll_run_status(
    run_id: UUID,
    on_update: Callable[[dict[str, Any]], None],
    interval_seconds: float = 2.0,
    timeout_seconds: float = 300.0,
) -> dict[str, Any]:
    """
    Poll run status until completion or timeout.

    Args:
        run_id: ID of the run to poll
        on_update: Callback function for status updates
        interval_seconds: Polling interval
        timeout_seconds: Maximum time to wait

    Returns:
        Final status dict
    """
    elapsed = 0.0
    terminal_statuses = {"completed", "failed", "partial"}

    while elapsed < timeout_seconds:
        status = get_run_status_sync(run_id)
        on_update(status)

        if status["run"].status in terminal_statuses:
            return status

        time.sleep(interval_seconds)
        elapsed += interval_seconds

    raise TimeoutError(f"Run {run_id} did not complete within {timeout_seconds}s")


def streamlit_poll_widget(run_id: UUID, placeholder: st.delta_generator.DeltaGenerator) -> None:
    """
    Streamlit widget for run polling with auto-refresh.

    Uses st.empty() placeholder for updates.
    """
    from app.components.run_progress import (
        error_log,
        phase_progress,
        run_summary,
        tool_timeline,
    )

    terminal_statuses = {"completed", "failed", "partial"}

    while True:
        status = get_run_status_sync(run_id)

        with placeholder.container():
            run_summary(status["run"])
            phase_progress(status["current_phase"])
            tool_timeline(status["executions"])
            error_log(status["run"].error_log)

        if status["run"].status in terminal_statuses:
            break

        time.sleep(2)
