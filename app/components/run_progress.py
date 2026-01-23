"""Run progress display components."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import streamlit as st

if TYPE_CHECKING:
    from research_agents.db.models import AgentRun, ToolExecution


def phase_progress(
    current_phase: Literal[
        "initialize", "tool_execution", "extraction", "synthesis", "complete", "error"
    ],
) -> None:
    """Display pipeline phase progress bar."""
    phases = ["initialize", "tool_execution", "extraction", "synthesis", "complete"]
    phase_labels = {
        "initialize": "Initialize",
        "tool_execution": "Tools",
        "extraction": "Extract",
        "synthesis": "Synthesize",
        "complete": "Complete",
        "error": "Error",
    }
    phase_icons = {
        "complete": "✅",
        "in_progress": "🔄",
        "pending": "⬜",
        "error": "❌",
    }

    current_idx = phases.index(current_phase) if current_phase in phases else -1
    is_error = current_phase == "error"

    cols = st.columns(len(phases))
    for i, phase in enumerate(phases):
        with cols[i]:
            if is_error and i == current_idx:
                icon = phase_icons["error"]
            elif i < current_idx:
                icon = phase_icons["complete"]
            elif i == current_idx:
                icon = phase_icons["in_progress"]
            else:
                icon = phase_icons["pending"]
            st.markdown(f"**{icon} {phase_labels[phase]}**")

    # Progress bar
    if current_idx >= 0:
        progress = (current_idx + 1) / len(phases)
        st.progress(progress)


def tool_timeline(executions: list[ToolExecution]) -> None:
    """Display tool execution timeline."""
    st.markdown("### 🔧 Tool Execution")

    if not executions:
        st.caption("No tool executions yet.")
        return

    for i, exec in enumerate(executions):
        status_icon = {
            "pending": "⏳",
            "running": "🔄",
            "success": "✅",
            "failed": "❌",
            "skipped": "⏭️",
        }.get(exec.status, "❓")

        duration = f"({exec.duration_ms}ms)" if exec.duration_ms else ""
        retry = f"[retry {exec.retry_count}]" if exec.retry_count > 0 else ""

        # Use tree-style prefix
        prefix = "├─" if i < len(executions) - 1 else "└─"

        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"{prefix} **{exec.tool_name}** {status_icon} {duration} {retry}")
            if exec.error_message:
                st.error(f"   └─ {exec.error_message}")
        with col2:
            if exec.output_data:
                result_count = len(exec.output_data.get("results", []))
                if result_count > 0:
                    st.caption(f"{result_count} results")


def error_log(errors: list[dict[str, Any]]) -> None:
    """Display error log."""
    if not errors:
        return

    st.markdown("### ⚠️ Errors")
    for error in errors:
        severity = error.get("severity", "warning")
        message = error.get("message", str(error))
        timestamp = error.get("timestamp", "")
        error_type = error.get("type", "")

        display_msg = f"[{timestamp}] " if timestamp else ""
        if error_type:
            display_msg += f"[{error_type}] "
        display_msg += message

        if severity == "error":
            st.error(display_msg)
        else:
            st.warning(display_msg)


def run_summary(run: AgentRun) -> None:
    """Display run summary metrics."""
    status_colors = {
        "running": "🔄",
        "completed": "✅",
        "partial": "⚠️",
        "failed": "❌",
    }

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        status_icon = status_colors.get(run.status, "❓")
        st.metric("Status", f"{status_icon} {run.status.upper()}")
    with col2:
        duration = "—"
        if run.completed_at and run.started_at:
            delta = (run.completed_at - run.started_at).total_seconds()
            duration = f"{delta:.1f}s"
        elif run.started_at:
            # Still running, show elapsed time
            from datetime import UTC, datetime

            elapsed = (datetime.now(UTC) - run.started_at).total_seconds()
            duration = f"{elapsed:.1f}s..."
        st.metric("Duration", duration)
    with col3:
        st.metric("Tokens", f"{run.total_tokens_used:,}" if run.total_tokens_used else "—")
    with col4:
        error_count = len(run.error_log)
        st.metric("Errors", error_count)


def run_header(run: AgentRun) -> None:
    """Display run header with ID and basic info."""
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(f"**Run ID:** `{run.id}`")
    with col2:
        if run.is_test_mode:
            st.info("🧪 Test Mode")
