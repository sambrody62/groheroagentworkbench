"""Run Page - Execute research queries with real-time progress monitoring."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Literal
from uuid import UUID

# Add src and app to path for imports
_project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_project_root / "src"))
sys.path.insert(0, str(_project_root))

import streamlit as st

from app.components.run_progress import (
    error_log,
    phase_progress,
    run_header,
    run_summary,
    tool_timeline,
)
from app.services.database import get_template, list_templates
from app.services.runner import create_run_sync, execute_run_sync, get_run_status_sync
from app.utils.session import SessionManager

st.set_page_config(
    page_title="Run - Research Agents",
    page_icon="▶️",
    layout="wide",
)

st.title("▶️ Execute Research Run")
st.markdown("Run research queries against your configured templates.")

# Load templates
templates = list_templates(active_only=True)

if not templates:
    st.warning("No templates available. Create a template first in the Build page.")
    if st.button("Go to Build Page"):
        st.switch_page("pages/1_build.py")
    st.stop()

# Template selector
template_options = {t.name: t.id for t in templates}
template_names = list(template_options.keys())

# Pre-select template from session state
selected_template_id = SessionManager.get_selected_template_id()
default_idx = 0
if selected_template_id:
    for i, (name, tid) in enumerate(template_options.items()):
        if tid == selected_template_id:
            default_idx = i
            break

col1, col2 = st.columns([3, 1])
with col1:
    selected_name = st.selectbox(
        "Select Template",
        options=template_names,
        index=default_idx,
    )
    template_id = template_options[selected_name]
    template = get_template(template_id)

with col2:
    st.caption("Template Info")
    if template:
        st.caption(f"v{template.version} | {template.llm_model}")

st.divider()

# Query input
st.markdown("### 🔍 Research Query")
query = st.text_area(
    "Enter your research query",
    value=st.session_state.get("run_query_draft", ""),
    height=100,
    placeholder="What are the main pain points users have with competitor X?",
    key="query_input",
)

# Save query to session state
st.session_state["run_query_draft"] = query

# Advanced options
with st.expander("⚙️ Advanced Options", expanded=False):
    col1, col2 = st.columns(2)

    with col1:
        test_mode = st.checkbox(
            "🧪 Test Mode",
            value=st.session_state.get("run_test_mode", False),
            help="Run with golden scenario for testing",
        )

        if test_mode:
            # Placeholder for golden scenario selection
            st.info("Golden scenarios not yet implemented")
            scenario_id = None
        else:
            scenario_id = None

    with col2:
        context_options: list[Literal["none", "read_only", "full"]] = [
            "none",
            "read_only",
            "full",
        ]
        context_override = st.selectbox(
            "Cross-run Context Override",
            options=["(use template default)"] + list(context_options),
            index=0,
            help="Override the template's cross-run context setting",
        )

        parent_run_input = st.text_input(
            "Parent Run ID (optional)",
            placeholder="UUID of parent run for deep-dive",
            help="Link this run as a child of an existing run",
        )
        parent_run_id: UUID | None = None
        if parent_run_input:
            try:
                parent_run_id = UUID(parent_run_input)
            except ValueError:
                st.warning("Invalid UUID format")

st.divider()

# Action buttons
col1, col2, col3 = st.columns([2, 1, 1])

with col1:
    start_btn = st.button(
        "▶️ Start Research Run",
        type="primary",
        use_container_width=True,
        disabled=not query.strip(),
    )

with col2:
    clear_btn = st.button("🗑️ Clear", use_container_width=True)

with col3:
    # View results button (enabled if we have a completed run)
    current_run_id = SessionManager.get_current_run_id()
    results_btn = st.button(
        "📊 View Results",
        use_container_width=True,
        disabled=current_run_id is None,
    )

if clear_btn:
    st.session_state["run_query_draft"] = ""
    st.session_state["current_run_id"] = None
    st.rerun()

if results_btn and current_run_id:
    st.switch_page("pages/3_results.py")

# Handle start run
if start_btn and query.strip() and template_id:
    # Determine context override
    cross_run: Literal["none", "read_only", "full"] | None = None
    if context_override != "(use template default)":
        cross_run = context_override  # type: ignore

    # Create run
    try:
        with st.spinner("Creating run..."):
            run = create_run_sync(
                template_id=template_id,
                input_query=query.strip(),
                is_test_mode=test_mode,
                golden_scenario_id=scenario_id,
                cross_run_context=cross_run,
                parent_run_id=parent_run_id,
            )

        SessionManager.set_current_run_id(run.id)
        st.session_state["active_run"] = True

        # Start execution in background
        def run_in_background(rid: UUID) -> None:
            try:
                execute_run_sync(rid)
            except Exception:
                # Error will be recorded in the run record
                pass

        thread = threading.Thread(target=run_in_background, args=(run.id,))
        thread.start()

        st.success(f"✅ Run started: `{run.id}`")
        st.rerun()

    except Exception as e:
        st.error(f"Failed to create run: {e}")

st.divider()

# Progress section
st.markdown("### 📈 Progress")

current_run_id = SessionManager.get_current_run_id()

if current_run_id:
    # Create placeholder for updates
    progress_placeholder = st.empty()

    # Poll for status
    try:
        status = get_run_status_sync(current_run_id)
        run = status["run"]
        executions = status["executions"]
        current_phase = status["current_phase"]

        with progress_placeholder.container():
            run_header(run)
            st.divider()
            run_summary(run)
            st.divider()
            phase_progress(current_phase)
            st.divider()
            tool_timeline(executions)
            error_log(run.error_log)

        # Auto-refresh if still running
        if run.status == "running":
            st.info("Run in progress... Page will auto-refresh.")
            import time

            time.sleep(2)
            st.rerun()
        elif run.status == "completed":
            st.success("✅ Run completed successfully!")
            st.balloons()
            if st.button("View Results →", type="primary"):
                st.switch_page("pages/3_results.py")
        elif run.status == "failed":
            st.error("❌ Run failed. Check the error log above.")
        elif run.status == "partial":
            st.warning("⚠️ Run completed with partial results.")
            if st.button("View Results →"):
                st.switch_page("pages/3_results.py")

    except Exception as e:
        st.error(f"Error fetching run status: {e}")
else:
    st.caption("No active run. Start a research run above to see progress.")

# Show template details in sidebar
with st.sidebar:
    st.markdown("### 📋 Template Details")
    if template:
        st.markdown(f"**Name:** {template.name}")
        st.markdown(f"**Model:** {template.llm_model}")
        st.markdown(f"**Tools:** {len(template.enabled_tools)}")

        with st.expander("Enabled Tools"):
            for tool in template.enabled_tools:
                st.caption(f"• {tool}")

        with st.expander("Prompt Preview"):
            st.caption(template.instruction_prompt[:200] + "..." if len(template.instruction_prompt) > 200 else template.instruction_prompt)
