"""Compare Page - A/B comparison of runs across the 7-axis framework."""

from __future__ import annotations

import sys
from pathlib import Path
from uuid import UUID

# Add src and app to path for imports
_project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_project_root / "src"))
sys.path.insert(0, str(_project_root))

import streamlit as st

from app.components.axis_radar import axis_score_table, display_axis_radar
from app.components.run_comparison import (
    display_config_diff,
    display_insight_overlap,
    run_metrics_comparison,
    tool_execution_comparison,
)
from app.services.database import (
    get_run,
    get_run_executions,
    get_run_findings,
    get_run_insights,
    get_template,
    list_runs,
)
from app.utils.session import SessionManager

st.set_page_config(
    page_title="Compare - Research Agents",
    page_icon="🔄",
    layout="wide",
)

st.title("🔄 Compare Runs")
st.markdown("A/B comparison of runs across the 7-axis GAQF framework.")

# Get available runs for selection
all_runs = list_runs(limit=100)

if not all_runs:
    st.warning("No runs available for comparison. Execute some runs first.")
    if st.button("Go to Run Page"):
        st.switch_page("pages/2_run.py")
    st.stop()

# Run selector
st.markdown("### Select Runs to Compare")

# Get pre-selected runs from session
comparison_run_ids = SessionManager.get_comparison_run_ids()

# Build run options
run_options: dict[str, UUID] = {}
for run in all_runs:
    label = f"{run.created_at.strftime('%m/%d %H:%M')} - {run.input_query[:40]}..."
    run_options[label] = run.id

# Multi-select for runs
col1, col2 = st.columns([3, 1])

with col1:
    # Find default values
    default_selections = []
    for label, rid in run_options.items():
        if rid in comparison_run_ids:
            default_selections.append(label)

    selected_labels = st.multiselect(
        "Select runs to compare (2-4 recommended)",
        options=list(run_options.keys()),
        default=default_selections,
        max_selections=4,
    )

with col2:
    if st.button("🗑️ Clear Selection"):
        SessionManager.clear_comparison()
        st.rerun()

# Update session state
selected_run_ids = [run_options[label] for label in selected_labels]
SessionManager.set("comparison_run_ids", [str(rid) for rid in selected_run_ids])

if len(selected_run_ids) < 2:
    st.info("Select at least 2 runs to compare.")
    st.stop()

st.divider()

# Load run data
runs_with_templates = []
runs_data = []

for rid in selected_run_ids:
    run = get_run(rid)
    if run:
        template = get_template(run.template_id)
        if template:
            runs_with_templates.append((run, template))
            runs_data.append((f"Run {str(run.id)[:8]}", run, template))

if not runs_with_templates:
    st.error("Could not load run data.")
    st.stop()

# Radar chart visualization
st.markdown("### 📊 7-Axis Radar Comparison")
display_axis_radar(runs_with_templates)

# Axis score table
axis_score_table(runs_with_templates)

st.divider()

# Side-by-side run summary
st.markdown("### 📋 Run Summary")

cols = st.columns(len(runs_data))
for i, (label, run, template) in enumerate(runs_data):
    with cols[i]:
        st.markdown(f"**{label}**")
        st.markdown(f"Template: `{template.name}`")
        st.markdown(f"Query: _{run.input_query[:50]}..._" if len(run.input_query) > 50 else f"Query: _{run.input_query}_")
        st.markdown(f"Model: `{template.llm_model}`")
        st.markdown(f"Tools: {len(template.enabled_tools)}")

        # Get counts
        findings = get_run_findings(run.id)
        insights = get_run_insights(run.id)

        st.markdown(f"**Findings:** {len(findings)}")
        st.markdown(f"**Insights:** {len(insights)}")

        # Duration
        if run.completed_at and run.started_at:
            duration = (run.completed_at - run.started_at).total_seconds()
            st.markdown(f"**Duration:** {duration:.1f}s")
        else:
            st.markdown("**Duration:** —")

        # Tokens
        st.markdown(f"**Tokens:** {run.total_tokens_used or '—'}")

st.divider()

# Configuration diff (pairwise)
if len(runs_data) >= 2:
    st.markdown("### 🔍 Configuration Differences")

    # Compare first two runs for now
    _, run_a, template_a = runs_data[0]
    _, run_b, template_b = runs_data[1]

    display_config_diff(template_a, template_b)

st.divider()

# Insight overlap analysis (pairwise)
if len(runs_data) >= 2:
    st.markdown("### 💡 Insight Overlap Analysis")

    _, run_a, _ = runs_data[0]
    _, run_b, _ = runs_data[1]

    insights_a = get_run_insights(run_a.id)
    insights_b = get_run_insights(run_b.id)

    display_insight_overlap(
        insights_a,
        insights_b,
        run_a_name=f"Run {str(run_a.id)[:8]}",
        run_b_name=f"Run {str(run_b.id)[:8]}",
    )

st.divider()

# Tool execution timeline comparison
st.markdown("### 🔧 Tool Execution Comparison")

runs_executions = []
for label, run, _ in runs_data:
    executions = get_run_executions(run.id)
    runs_executions.append((label, executions))

tool_execution_comparison(runs_executions)

# Run metrics summary
st.markdown("### 📈 Metrics Comparison")

metrics_data = []
for label, run, _ in runs_data:
    findings = get_run_findings(run.id)
    insights = get_run_insights(run.id)

    duration = "—"
    if run.completed_at and run.started_at:
        duration = f"{(run.completed_at - run.started_at).total_seconds():.1f}s"

    metrics_data.append((
        label,
        {
            "findings_count": len(findings),
            "insights_count": len(insights),
            "duration": duration,
            "tokens": f"{run.total_tokens_used:,}" if run.total_tokens_used else "—",
        },
    ))

run_metrics_comparison(metrics_data)

# Actions
st.divider()
st.markdown("### 📥 Actions")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("📊 View Run A Results"):
        _, run_a, _ = runs_data[0]
        SessionManager.set_current_run_id(run_a.id)
        st.switch_page("pages/3_results.py")

with col2:
    if st.button("📊 View Run B Results"):
        _, run_b, _ = runs_data[1]
        SessionManager.set_current_run_id(run_b.id)
        st.switch_page("pages/3_results.py")

with col3:
    if st.button("➕ New Run"):
        st.switch_page("pages/2_run.py")
