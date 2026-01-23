"""Results Page - View findings and insights."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

# Add src and app to path for imports
_project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_project_root / "src"))
sys.path.insert(0, str(_project_root))

import streamlit as st

from app.components.findings_display import findings_list, findings_summary
from app.components.insights_display import insights_list, insights_metrics, insights_summary
from app.services.database import (
    get_run,
    get_run_executions,
    get_run_findings,
    get_run_insights,
    get_template,
    list_runs,
    list_templates,
)
from app.utils.session import SessionManager

st.set_page_config(
    page_title="Results - Research Agents",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Results Viewer")
st.markdown("View findings and insights from research runs.")

# Sidebar: Run browser with filters
with st.sidebar:
    st.markdown("### 🔍 Filters")

    # Template filter
    templates = list_templates(active_only=False)
    template_options = {"All Templates": None}
    template_options.update({t.name: t.id for t in templates})
    selected_template_name = st.selectbox(
        "Template",
        options=list(template_options.keys()),
        index=0,
    )
    filter_template_id = template_options[selected_template_name]

    # Status filter
    status_options = ["All", "completed", "partial", "failed", "running"]
    filter_status = st.selectbox("Status", options=status_options, index=0)
    filter_status_value = None if filter_status == "All" else filter_status

    # Date filter
    date_options = {
        "Last 24 hours": timedelta(days=1),
        "Last 7 days": timedelta(days=7),
        "Last 30 days": timedelta(days=30),
        "All time": None,
    }
    date_filter = st.selectbox("Date Range", options=list(date_options.keys()), index=1)
    since_date = None
    if date_options[date_filter]:
        since_date = datetime.now(UTC) - date_options[date_filter]

    st.divider()

# Fetch runs based on filters
runs = list_runs(
    template_id=filter_template_id,
    status=filter_status_value,
    since=since_date,
    limit=50,
)

# Run browser in sidebar
with st.sidebar:
    st.markdown("### 📋 Run Browser")

    if not runs:
        st.caption("No runs found matching filters.")
    else:
        current_run_id = SessionManager.get_current_run_id()

        for run in runs:
            status_icons = {
                "completed": "✅",
                "partial": "⚠️",
                "failed": "❌",
                "running": "🔄",
            }
            status_icon = status_icons.get(run.status, "❓")

            # Highlight selected run
            is_selected = current_run_id == run.id

            col1, col2 = st.columns([3, 1])
            with col1:
                label = f"{status_icon} {run.created_at.strftime('%m/%d %H:%M')}"
                if st.button(
                    label,
                    key=f"run_{run.id}",
                    use_container_width=True,
                    type="primary" if is_selected else "secondary",
                ):
                    SessionManager.set_current_run_id(run.id)
                    st.rerun()

            with col2:
                # Get counts (cached)
                try:
                    findings = get_run_findings(run.id)
                    insights = get_run_insights(run.id)
                    st.caption(f"{len(findings)}F/{len(insights)}I")
                except Exception:
                    st.caption("—")

            # Show query preview on hover/expansion
            st.caption(
                run.input_query[:50] + "..."
                if len(run.input_query) > 50
                else run.input_query
            )
            st.divider()

# Main content area
current_run_id = SessionManager.get_current_run_id()

if not current_run_id:
    st.info("Select a run from the sidebar to view results.")
    st.stop()

# Load run data
run = get_run(current_run_id)
if not run:
    st.error("Run not found.")
    st.stop()

template = get_template(run.template_id)

# Run header
col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    st.markdown(f"**Run ID:** `{run.id}`")
    st.markdown(f"**Query:** {run.input_query}")
with col2:
    st.markdown(f"**Template:** {template.name if template else 'Unknown'}")
    st.markdown(f"**Status:** {run.status}")
with col3:
    st.markdown(f"**Created:** {run.created_at.strftime('%Y-%m-%d %H:%M')}")
    if run.is_test_mode:
        st.info("🧪 Test Mode")

st.divider()

# Load findings and insights
findings = get_run_findings(run.id)
insights = get_run_insights(run.id)
executions = get_run_executions(run.id)

# Tab view
tab_insights, tab_findings, tab_raw = st.tabs(
    [
        f"💡 Insights ({len(insights)})",
        f"📄 Findings ({len(findings)})",
        "🔧 Raw Data",
    ]
)

with tab_insights:
    insights_metrics(insights)
    st.divider()
    insights_list(insights)

with tab_findings:
    findings_summary(findings)
    st.divider()
    findings_list(findings)

with tab_raw:
    st.markdown("### Run Details")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Run Configuration:**")
        st.json(
            {
                "id": str(run.id),
                "template_id": str(run.template_id),
                "status": run.status,
                "is_test_mode": run.is_test_mode,
                "cross_run_context": run.cross_run_context,
                "total_tokens_used": run.total_tokens_used,
                "total_execution_time_ms": run.total_execution_time_ms,
            }
        )

    with col2:
        st.markdown("**Template Configuration:**")
        if template:
            st.json(
                {
                    "name": template.name,
                    "llm_provider": template.llm_provider,
                    "llm_model": template.llm_model,
                    "enabled_tools": template.enabled_tools,
                    "similarity_threshold": template.similarity_threshold,
                }
            )

    # Tool executions
    st.markdown("### Tool Executions")
    if executions:
        for exec in executions:
            with st.expander(f"🔧 {exec.tool_name} - {exec.status}"):
                st.json(
                    {
                        "id": str(exec.id),
                        "status": exec.status,
                        "duration_ms": exec.duration_ms,
                        "retry_count": exec.retry_count,
                        "error_message": exec.error_message,
                        "input_params": exec.input_params,
                    }
                )
    else:
        st.caption("No tool executions recorded.")

    # Error log
    if run.error_log:
        st.markdown("### Error Log")
        st.json(run.error_log)

st.divider()

# Export actions
st.markdown("### 📥 Export")
col1, col2, col3, col4 = st.columns(4)

with col1:
    # Export as JSON
    export_data = {
        "run_id": str(run.id),
        "query": run.input_query,
        "status": run.status,
        "findings": [f.model_dump(mode="json") for f in findings],
        "insights": [i.model_dump(mode="json") for i in insights],
    }
    st.download_button(
        "📋 Export JSON",
        data=json.dumps(export_data, indent=2, default=str),
        file_name=f"run_{str(run.id)[:8]}.json",
        mime="application/json",
    )

with col2:
    # Export findings as CSV
    if findings:
        import csv
        import io

        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            ["id", "content", "source_type", "source_url", "confidence", "relevance"]
        )
        for f in findings:
            writer.writerow(
                [
                    str(f.id),
                    f.content,
                    f.source_type,
                    f.source_url or "",
                    f.confidence_score or "",
                    f.relevance_score or "",
                ]
            )

        st.download_button(
            "📊 Findings CSV",
            data=buffer.getvalue(),
            file_name=f"findings_{str(run.id)[:8]}.csv",
            mime="text/csv",
        )

with col3:
    # Add to comparison
    comparison_runs = SessionManager.get_comparison_run_ids()
    is_in_comparison = run.id in comparison_runs

    if is_in_comparison:
        if st.button("➖ Remove from Compare"):
            SessionManager.remove_comparison_run(run.id)
            st.rerun()
    else:
        if st.button("➕ Add to Compare"):
            SessionManager.add_comparison_run(run.id)
            st.success("Added to comparison")

with col4:
    # Go to compare
    if comparison_runs:
        if st.button(f"🔄 Compare ({len(comparison_runs)})"):
            st.switch_page("pages/4_compare.py")
