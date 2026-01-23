"""Run comparison components for config diff and insight overlap."""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

if TYPE_CHECKING:
    from research_agents.db.models import AgentTemplate, SynthesizedInsight


def config_diff(template_a: AgentTemplate, template_b: AgentTemplate) -> dict:
    """Compute configuration differences between two templates."""
    try:
        from deepdiff import DeepDiff

        a_dict = template_a.model_dump(exclude={"id", "created_at", "updated_at", "version"})
        b_dict = template_b.model_dump(exclude={"id", "created_at", "updated_at", "version"})

        diff = DeepDiff(a_dict, b_dict, ignore_order=True)
        return dict(diff)
    except ImportError:
        # Fallback if deepdiff not installed
        return _simple_diff(template_a, template_b)


def _simple_diff(template_a: AgentTemplate, template_b: AgentTemplate) -> dict:
    """Simple diff implementation without deepdiff."""
    a_dict = template_a.model_dump(exclude={"id", "created_at", "updated_at", "version"})
    b_dict = template_b.model_dump(exclude={"id", "created_at", "updated_at", "version"})

    changes = {}

    for key in set(a_dict.keys()) | set(b_dict.keys()):
        a_val = a_dict.get(key)
        b_val = b_dict.get(key)

        if a_val != b_val:
            if "values_changed" not in changes:
                changes["values_changed"] = {}
            changes["values_changed"][f"root['{key}']"] = {
                "old_value": a_val,
                "new_value": b_val,
            }

    return changes


def display_config_diff(template_a: AgentTemplate, template_b: AgentTemplate) -> None:
    """Display configuration differences in Streamlit."""
    diff = config_diff(template_a, template_b)

    if not diff:
        st.success("✓ Configurations are identical")
        return

    with st.expander("🔍 Configuration Differences", expanded=True):
        if "values_changed" in diff:
            st.markdown("**Changed Values:**")
            for path, change in diff["values_changed"].items():
                field = path.replace("root['", "").replace("']", "")
                old_val = change.get("old_value", "—")
                new_val = change.get("new_value", "—")

                # Truncate long values
                if isinstance(old_val, str) and len(old_val) > 50:
                    old_val = old_val[:50] + "..."
                if isinstance(new_val, str) and len(new_val) > 50:
                    new_val = new_val[:50] + "..."

                st.markdown(f"- `{field}`: `{old_val}` → `{new_val}`")

        if "iterable_item_added" in diff:
            st.markdown("**Added:**")
            for path, value in diff["iterable_item_added"].items():
                st.markdown(f"- {path}: `{value}`")

        if "iterable_item_removed" in diff:
            st.markdown("**Removed:**")
            for path, value in diff["iterable_item_removed"].items():
                st.markdown(f"- {path}: `{value}`")

        if "type_changes" in diff:
            st.markdown("**Type Changes:**")
            for path, change in diff["type_changes"].items():
                st.markdown(f"- {path}: type changed")


def insight_overlap_analysis(
    insights_a: list[SynthesizedInsight],
    insights_b: list[SynthesizedInsight],
    threshold: float = 0.3,  # Lower threshold for word overlap
) -> dict:
    """
    Analyze overlap between insights from two runs.

    Uses title/description similarity to find matches.
    """

    def word_overlap(text1: str, text2: str) -> float:
        """Calculate Jaccard similarity between two texts."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        if not words1 or not words2:
            return 0.0
        intersection = words1 & words2
        union = words1 | words2
        return len(intersection) / len(union)

    shared: list[tuple[SynthesizedInsight, SynthesizedInsight, float]] = []
    unique_a = list(insights_a)
    unique_b = list(insights_b)

    for a in insights_a:
        for b in insights_b:
            similarity = word_overlap(
                f"{a.title} {a.description}",
                f"{b.title} {b.description}",
            )
            if similarity >= threshold:
                shared.append((a, b, similarity))
                if a in unique_a:
                    unique_a.remove(a)
                if b in unique_b:
                    unique_b.remove(b)

    return {
        "shared": shared,
        "unique_a": unique_a,
        "unique_b": unique_b,
    }


def display_insight_overlap(
    insights_a: list[SynthesizedInsight],
    insights_b: list[SynthesizedInsight],
    run_a_name: str = "Run A",
    run_b_name: str = "Run B",
) -> None:
    """Display insight overlap analysis in Streamlit."""
    if not insights_a and not insights_b:
        st.info("No insights to compare.")
        return

    analysis = insight_overlap_analysis(insights_a, insights_b)

    # Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(f"Unique to {run_a_name}", len(analysis["unique_a"]))
    with col2:
        st.metric("Shared", len(analysis["shared"]))
    with col3:
        st.metric(f"Unique to {run_b_name}", len(analysis["unique_b"]))

    st.divider()

    # Show shared insights
    if analysis["shared"]:
        st.markdown("### 🔗 Shared Insights")
        for a, b, sim in analysis["shared"]:
            with st.expander(f"📋 {a.title} (similarity: {sim:.0%})"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**{run_a_name}:**")
                    st.markdown(a.description)
                    st.caption(f"Severity: {a.severity}")
                with col2:
                    st.markdown(f"**{run_b_name}:**")
                    st.markdown(b.description)
                    st.caption(f"Severity: {b.severity}")

    # Show unique insights
    st.markdown("### 🎯 Unique Insights")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"**{run_a_name} only:**")
        if analysis["unique_a"]:
            for insight in analysis["unique_a"]:
                st.markdown(f"- {insight.title}")
                st.caption(f"  *{insight.severity}*")
        else:
            st.caption("None")

    with col2:
        st.markdown(f"**{run_b_name} only:**")
        if analysis["unique_b"]:
            for insight in analysis["unique_b"]:
                st.markdown(f"- {insight.title}")
                st.caption(f"  *{insight.severity}*")
        else:
            st.caption("None")


def run_metrics_comparison(
    runs_data: list[tuple[str, dict]],
) -> None:
    """Display side-by-side run metrics comparison."""
    if not runs_data:
        return

    st.markdown("### 📊 Run Metrics")

    cols = st.columns(len(runs_data))
    for i, (name, metrics) in enumerate(runs_data):
        with cols[i]:
            st.markdown(f"**{name}**")
            st.metric("Findings", metrics.get("findings_count", 0))
            st.metric("Insights", metrics.get("insights_count", 0))
            st.metric("Duration", metrics.get("duration", "—"))
            st.metric("Tokens", metrics.get("tokens", "—"))


def tool_execution_comparison(
    runs_executions: list[tuple[str, list]],
) -> None:
    """Display tool execution timeline comparison."""
    if not runs_executions:
        return

    st.markdown("### 🔧 Tool Execution Timeline")

    for run_name, executions in runs_executions:
        st.markdown(f"**{run_name}:**")

        if not executions:
            st.caption("No tool executions")
            continue

        # Create a simple timeline visualization
        total_duration = sum(e.duration_ms or 0 for e in executions)
        if total_duration == 0:
            total_duration = 1  # Avoid division by zero

        timeline_parts = []
        for exec in executions:
            duration = exec.duration_ms or 0
            status_color = {
                "success": "#16A34A",
                "failed": "#DC2626",
                "running": "#CA8A04",
                "pending": "#6B7280",
                "skipped": "#9CA3AF",
            }.get(exec.status, "#6B7280")

            timeline_parts.append(
                f"<span style='background-color:{status_color};color:white;"
                f"padding:2px 4px;margin-right:2px;font-size:10px;border-radius:2px'>"
                f"{exec.tool_name}({duration}ms)</span>"
            )

        st.markdown(" ".join(timeline_parts), unsafe_allow_html=True)
        st.caption(f"Total: {total_duration}ms")

        st.divider()
