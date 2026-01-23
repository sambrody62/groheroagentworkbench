"""Insights display components."""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

if TYPE_CHECKING:
    from research_agents.db.models import SynthesizedInsight

# Severity configuration with colors and icons
SEVERITY_CONFIG = {
    "critical": {"color": "#DC2626", "icon": "🔴", "bg": "#FEE2E2"},
    "high": {"color": "#EA580C", "icon": "🟠", "bg": "#FFEDD5"},
    "medium": {"color": "#CA8A04", "icon": "🟡", "bg": "#FEF9C3"},
    "low": {"color": "#16A34A", "icon": "🟢", "bg": "#DCFCE7"},
    "informational": {"color": "#6B7280", "icon": "ℹ️", "bg": "#F3F4F6"},
}


def insight_card(insight: SynthesizedInsight, *, expanded: bool = False) -> None:
    """Display a single insight as an expandable card."""
    config = SEVERITY_CONFIG.get(insight.severity, SEVERITY_CONFIG["informational"])

    with st.container():
        # Header with severity badge
        st.markdown(
            f"""
            <div style='background-color:{config["bg"]};padding:16px;border-radius:8px;
                        border-left:4px solid {config["color"]};margin-bottom:8px'>
                <div style='display:flex;justify-content:space-between;align-items:center'>
                    <span style='font-size:12px;font-weight:bold;color:{config["color"]}'>
                        {config["icon"]} {insight.severity.upper()}
                    </span>
                    <span style='font-size:12px;color:#666'>
                        Cluster: {insight.cluster_id or "—"}
                    </span>
                </div>
                <h4 style='margin:8px 0;color:#1F2937'>{insight.title}</h4>
                <p style='color:#374151;margin:0'>{insight.description}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Metrics row
        col1, col2, col3 = st.columns(3)
        with col1:
            confidence = insight.confidence_score or 0
            st.metric("Confidence", f"{confidence:.0%}")
        with col2:
            st.metric("Frequency", f"{insight.frequency_score:.1f}")
        with col3:
            st.metric("Evidence", f"{len(insight.evidence_sources)} sources")

        # Evidence expansion
        if insight.evidence_sources:
            with st.expander("📋 View Evidence", expanded=expanded):
                for source in insight.evidence_sources:
                    source_type = source.get("type", "source")
                    url = source.get("url", "N/A")
                    if url and url != "N/A":
                        st.markdown(f"- [{source_type}]({url})")
                    else:
                        st.markdown(f"- {source_type}")

        # Finding IDs
        if insight.evidence_finding_ids:
            with st.expander("🔗 Linked Finding IDs"):
                for fid in insight.evidence_finding_ids[:5]:  # Limit display
                    st.caption(f"• `{fid}`")
                if len(insight.evidence_finding_ids) > 5:
                    st.caption(f"... and {len(insight.evidence_finding_ids) - 5} more")

        st.markdown("---")


def insights_summary(insights: list[SynthesizedInsight]) -> None:
    """Display summary statistics for insights."""
    if not insights:
        st.info("No insights synthesized from this run.")
        return

    # Severity breakdown
    severity_counts: dict[str, int] = {}
    for insight in insights:
        severity_counts[insight.severity] = severity_counts.get(insight.severity, 0) + 1

    # Display severity breakdown
    cols = st.columns(len(SEVERITY_CONFIG))
    for i, (severity, config) in enumerate(SEVERITY_CONFIG.items()):
        with cols[i]:
            count = severity_counts.get(severity, 0)
            st.markdown(
                f"<div style='text-align:center'>"
                f"<span style='font-size:24px'>{config['icon']}</span>"
                f"<p style='margin:0;font-size:20px;font-weight:bold'>{count}</p>"
                f"<p style='margin:0;font-size:12px;color:#666'>{severity}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.divider()

    # Sort by severity priority
    severity_order = ["critical", "high", "medium", "low", "informational"]
    sorted_insights = sorted(insights, key=lambda x: severity_order.index(x.severity))

    # Display insights
    for insight in sorted_insights:
        insight_card(insight)


def insights_list(insights: list[SynthesizedInsight]) -> None:
    """Display list of insights with filtering."""
    if not insights:
        st.info("No insights synthesized from this run.")
        return

    # Filters
    col1, col2 = st.columns(2)

    with col1:
        severity_filter = st.multiselect(
            "Filter by severity",
            options=list(SEVERITY_CONFIG.keys()),
            default=[],
        )

    with col2:
        min_confidence = st.slider(
            "Min confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.1,
            key="insight_confidence_filter",
        )

    # Apply filters
    filtered = insights.copy()

    if severity_filter:
        filtered = [i for i in filtered if i.severity in severity_filter]

    if min_confidence > 0:
        filtered = [i for i in filtered if (i.confidence_score or 0) >= min_confidence]

    st.caption(f"Showing {len(filtered)} of {len(insights)} insights")

    # Sort by severity
    severity_order = ["critical", "high", "medium", "low", "informational"]
    sorted_insights = sorted(filtered, key=lambda x: severity_order.index(x.severity))

    # Display
    for insight in sorted_insights:
        insight_card(insight)


def insights_metrics(insights: list[SynthesizedInsight]) -> None:
    """Display high-level insight metrics."""
    if not insights:
        return

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Insights", len(insights))

    with col2:
        critical_high = len([i for i in insights if i.severity in ("critical", "high")])
        st.metric("Critical/High", critical_high)

    with col3:
        avg_confidence = sum(i.confidence_score or 0 for i in insights) / len(insights)
        st.metric("Avg Confidence", f"{avg_confidence:.0%}")

    with col4:
        avg_frequency = sum(i.frequency_score for i in insights) / len(insights)
        st.metric("Avg Frequency", f"{avg_frequency:.1f}")
