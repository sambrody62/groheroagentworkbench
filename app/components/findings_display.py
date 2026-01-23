"""Findings display components."""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

if TYPE_CHECKING:
    from research_agents.db.models import AtomicFinding

# Source type colors for badges
SOURCE_COLORS = {
    "reddit": "#FF5700",
    "twitter": "#1DA1F2",
    "g2": "#FF492C",
    "capterra": "#044D80",
    "news": "#333333",
    "official": "#0066CC",
    "github": "#24292E",
    "web": "#666666",
}


def finding_card(finding: AtomicFinding) -> None:
    """Display a single finding as a card."""
    color = SOURCE_COLORS.get(finding.source_type.lower(), "#666666")

    with st.container():
        # Header row
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.markdown(
                f"<span style='background-color:{color};color:white;padding:2px 8px;"
                f"border-radius:4px;font-size:12px'>"
                f"{finding.source_type.upper()}</span>",
                unsafe_allow_html=True,
            )
        with col2:
            if finding.confidence_score is not None:
                st.caption(f"Confidence: {finding.confidence_score:.0%}")
            else:
                st.caption("Confidence: —")
        with col3:
            if finding.relevance_score is not None:
                st.caption(f"Relevance: {finding.relevance_score:.0%}")
            else:
                st.caption("Relevance: —")

        # Content
        st.markdown(f"_{finding.content}_")

        # Source link and metadata
        col1, col2 = st.columns([3, 1])
        with col1:
            if finding.source_url:
                st.markdown(f"[🔗 Source]({finding.source_url})")
        with col2:
            st.caption(f"ID: `{str(finding.id)[:8]}...`")

        # Duplicate indicator
        if finding.is_duplicate:
            st.warning("⚠️ Duplicate of another finding")

        st.divider()


def findings_list(findings: list[AtomicFinding], *, page_size: int = 10) -> None:
    """Display paginated list of findings with filters."""
    if not findings:
        st.info("No findings extracted from this run.")
        return

    # Filters
    col1, col2, col3 = st.columns(3)

    with col1:
        source_types = sorted({f.source_type for f in findings})
        source_filter = st.multiselect(
            "Filter by source",
            options=source_types,
        )

    with col2:
        min_confidence = st.slider(
            "Min confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.1,
        )

    with col3:
        show_duplicates = st.checkbox("Include duplicates", value=True)

    # Apply filters
    filtered = findings.copy()

    if source_filter:
        filtered = [f for f in filtered if f.source_type in source_filter]

    if min_confidence > 0:
        filtered = [f for f in filtered if (f.confidence_score or 0) >= min_confidence]

    if not show_duplicates:
        filtered = [f for f in filtered if not f.is_duplicate]

    st.caption(f"Showing {len(filtered)} of {len(findings)} findings")

    # Pagination
    total_pages = (len(filtered) + page_size - 1) // page_size
    if total_pages > 1:
        page = st.number_input(
            "Page",
            min_value=1,
            max_value=total_pages,
            value=1,
            key="findings_page",
        )
    else:
        page = 1

    start_idx = (page - 1) * page_size
    end_idx = start_idx + page_size

    # Display findings
    for finding in filtered[start_idx:end_idx]:
        finding_card(finding)

    # Pagination info
    if total_pages > 1:
        st.caption(f"Page {page} of {total_pages}")


def findings_summary(findings: list[AtomicFinding]) -> None:
    """Display summary statistics for findings."""
    if not findings:
        return

    # Count by source type
    source_counts: dict[str, int] = {}
    for f in findings:
        source_counts[f.source_type] = source_counts.get(f.source_type, 0) + 1

    # Display metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Findings", len(findings))

    with col2:
        unique_count = len([f for f in findings if not f.is_duplicate])
        st.metric("Unique", unique_count)

    with col3:
        avg_confidence = sum(f.confidence_score or 0 for f in findings) / len(findings)
        st.metric("Avg Confidence", f"{avg_confidence:.0%}")

    with col4:
        st.metric("Source Types", len(source_counts))

    # Source breakdown
    st.markdown("**Sources:**")
    cols = st.columns(len(source_counts))
    for i, (source, count) in enumerate(sorted(source_counts.items(), key=lambda x: -x[1])):
        with cols[i % len(cols)]:
            color = SOURCE_COLORS.get(source.lower(), "#666666")
            st.markdown(
                f"<span style='color:{color}'>{source}</span>: {count}",
                unsafe_allow_html=True,
            )
