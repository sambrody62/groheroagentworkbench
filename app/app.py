"""
Research Agents Workbench - Main Application

Launch with:
    streamlit run app/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add src and app to path for imports
_project_root = Path(__file__).parent.parent
sys.path.insert(0, str(_project_root / "src"))
sys.path.insert(0, str(_project_root))

import streamlit as st

from app.services.database import check_db_health, get_dashboard_stats
from app.utils.session import init_session

# Page configuration - must be first Streamlit command
st.set_page_config(
    page_title="Research Agents Workbench",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    """Main application entry point."""
    init_session()

    # Sidebar navigation
    with st.sidebar:
        st.title("🔬 Research Workbench")
        st.divider()

        # Database health indicator
        if check_db_health():
            st.success("✓ Database Connected")
        else:
            st.error("✗ Database Offline")

        st.divider()

        # Quick links
        st.markdown("### Quick Actions")
        if st.button("✨ Create with AI", use_container_width=True):
            st.switch_page("pages/0_create.py")

        if st.button("➕ New Template", use_container_width=True):
            st.session_state.selected_template_id = None
            st.switch_page("pages/1_build.py")

        if st.button("▶️ Quick Run", use_container_width=True):
            st.switch_page("pages/2_run.py")

        if st.button("🧪 New Experiment", use_container_width=True):
            st.switch_page("pages/5_experiments.py")

        st.divider()

        # Navigation info
        st.caption("Use the sidebar pages to navigate:")
        st.caption("• **Create** - AI-assisted wizard")
        st.caption("• **Build** - Create templates")
        st.caption("• **Run** - Execute research")
        st.caption("• **Results** - View findings")
        st.caption("• **Compare** - A/B analysis")
        st.caption("• **Experiments** - A/B testing")

    # Main content (landing page)
    st.title("Research Agents Workbench")
    st.markdown(
        """
        Welcome to the Research Agents Workbench! This tool helps you:

        - **Build**: Create and configure agent templates with the 10-axis GAQF framework
        - **Run**: Execute research queries against your templates
        - **Results**: View extracted findings and synthesized insights
        - **Compare**: A/B test configurations and analyze axis performance
        - **Experiments**: Run controlled A/B tests with single-axis isolation

        Use the sidebar to navigate between pages.
        """
    )

    # Recent activity summary
    st.subheader("📊 Recent Activity")

    try:
        stats = get_dashboard_stats()
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                "Active Templates",
                stats["active_templates"],
                help="Templates with is_active=true",
            )
        with col2:
            st.metric(
                "Runs Today",
                stats["runs_today"],
                help="Runs started in the last 24h",
            )
        with col3:
            st.metric(
                "Insights Generated",
                stats["insights_generated"],
                help="Total insights from recent runs",
            )
    except Exception as e:
        st.warning(f"Could not load statistics: {e}")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Active Templates", "—")
        with col2:
            st.metric("Runs Today", "—")
        with col3:
            st.metric("Insights Generated", "—")

    # 7-Axis Framework Overview
    st.divider()
    st.subheader("📐 7-Axis GAQF Framework")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            **Configuration Axes:**

            | Axis | Name | Description |
            |------|------|-------------|
            | **P** | Prompt | Instruction prompt and constraints |
            | **C** | Context | Target persona and domain context |
            | **T** | Tools | Enabled research tools |
            | **M** | Model | LLM provider and model selection |
            """
        )

    with col2:
        st.markdown(
            """
            **Processing Axes:**

            | Axis | Name | Description |
            |------|------|-------------|
            | **E** | Embeddings | Embedding model for vectors |
            | **S** | Synthesis | Clustering and scoring config |
            | **R** | Retrieval | Cross-run context mode |
            """
        )

    # Getting started
    st.divider()
    st.subheader("🚀 Getting Started")

    st.markdown(
        """
        1. **Create with AI** _(recommended)_: Use the AI-assisted wizard to create your first template
        2. **Or Build Manually**: Go to the Build page to configure a template directly
        3. **Run a Query**: Navigate to the Run page and enter your research question
        4. **View Results**: Check the Results page for findings and insights
        5. **Compare Runs**: Use the Compare page to A/B test different configurations
        """
    )


if __name__ == "__main__":
    main()
