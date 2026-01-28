"""Experiments Page - A/B Testing for Research Agents.

This page allows users to:
- Create new experiments with single-axis isolation
- Define variants to test
- Run experiments with progress tracking
- View results and select winners
- Compare variants side-by-side
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from uuid import UUID

# Add src and app to path for imports
_project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_project_root / "src"))
sys.path.insert(0, str(_project_root))

import streamlit as st

from app.components.experiment_builder import (
    AXIS_INFO,
    axis_selector,
    clear_variant_session_state,
    experiment_metadata_form,
    template_selector_for_experiment,
    variant_list_manager,
)
from app.components.experiment_results import (
    experiment_progress_display,
    experiment_results_view,
)
from app.services.database import (
    get_run,
    get_run_findings,
    get_run_insights,
    get_template,
    list_templates,
)
from app.services.experiments import (
    archive_experiment,
    create_experiment,
    create_variants_batch,
    get_experiment,
    get_golden_scenario_by_run,
    get_variants_for_experiment,
    list_experiments,
    promote_run_to_golden,
    run_experiment_sync,
    set_experiment_winner,
)
from app.utils.session import SessionManager
from research_agents.db.models import (
    Experiment,
    ExperimentCreate,
    ExperimentStatus,
    ExperimentVariant,
    ExperimentVariantCreate,
    WinnerRatings,
)

st.set_page_config(
    page_title="Experiments - Research Agents",
    page_icon="🧪",
    layout="wide",
)

st.title("🧪 Experiments")
st.markdown("A/B test your research agents with single-axis isolation.")

# Initialize session state
SessionManager.init()


def get_run_metrics_for_variants(
    variants: list[ExperimentVariant],
) -> dict[UUID, dict[str, Any]]:
    """Load run metrics for all variants that have completed runs."""
    metrics: dict[UUID, dict[str, Any]] = {}

    for variant in variants:
        if variant.run_id:
            run = get_run(variant.run_id)
            if run:
                findings = get_run_findings(variant.run_id)
                insights = get_run_insights(variant.run_id)

                duration_seconds: float | None = None
                if run.completed_at and run.started_at:
                    duration_seconds = (run.completed_at - run.started_at).total_seconds()

                run_status = run.status

                metrics[variant.run_id] = {
                    "findings_count": len(findings),
                    "insights_count": len(insights),
                    "tokens_used": run.total_tokens_used,
                    "duration_seconds": duration_seconds,
                    "status": run_status,
                }

    return metrics


def run_experiment_with_progress(experiment_id: UUID) -> Experiment | None:
    """Execute experiment with live progress updates."""
    progress_container = st.empty()
    status_container = st.empty()

    completed_count = 0
    total_count = len(get_variants_for_experiment(experiment_id))
    current_variant_name: str | None = None

    def on_variant_start(variant: Any) -> None:
        nonlocal current_variant_name
        current_variant_name = variant.name
        with progress_container:
            experiment_progress_display(total_count, completed_count, current_variant_name)
        with status_container:
            st.info(f"🔄 Executing variant: **{variant.name}**")

    def on_variant_complete(variant: Any, run: Any) -> None:
        nonlocal completed_count
        completed_count += 1
        with progress_container:
            experiment_progress_display(total_count, completed_count, None)
        with status_container:
            st.success(f"✅ Completed: **{variant.name}**")

    try:
        with progress_container:
            experiment_progress_display(total_count, 0, None)

        result = run_experiment_sync(
            experiment_id,
            on_variant_start=on_variant_start,
            on_variant_complete=on_variant_complete,
        )

        progress_container.empty()
        status_container.empty()

        st.success(f"✅ Experiment completed! Status: {result.status}")
        return result

    except Exception as e:
        progress_container.empty()
        status_container.empty()
        st.error(f"❌ Experiment execution failed: {e}")
        return None


# Check if we're in results view mode
if st.session_state.get("experiment_results_view"):
    viewing_id = st.session_state.get("viewing_experiment_id")
    if viewing_id:
        experiment = get_experiment(UUID(viewing_id))
        if experiment:
            # Back button
            if st.button("← Back to Experiment List"):
                del st.session_state["experiment_results_view"]
                if "viewing_experiment_id" in st.session_state:
                    del st.session_state["viewing_experiment_id"]
                st.rerun()

            st.divider()

            # Show experiment axis info
            axis_name, axis_emoji, _ = AXIS_INFO.get(experiment.varied_axis, ("Unknown", "❓", ""))
            st.markdown(f"**Tested Axis:** {axis_emoji} {axis_name}")
            st.markdown(f"**Created:** {experiment.created_at.strftime('%Y-%m-%d %H:%M')}")

            # Load variants and metrics
            variants = get_variants_for_experiment(experiment.id)
            run_metrics = get_run_metrics_for_variants(variants)

            # Check if winner's run has already been promoted to golden
            existing_golden_name: str | None = None
            golden_check_error: str | None = None
            if experiment.winner_variant_id:
                winning_variant = next(
                    (v for v in variants if v.id == experiment.winner_variant_id),
                    None,
                )
                if winning_variant and winning_variant.run_id:
                    try:
                        existing_golden = get_golden_scenario_by_run(winning_variant.run_id)
                        if existing_golden:
                            existing_golden_name = existing_golden.name
                    except Exception:
                        golden_check_error = "Unable to check promotion status - database error"

            # Callbacks for results view
            def on_confirm_winner(winner_id: UUID, ratings: dict[str, Any]) -> None:
                try:
                    winner_ratings = WinnerRatings(**ratings)
                    set_experiment_winner(experiment.id, winner_id, winner_ratings)
                    st.success("Winner confirmed!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to set winner: {e}")

            def on_promote_to_golden(run_id: UUID, name: str, description: str | None) -> None:
                try:
                    promote_run_to_golden(
                        experiment_id=experiment.id,
                        run_id=run_id,
                        name=name,
                        description=description,
                    )
                    st.success(f"Successfully promoted to golden scenario: **{name}**")
                    st.rerun()
                except ValueError as e:
                    st.error(f"Validation error: {e}")
                except Exception as e:
                    st.error(f"Failed to promote to golden: {e}")

            # Use the full results view component
            experiment_results_view(
                experiment=experiment,
                variants=variants,
                run_metrics=run_metrics,
                on_confirm_winner=on_confirm_winner,
                on_promote_to_golden=on_promote_to_golden,
                existing_golden_scenario_name=existing_golden_name,
            )
        else:
            st.error("Experiment not found")
            if st.button("← Back to List"):
                del st.session_state["experiment_results_view"]
                if "viewing_experiment_id" in st.session_state:
                    del st.session_state["viewing_experiment_id"]
                st.rerun()
else:
    # Normal view: List or Create/Edit

    # View toggle: List or Create/Edit
    view_mode = st.radio(
        "View",
        options=["📋 Experiment List", "➕ Create New Experiment"],
        horizontal=True,
        label_visibility="collapsed",
    )

    st.divider()

    if view_mode == "📋 Experiment List":
        # --- Experiment List View ---

        # Filters
        col1, col2, col3 = st.columns([2, 2, 1])
        with col1:
            status_filter = st.selectbox(
                "Status Filter",
                options=["All", "draft", "running", "completed", "archived"],
                index=0,
            )
        with col2:
            pass  # Reserved for axis filter if needed
        with col3:
            refresh_btn = st.button("🔄 Refresh", use_container_width=True)

        # Fetch experiments
        filter_status: ExperimentStatus | None = None
        if status_filter != "All":
            filter_status = status_filter  # type: ignore

        experiments = list_experiments(status=filter_status)

        if not experiments:
            st.info("No experiments found. Create your first experiment!")
        else:
            # Display as cards
            for exp in experiments:
                axis_name, axis_emoji, _ = AXIS_INFO.get(exp.varied_axis, ("Unknown", "❓", ""))
                status_emoji = {
                    "draft": "📝",
                    "running": "🔄",
                    "completed": "✅",
                    "archived": "📦",
                }.get(exp.status, "❓")

                with st.container():
                    col1, col2, col3, col4 = st.columns([3, 2, 2, 1])

                    with col1:
                        st.markdown(f"### {exp.name}")
                        if exp.description:
                            st.caption(
                                exp.description[:100] + "..."
                                if len(exp.description) > 100
                                else exp.description
                            )

                    with col2:
                        st.markdown(f"**Status:** {status_emoji} {exp.status}")
                        st.markdown(f"**Axis:** {axis_emoji} {axis_name}")

                    with col3:
                        st.markdown(f"**Created:** {exp.created_at.strftime('%Y-%m-%d %H:%M')}")
                        if exp.completed_at:
                            st.markdown(f"**Completed:** {exp.completed_at.strftime('%Y-%m-%d %H:%M')}")

                    with col4:
                        if exp.status == "draft":
                            if st.button("✏️ Edit", key=f"edit_{exp.id}"):
                                st.session_state["editing_experiment_id"] = str(exp.id)
                                st.rerun()
                            if st.button("▶️ Run", key=f"run_{exp.id}"):
                                st.session_state["running_experiment_id"] = str(exp.id)
                                st.rerun()
                        elif exp.status == "completed":
                            if st.button("📊 Results", key=f"results_{exp.id}"):
                                st.session_state["viewing_experiment_id"] = str(exp.id)
                                st.session_state["experiment_results_view"] = True
                                st.rerun()
                        elif exp.status == "running":
                            st.markdown("🔄 *Running...*")

                        if exp.status not in ["archived", "running"]:
                            if st.button("📦 Archive", key=f"archive_{exp.id}"):
                                archive_experiment(exp.id)
                                st.rerun()

                    st.divider()

        # Handle run experiment from list
        if st.session_state.get("running_experiment_id"):
            running_id = st.session_state.pop("running_experiment_id")
            run_exp = get_experiment(UUID(running_id))
            if run_exp:
                st.divider()
                st.markdown(f"### 🔬 Running Experiment: {run_exp.name}")
                result = run_experiment_with_progress(UUID(running_id))
                if result:
                    st.session_state["viewing_experiment_id"] = running_id
                    st.session_state["experiment_results_view"] = True
                    st.rerun()

    else:
        # --- Create/Edit Experiment View ---

        # Check if editing an existing experiment
        editing_id = st.session_state.get("editing_experiment_id")
        editing_experiment = None
        if editing_id:
            editing_experiment = get_experiment(UUID(editing_id))
            if editing_experiment:
                st.info(f"✏️ Editing: {editing_experiment.name}")
                if st.button("Cancel Edit"):
                    del st.session_state["editing_experiment_id"]
                    clear_variant_session_state()
                    st.rerun()

        # Load templates for selection
        templates = list_templates(active_only=True)

        # Metadata form
        metadata = experiment_metadata_form(editing_experiment)

        st.divider()

        # Template selection
        current_template_id = editing_experiment.base_template_id if editing_experiment else None
        selected_template_id = template_selector_for_experiment(templates, current_template_id)

        # Get the selected template for context
        selected_template = None
        if selected_template_id:
            selected_template = get_template(selected_template_id)

        st.divider()

        # Axis selection
        current_axis = editing_experiment.varied_axis if editing_experiment else None
        selected_axis = axis_selector(current_axis)

        st.divider()

        # Variant management
        existing_variants: list[dict[str, Any]] = []
        if editing_experiment:
            db_variants = get_variants_for_experiment(editing_experiment.id)
            existing_variants = [
                {
                    "name": v.name,
                    "axis_value": v.axis_value,
                    "is_control": v.is_control,
                }
                for v in db_variants
            ]

        variant_dicts: list[dict[str, Any]] = []
        if selected_axis:
            variant_dicts = variant_list_manager(
                variants=existing_variants,
                axis=selected_axis,
                template=selected_template,
            )
        else:
            st.warning("Select an axis to configure variants")

        st.divider()

        # Preview and validation
        with st.expander("📋 Configuration Preview", expanded=False):
            st.markdown("**Experiment:**")
            st.json(
                {
                    "name": metadata["name"],
                    "description": metadata["description"],
                    "input_query": metadata["input_query"],
                    "base_template": selected_template.name if selected_template else "None",
                    "varied_axis": selected_axis,
                }
            )

            st.markdown("**Variants:**")
            for v in variant_dicts:
                st.markdown(f"- **{v['name']}** {'(Control)' if v.get('is_control') else ''}")
                st.json(v["axis_value"])

        # Validation
        errors = []
        if not metadata["name"]:
            errors.append("Experiment name is required")
        if not metadata["input_query"]:
            errors.append("Research query is required")
        if not selected_template_id:
            errors.append("Base template must be selected")
        if not selected_axis:
            errors.append("Varied axis must be selected")
        if len(variant_dicts) < 2:
            errors.append("At least 2 variants are required (including control)")

        # Action buttons
        col1, col2, col3 = st.columns([1, 1, 1])

        with col1:
            save_draft_btn = st.button(
                "💾 Save as Draft",
                type="secondary",
                use_container_width=True,
                disabled=bool(errors),
            )

        with col2:
            save_run_btn = st.button(
                "▶️ Save & Run",
                type="primary",
                use_container_width=True,
                disabled=bool(errors),
            )

        with col3:
            if editing_id:
                cancel_btn = st.button("❌ Cancel", use_container_width=True)
                if cancel_btn:
                    del st.session_state["editing_experiment_id"]
                    clear_variant_session_state()
                    st.rerun()

        # Show validation errors
        if errors:
            for error in errors:
                st.error(error)

        # Handle save
        if (save_draft_btn or save_run_btn) and not errors:
            try:
                if editing_experiment:
                    # Update existing experiment
                    if save_run_btn:
                        # Run the experiment
                        st.divider()
                        st.markdown(f"### 🔬 Running Experiment: {editing_experiment.name}")
                        result = run_experiment_with_progress(editing_experiment.id)

                        del st.session_state["editing_experiment_id"]
                        clear_variant_session_state()

                        if result:
                            st.session_state["viewing_experiment_id"] = str(editing_experiment.id)
                            st.session_state["experiment_results_view"] = True
                            st.rerun()
                    else:
                        st.success(f"✅ Saved experiment: {editing_experiment.name}")
                        del st.session_state["editing_experiment_id"]
                        clear_variant_session_state()
                        st.rerun()

                else:
                    # Create new experiment
                    assert selected_axis is not None
                    assert selected_template_id is not None

                    exp_create = ExperimentCreate(
                        name=metadata["name"],
                        description=metadata["description"],
                        base_template_id=selected_template_id,
                        varied_axis=selected_axis,
                        input_query=metadata["input_query"],
                    )

                    new_experiment = create_experiment(exp_create)

                    # Create variants
                    variant_creates = [
                        ExperimentVariantCreate(
                            experiment_id=new_experiment.id,
                            name=v["name"],
                            axis_value=v["axis_value"],
                            is_control=v.get("is_control", False),
                        )
                        for v in variant_dicts
                    ]

                    create_variants_batch(variant_creates)

                    st.success(f"✅ Created experiment: {new_experiment.name}")
                    clear_variant_session_state()

                    if save_run_btn:
                        # Run the experiment
                        st.divider()
                        st.markdown(f"### 🔬 Running Experiment: {new_experiment.name}")
                        result = run_experiment_with_progress(new_experiment.id)

                        if result:
                            st.session_state["viewing_experiment_id"] = str(new_experiment.id)
                            st.session_state["experiment_results_view"] = True
                            st.rerun()
                    else:
                        st.rerun()

            except Exception as e:
                st.error(f"Error saving experiment: {e}")
