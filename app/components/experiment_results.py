"""Experiment Results Component - Display execution results and winner selection.

This component provides:
- Results table with variant metrics (findings, insights, tokens, duration)
- Winner selection dropdown with star ratings for 5 criteria
- Notes field for selection rationale
- Compare All button to open Compare page with all variant runs
"""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any
from uuid import UUID

import streamlit as st

from research_agents.db.models import (
    Experiment,
    ExperimentVariant,
    WinnerRatings,
)


def _escape_markdown(text: str) -> str:
    """Escape markdown special characters to prevent injection."""
    # First HTML escape, then escape markdown-specific chars
    escaped = html.escape(text)
    # Escape markdown special characters: * _ ` [ ] ( ) # + - . !
    for char in ['*', '_', '`', '[', ']', '(', ')', '#', '+', '-', '.', '!']:
        escaped = escaped.replace(char, '\\' + char)
    return escaped


def experiment_results_table(
    variants: list[ExperimentVariant],
    run_metrics: dict[UUID, dict[str, Any]],
) -> None:
    """
    Display results table for all variants.

    Args:
        variants: List of experiment variants (with run_ids if executed)
        run_metrics: Dict mapping run_id to metrics dict with:
            - findings_count: int
            - insights_count: int
            - tokens_used: int | None
            - duration_seconds: float | None
            - status: str
    """
    if not variants:
        st.info("No variants to display.")
        return

    st.markdown("#### 📊 Variant Results")

    # Table header
    cols = st.columns([2, 1, 1, 1, 1, 1])
    with cols[0]:
        st.markdown("**Variant**")
    with cols[1]:
        st.markdown("**Status**")
    with cols[2]:
        st.markdown("**Findings**")
    with cols[3]:
        st.markdown("**Insights**")
    with cols[4]:
        st.markdown("**Tokens**")
    with cols[5]:
        st.markdown("**Duration**")

    st.divider()

    # Table rows
    for variant in variants:
        control_badge = " 🎯" if variant.is_control else ""
        run_id = variant.run_id

        # Get metrics for this variant
        metrics = run_metrics.get(run_id, {}) if run_id else {}

        cols = st.columns([2, 1, 1, 1, 1, 1])

        with cols[0]:
            st.markdown(f"**{variant.name}**{control_badge}")

        with cols[1]:
            if not run_id:
                st.markdown("⏳ Pending")
            elif metrics.get("status") == "completed":
                st.markdown("✅ Done")
            elif metrics.get("status") == "failed":
                st.markdown("❌ Failed")
            elif metrics.get("status") == "running":
                st.markdown("🔄 Running")
            else:
                st.markdown("—")

        with cols[2]:
            count = metrics.get("findings_count", "—")
            st.markdown(str(count))

        with cols[3]:
            count = metrics.get("insights_count", "—")
            st.markdown(str(count))

        with cols[4]:
            tokens = metrics.get("tokens_used")
            st.markdown(f"{tokens:,}" if tokens else "—")

        with cols[5]:
            duration = metrics.get("duration_seconds")
            st.markdown(f"{duration:.1f}s" if duration else "—")


def experiment_progress_display(
    total_variants: int,
    completed_variants: int,
    current_variant: str | None = None,
) -> None:
    """
    Display experiment execution progress.

    Args:
        total_variants: Total number of variants
        completed_variants: Number completed so far
        current_variant: Name of currently executing variant (if any)
    """
    progress = completed_variants / total_variants if total_variants > 0 else 0

    st.progress(progress, text=f"Progress: {completed_variants}/{total_variants} variants")

    if current_variant:
        st.markdown(f"🔄 Currently executing: **{current_variant}**")


def winner_selection_form(
    variants: list[ExperimentVariant],
    current_winner_id: UUID | None = None,
    current_ratings: WinnerRatings | None = None,
) -> tuple[UUID | None, dict[str, Any] | None]:
    """
    Display winner selection form with star ratings.

    Args:
        variants: List of variants to choose from
        current_winner_id: Currently selected winner (if any)
        current_ratings: Current ratings (if any)

    Returns:
        Tuple of (selected_winner_id, ratings_dict) or (None, None) if not submitted
    """
    st.markdown("#### 🏆 Select Winner")

    # Only show variants that have completed runs
    completed_variants = [v for v in variants if v.run_id is not None]

    if not completed_variants:
        st.warning("No variants have completed runs yet.")
        return None, None

    # Winner dropdown
    variant_options = {v.name: v.id for v in completed_variants}
    variant_names = list(variant_options.keys())

    # Find current selection index
    default_index = 0
    if current_winner_id:
        for i, v in enumerate(completed_variants):
            if v.id == current_winner_id:
                default_index = i
                break

    selected_name = st.selectbox(
        "Winner Variant",
        options=variant_names,
        index=default_index,
        help="Select the variant that performed best for your research needs",
    )

    selected_winner_id = variant_options.get(selected_name) if selected_name else None

    st.markdown("---")
    st.markdown("#### ⭐ Rate the Winner (1-5)")

    # Star ratings for each criterion
    col1, col2 = st.columns(2)

    with col1:
        actionability = st.slider(
            "Actionability",
            min_value=1,
            max_value=5,
            value=current_ratings.actionability if current_ratings else 3,
            help="How actionable are the insights?",
        )

        novelty = st.slider(
            "Novelty",
            min_value=1,
            max_value=5,
            value=current_ratings.novelty if current_ratings else 3,
            help="How novel/unexpected are the findings?",
        )

        accuracy = st.slider(
            "Accuracy",
            min_value=1,
            max_value=5,
            value=current_ratings.accuracy if current_ratings else 3,
            help="How accurate/factual are the results?",
        )

    with col2:
        relevance = st.slider(
            "Relevance",
            min_value=1,
            max_value=5,
            value=current_ratings.relevance if current_ratings else 3,
            help="How relevant to the research query?",
        )

        efficiency = st.slider(
            "Efficiency",
            min_value=1,
            max_value=5,
            value=current_ratings.efficiency if current_ratings else 3,
            help="How efficient (tokens/time)?",
        )

    # Notes field
    notes = st.text_area(
        "Notes (optional)",
        value=current_ratings.notes if current_ratings and current_ratings.notes else "",
        placeholder="Why did you select this variant as the winner?",
        max_chars=500,
    )

    # Display current average
    avg_score = (actionability + novelty + accuracy + relevance + efficiency) / 5
    st.markdown(f"**Average Score: {avg_score:.1f}/5** {'⭐' * int(avg_score)}")

    # Return the form data (actual submission handled by parent)
    return selected_winner_id, {
        "actionability": actionability,
        "novelty": novelty,
        "accuracy": accuracy,
        "relevance": relevance,
        "efficiency": efficiency,
        "notes": notes if notes else None,
    }


def compare_all_button(
    variants: list[ExperimentVariant],
) -> bool:
    """
    Display Compare All button that pre-selects all variant runs.

    Args:
        variants: List of variants with run_ids

    Returns:
        True if button was clicked
    """
    # Get run IDs from variants that have completed runs
    run_ids = [v.run_id for v in variants if v.run_id is not None]

    if len(run_ids) < 2:
        st.info("At least 2 completed runs are needed for comparison.")
        return False

    if st.button(
        "📊 Compare All Variants",
        type="secondary",
        help="Open Compare page with all variant runs pre-selected",
    ):
        # Store run IDs in session state for Compare page
        from app.utils.session import SessionManager

        SessionManager.set("comparison_run_ids", [str(rid) for rid in run_ids])
        return True

    return False


def experiment_results_view(
    experiment: Experiment,
    variants: list[ExperimentVariant],
    run_metrics: dict[UUID, dict[str, Any]],
    on_confirm_winner: Callable[[UUID, dict[str, Any]], None] | None = None,
    on_promote_to_golden: Callable[[UUID, str, str | None], None] | None = None,
    existing_golden_scenario_name: str | None = None,
) -> None:
    """
    Full experiment results view combining all components.

    Args:
        experiment: The experiment being viewed
        variants: List of variants
        run_metrics: Metrics for each variant's run
        on_confirm_winner: Callback(winner_id, ratings) when winner is confirmed
        on_promote_to_golden: Callback(run_id, name, description) when promoted to golden
        existing_golden_scenario_name: Name of existing golden if already promoted
    """
    st.markdown(f"## 📊 Results: {experiment.name}")

    if experiment.description:
        st.caption(experiment.description)

    st.markdown(f"**Query:** {experiment.input_query}")
    st.markdown(f"**Status:** {experiment.status}")

    st.divider()

    # Results table
    experiment_results_table(variants, run_metrics)

    st.divider()

    # Compare button
    col1, col2 = st.columns([1, 3])
    with col1:
        if compare_all_button(variants):
            st.switch_page("pages/4_compare.py")

    st.divider()

    # Winner selection (only if experiment is completed and no winner yet)
    if experiment.status == "completed":
        with st.expander(
            "🏆 Select Winner" if not experiment.winner_variant_id else "🏆 Winner Selected",
            expanded=not experiment.winner_variant_id,
        ):
            winner_id, ratings = winner_selection_form(
                variants,
                current_winner_id=experiment.winner_variant_id,
                current_ratings=experiment.winner_ratings,
            )

            if winner_id and ratings:
                col1, col2 = st.columns([1, 3])
                with col1:
                    if (
                        st.button(
                            "✅ Confirm Winner",
                            type="primary",
                            disabled=experiment.winner_variant_id is not None,
                        )
                        and on_confirm_winner
                    ):
                        on_confirm_winner(winner_id, ratings)

                if experiment.winner_variant_id:
                    with col2:
                        st.success("Winner has been confirmed!")

        # Golden promotion section (only show after winner is confirmed)
        if experiment.winner_variant_id:
            st.divider()
            _render_golden_promotion_section(
                experiment=experiment,
                variants=variants,
                on_promote_to_golden=on_promote_to_golden,
                existing_golden_scenario_name=existing_golden_scenario_name,
            )


def _render_golden_promotion_section(
    experiment: Experiment,
    variants: list[ExperimentVariant],
    on_promote_to_golden: Callable[[UUID, str, str | None], None] | None = None,
    existing_golden_scenario_name: str | None = None,
) -> None:
    """
    Render the golden scenario promotion section.

    Args:
        experiment: The experiment with a confirmed winner
        variants: List of experiment variants
        on_promote_to_golden: Callback(run_id, name, description) when promoted
        existing_golden_scenario_name: Name of existing golden if already promoted
    """
    if not experiment.winner_variant_id:
        return

    # Find the winning variant
    winning_variant = next(
        (v for v in variants if v.id == experiment.winner_variant_id),
        None,
    )
    if not winning_variant or not winning_variant.run_id:
        return

    with st.expander(
        "🌟 Promote to Golden" if not existing_golden_scenario_name else "🌟 Golden Scenario Created",
        expanded=not existing_golden_scenario_name,
    ):
        if existing_golden_scenario_name:
            # Escape user-controlled name to prevent markdown injection
            escaped_name = _escape_markdown(existing_golden_scenario_name)
            st.success(f"Already promoted to golden scenario: **{escaped_name}**")
            st.info(
                "This winning run has already been promoted to a golden scenario. "
                "The golden scenario can be used for future baseline testing."
            )
            return

        st.markdown(
            "Promote this winning run to a **golden scenario** for future baseline testing. "
            "This will capture the tool outputs, findings, and insights as expected baselines."
        )

        # Escape user-controlled variant name to prevent markdown injection
        escaped_variant_name = _escape_markdown(winning_variant.name)
        st.markdown(f"**Winner:** {escaped_variant_name}")

        # Generate default name
        default_name = f"golden_{experiment.name}_{winning_variant.name}".replace(" ", "_").lower()

        # Name input
        golden_name = st.text_input(
            "Golden Scenario Name",
            value=default_name,
            max_chars=255,
            help="Unique name for the golden scenario",
        )

        # Description input
        golden_description = st.text_area(
            "Description (optional)",
            value=f"Promoted from experiment: {experiment.name}\nWinner: {winning_variant.name}",
            max_chars=500,
            help="Optional description of this golden scenario",
        )

        # Promote button
        col1, col2 = st.columns([1, 3])
        with col1:
            if (
                st.button(
                    "🌟 Promote to Golden",
                    type="primary",
                    disabled=not golden_name or not on_promote_to_golden,
                )
                and on_promote_to_golden
                and golden_name
            ):
                on_promote_to_golden(
                    winning_variant.run_id,
                    golden_name,
                    golden_description if golden_description else None,
                )

        with col2:
            st.caption(
                "This will create a new golden scenario that can be used for "
                "deterministic testing with mock data."
            )
