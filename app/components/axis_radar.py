"""7-axis radar chart visualization components."""

from __future__ import annotations

from typing import TYPE_CHECKING

import plotly.graph_objects as go
import streamlit as st

if TYPE_CHECKING:
    from research_agents.db.models import AgentRun, AgentTemplate


def compute_axis_scores(template: AgentTemplate, run: AgentRun) -> dict[str, float]:
    """
    Compute normalized scores for each axis.

    Scores are 0-1 normalized for radar chart display.
    Now supports 10-axis GAQF framework (P, C, T, M, E, S, R, A, F + cross-run).
    """
    # P: Prompt complexity (word count normalized)
    prompt_words = len(template.instruction_prompt.split())
    p_score = min(prompt_words / 500, 1.0)  # Cap at 500 words

    # C: Context richness (persona complexity)
    c_score = 0.0
    if template.target_persona:
        persona_len = len(str(template.target_persona))
        c_score = min(persona_len / 1000, 1.0)

    # T: Tool count
    t_score = min(len(template.enabled_tools) / 5, 1.0)

    # X: Cross-run context mode (renamed from R to avoid conflict with Reranking)
    x_scores = {"none": 0.0, "read_only": 0.5, "full": 1.0}
    x_score = x_scores.get(template.cross_run_context, 0.0)

    # E: Embedding model quality
    e_scores = {
        "openai/text-embedding-3-large": 1.0,
        "openai/text-embedding-3-small": 0.7,
        "sentence-transformers/all-MiniLM-L6-v2": 0.5,
    }
    e_score = e_scores.get(template.embedding_model, 0.5)

    # S: Synthesis strictness (inverse of threshold)
    s_score = 1.0 - template.similarity_threshold  # Higher threshold = stricter

    # M: Model capability tier
    m_scores = {
        "gpt-4o": 1.0,
        "gpt-4-turbo": 0.9,
        "gpt-4o-mini": 0.6,
        "claude-sonnet-4-20250514": 0.95,
        "claude-3-5-haiku-20241022": 0.5,
    }
    m_score = m_scores.get(template.llm_model, 0.5)

    # R: Reranking model quality
    r_scores = {
        "cohere-rerank-v3": 1.0,
        "jina-reranker-v2": 0.9,
        "bge-reranker-large": 0.7,
        "bge-reranker-base": 0.5,
    }
    reranker = getattr(template, "reranker_model", None)
    r_score = r_scores.get(reranker, 0.0) if reranker else 0.0

    # A: Analysis models (count-based scoring)
    analysis_models = getattr(template, "analysis_models", []) or []
    a_score = min(len(analysis_models) / 4, 1.0)  # Cap at 4 models

    # F: Fine-tuning datasets (count-based scoring)
    finetune_datasets = getattr(template, "finetune_datasets", []) or []
    f_score = min(len(finetune_datasets) / 3, 1.0)  # Cap at 3 datasets

    return {
        "P (Prompt)": p_score,
        "C (Context)": c_score,
        "T (Tools)": t_score,
        "X (CrossRun)": x_score,
        "E (Embed)": e_score,
        "S (Synth)": s_score,
        "M (Model)": m_score,
        "R (Rerank)": r_score,
        "A (Analysis)": a_score,
        "F (Finetune)": f_score,
    }


def axis_radar_chart(
    runs_data: list[tuple[str, dict[str, float]]],
) -> go.Figure:
    """
    Create a radar chart comparing multiple runs across 7 axes.

    Args:
        runs_data: List of (run_name, axis_scores) tuples

    Returns:
        Plotly figure object
    """
    if not runs_data:
        # Return empty figure
        return go.Figure()

    categories = list(runs_data[0][1].keys())

    fig = go.Figure()

    colors = ["#2563EB", "#DC2626", "#16A34A", "#9333EA", "#EA580C"]

    for i, (name, scores) in enumerate(runs_data):
        values = [scores[cat] for cat in categories]
        values.append(values[0])  # Close the polygon
        cats = categories + [categories[0]]

        # Calculate fill color with transparency
        color = colors[i % len(colors)]
        # Convert hex to rgba
        r = int(color[1:3], 16)
        g = int(color[3:5], 16)
        b = int(color[5:7], 16)
        fill_color = f"rgba({r},{g},{b},0.2)"

        fig.add_trace(
            go.Scatterpolar(
                r=values,
                theta=cats,
                fill="toself",
                name=name,
                line_color=color,
                fillcolor=fill_color,
            )
        )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickvals=[0, 0.25, 0.5, 0.75, 1.0],
                ticktext=["0", "0.25", "0.5", "0.75", "1.0"],
            )
        ),
        showlegend=True,
        title="10-Axis GAQF Comparison",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=1.05),
        height=500,
    )

    return fig


def display_axis_radar(
    runs_with_templates: list[tuple[AgentRun, AgentTemplate]],
) -> None:
    """Display the radar chart in Streamlit."""
    if not runs_with_templates:
        st.info("No runs selected for comparison.")
        return

    runs_data = []
    for run, template in runs_with_templates:
        scores = compute_axis_scores(template, run)
        run_label = f"Run {str(run.id)[:8]}"
        runs_data.append((run_label, scores))

    fig = axis_radar_chart(runs_data)
    st.plotly_chart(fig, use_container_width=True)


def axis_score_table(
    runs_with_templates: list[tuple[AgentRun, AgentTemplate]],
) -> None:
    """Display axis scores as a comparison table."""
    if not runs_with_templates:
        return

    # Build table data
    axes = [
        "P (Prompt)", "C (Context)", "T (Tools)", "X (CrossRun)", "E (Embed)",
        "S (Synth)", "M (Model)", "R (Rerank)", "A (Analysis)", "F (Finetune)",
    ]

    headers = ["Axis"] + [f"Run {str(r.id)[:8]}" for r, _ in runs_with_templates]
    rows = []

    for axis in axes:
        row = [axis]
        for run, template in runs_with_templates:
            scores = compute_axis_scores(template, run)
            row.append(f"{scores[axis]:.2f}")
        rows.append(row)

    # Display as table
    st.markdown("### Axis Score Breakdown")
    st.table([headers] + rows)
