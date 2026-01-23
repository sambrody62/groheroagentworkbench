"""Synthesis module for clustering and scoring research findings."""

from research_agents.synthesis.clustering import (
    ClusterResult,
    cluster_by_similarity,
    cosine_similarity,
    select_representative_claim,
)
from research_agents.synthesis.scoring import (
    ScoringConfig,
    calculate_cluster_confidence,
    calculate_frequency_score,
)

__all__ = [
    # Clustering
    "ClusterResult",
    "cluster_by_similarity",
    "cosine_similarity",
    "select_representative_claim",
    # Scoring
    "ScoringConfig",
    "calculate_cluster_confidence",
    "calculate_frequency_score",
]
