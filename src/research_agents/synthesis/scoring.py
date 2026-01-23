"""Source weighting and scoring algorithms for research findings.

This module provides functions for calculating confidence and frequency
scores for synthesized findings, with configurable source weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from research_agents.core.state import AtomicClaim


@dataclass
class ScoringConfig:
    """Configuration for scoring algorithms.

    Attributes:
        source_weights: Mapping of source type to weight multiplier.
            Unknown source types default to 1.0.
        default_confidence: Default confidence score for claims without one.
        min_confidence: Minimum confidence score (floor).
        max_confidence: Maximum confidence score (ceiling).
    """

    source_weights: dict[str, float] = field(default_factory=dict)
    default_confidence: float = 0.5
    min_confidence: float = 0.0
    max_confidence: float = 1.0

    def get_weight(self, source_type: str) -> float:
        """Get weight for a source type, defaulting to 1.0."""
        return self.source_weights.get(source_type, 1.0)


# Default source weights based on typical reliability
DEFAULT_SOURCE_WEIGHTS: dict[str, float] = {
    "academic": 1.5,
    "official": 1.4,
    "news": 1.2,
    "web_search": 1.0,
    "scrape": 0.9,
    "reddit": 0.7,
    "twitter": 0.6,
    "forum": 0.6,
    "unknown": 0.5,
}


def calculate_cluster_confidence(
    claims: list[AtomicClaim],
    cluster_indices: list[int],
    source_weights: dict[str, float] | None = None,
    default_confidence: float = 0.5,
) -> float:
    """
    Calculate weighted confidence score for a cluster of claims.

    The confidence is computed as a weighted average of individual claim
    confidences, where weights are determined by source type reliability.
    Multiple claims from the same high-weight source increase confidence.

    Args:
        claims: All claims in the research state
        cluster_indices: Indices of claims in this cluster
        source_weights: Mapping of source_type to weight. Defaults to
            DEFAULT_SOURCE_WEIGHTS if not provided.
        default_confidence: Default confidence for claims without scores.

    Returns:
        Weighted average confidence (0.0 to 1.0)

    Examples:
        >>> claims = [
        ...     {"content": "A", "source_type": "academic", "confidence_score": 0.9},
        ...     {"content": "B", "source_type": "reddit", "confidence_score": 0.8},
        ... ]
        >>> conf = calculate_cluster_confidence(claims, [0, 1])
        >>> conf > 0.8  # Academic source weighted higher
        True
    """
    if not cluster_indices:
        return default_confidence

    weights = source_weights if source_weights is not None else DEFAULT_SOURCE_WEIGHTS

    total_weight = 0.0
    weighted_sum = 0.0

    for idx in cluster_indices:
        claim = claims[idx]
        source_type = claim.get("source_type", "unknown")
        weight = weights.get(source_type, 1.0)
        confidence = claim.get("confidence_score", default_confidence)

        # Ensure confidence is a valid float
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = default_confidence

        weighted_sum += confidence * weight
        total_weight += weight

    if total_weight == 0:
        return default_confidence

    # Clamp to [0, 1]
    result = weighted_sum / total_weight
    return max(0.0, min(1.0, result))


def calculate_frequency_score(
    cluster_size: int,
    max_cluster_size: int,
    min_score: float = 0.1,
) -> float:
    """
    Calculate frequency score based on cluster size.

    Frequency score indicates how often a finding was mentioned across
    different sources. Larger clusters (more mentions) get higher scores.

    Args:
        cluster_size: Number of claims in this cluster
        max_cluster_size: Maximum cluster size across all clusters
        min_score: Minimum score to assign (avoids 0 for single-item clusters)

    Returns:
        Frequency score (min_score to 1.0)

    Examples:
        >>> calculate_frequency_score(5, 10)
        0.5
        >>> calculate_frequency_score(10, 10)
        1.0
        >>> calculate_frequency_score(1, 10)
        0.1
    """
    if max_cluster_size <= 0:
        return min_score

    raw_score = cluster_size / max_cluster_size
    return max(min_score, raw_score)


def calculate_relevance_score(
    claims: list[AtomicClaim],
    cluster_indices: list[int],
    default_relevance: float = 0.5,
) -> float:
    """
    Calculate average relevance score for a cluster.

    Relevance indicates how closely the claims relate to the original query.

    Args:
        claims: All claims
        cluster_indices: Indices of claims in this cluster
        default_relevance: Default score for claims without relevance

    Returns:
        Average relevance score (0.0 to 1.0)
    """
    if not cluster_indices:
        return default_relevance

    total_relevance = 0.0
    count = 0

    for idx in cluster_indices:
        claim = claims[idx]
        relevance = claim.get("relevance_score", default_relevance)

        try:
            relevance = float(relevance)
        except (TypeError, ValueError):
            relevance = default_relevance

        total_relevance += relevance
        count += 1

    return total_relevance / count if count > 0 else default_relevance


def calculate_composite_score(
    confidence: float,
    frequency: float,
    relevance: float,
    weights: tuple[float, float, float] = (0.4, 0.3, 0.3),
) -> float:
    """
    Calculate composite score from confidence, frequency, and relevance.

    This provides a single score combining all quality metrics.

    Args:
        confidence: Confidence score (0.0 to 1.0)
        frequency: Frequency score (0.0 to 1.0)
        relevance: Relevance score (0.0 to 1.0)
        weights: Weights for (confidence, frequency, relevance)

    Returns:
        Composite score (0.0 to 1.0)
    """
    conf_w, freq_w, rel_w = weights
    total_weight = conf_w + freq_w + rel_w

    if total_weight == 0:
        return 0.5

    return (
        confidence * conf_w + frequency * freq_w + relevance * rel_w
    ) / total_weight


def extract_evidence_sources(
    claims: list[AtomicClaim],
    cluster_indices: list[int],
) -> list[str]:
    """
    Extract unique source URLs from cluster claims.

    Args:
        claims: All claims
        cluster_indices: Indices of claims in this cluster

    Returns:
        List of unique source URLs (empty strings excluded)
    """
    sources: set[str] = set()

    for idx in cluster_indices:
        claim = claims[idx]
        source_url = claim.get("source_url")
        if source_url:
            sources.add(source_url)

    return sorted(sources)  # Sorted for deterministic output
