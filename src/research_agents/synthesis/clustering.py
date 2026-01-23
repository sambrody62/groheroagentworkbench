"""Embedding-based clustering for research findings.

This module provides functions for clustering atomic claims based on
semantic similarity using embeddings and agglomerative clustering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from research_agents.core.state import AtomicClaim


# Default clustering threshold
DEFAULT_SIMILARITY_THRESHOLD = 0.85


@dataclass
class ClusterResult:
    """Result of clustering operation."""

    indices: list[int]
    cluster_id: str
    representative_idx: int


def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    Args:
        vec1: First embedding vector
        vec2: Second embedding vector

    Returns:
        Cosine similarity score (0.0 to 1.0)

    Examples:
        >>> cosine_similarity([1.0, 0.0], [1.0, 0.0])
        1.0
        >>> cosine_similarity([1.0, 0.0], [0.0, 1.0])
        0.0
    """
    a = np.array(vec1)
    b = np.array(vec2)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))


def cluster_by_similarity(
    embeddings: list[list[float]],
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[list[int]]:
    """
    Cluster embeddings by cosine similarity using agglomerative approach.

    This function performs single-linkage agglomerative clustering where
    items are grouped together if their cosine similarity exceeds the
    threshold. Each cluster is seeded by the first unclustered item,
    and all items sufficiently similar to the seed are added to the cluster.

    Args:
        embeddings: List of embedding vectors (all same dimension)
        threshold: Minimum similarity to be in same cluster (0.0 to 1.0)

    Returns:
        List of clusters, each containing indices into the original list.
        Each index appears in exactly one cluster.

    Examples:
        >>> # Similar embeddings cluster together
        >>> embeddings = [[1.0, 0.0, 0.0], [0.99, 0.01, 0.0], [0.0, 1.0, 0.0]]
        >>> clusters = cluster_by_similarity(embeddings, threshold=0.9)
        >>> len(clusters)  # First two together, third alone
        2
    """
    n = len(embeddings)
    if n == 0:
        return []

    # Track which items are already clustered
    clustered: set[int] = set()
    clusters: list[list[int]] = []

    for i in range(n):
        if i in clustered:
            continue

        # Start new cluster with this item
        cluster = [i]
        clustered.add(i)

        # Find all similar items
        for j in range(i + 1, n):
            if j in clustered:
                continue

            similarity = cosine_similarity(embeddings[i], embeddings[j])
            if similarity >= threshold:
                cluster.append(j)
                clustered.add(j)

        clusters.append(cluster)

    return clusters


def select_representative_claim(
    claims: list[AtomicClaim],
    embeddings: list[list[float]],
    cluster_indices: list[int],
) -> AtomicClaim:
    """
    Select the most representative claim from a cluster.

    Strategy: Select the claim whose embedding is closest to the cluster
    centroid (the mean of all cluster embeddings).

    Args:
        claims: All claims (must be indexable by cluster_indices)
        embeddings: All embeddings (must be indexable by cluster_indices)
        cluster_indices: Indices of claims in this cluster

    Returns:
        The most representative AtomicClaim from the cluster

    Raises:
        IndexError: If cluster_indices contains invalid indices

    Examples:
        >>> claims = [{"content": "A"}, {"content": "B"}, {"content": "C"}]
        >>> embeddings = [[1.0, 0.0], [0.9, 0.1], [0.95, 0.05]]
        >>> rep = select_representative_claim(claims, embeddings, [0, 1, 2])
        >>> # Returns claim closest to centroid
    """
    if len(cluster_indices) == 1:
        return claims[cluster_indices[0]]

    # Compute centroid
    cluster_embeddings = [embeddings[i] for i in cluster_indices]
    centroid = np.mean(cluster_embeddings, axis=0).tolist()

    # Find closest to centroid
    best_idx = cluster_indices[0]
    best_similarity = -1.0

    for idx in cluster_indices:
        similarity = cosine_similarity(embeddings[idx], centroid)
        if similarity > best_similarity:
            best_similarity = similarity
            best_idx = idx

    return claims[best_idx]


def compute_cluster_centroid(
    embeddings: list[list[float]],
    cluster_indices: list[int],
) -> list[float]:
    """
    Compute the centroid (mean vector) of a cluster.

    Args:
        embeddings: All embeddings
        cluster_indices: Indices of embeddings in this cluster

    Returns:
        Centroid vector (same dimension as input embeddings)
    """
    if not cluster_indices:
        return []

    cluster_embeddings = [embeddings[i] for i in cluster_indices]
    return np.mean(cluster_embeddings, axis=0).tolist()


def compute_cluster_compactness(
    embeddings: list[list[float]],
    cluster_indices: list[int],
) -> float:
    """
    Compute the compactness of a cluster.

    Compactness is the average cosine similarity between all pairs
    of embeddings in the cluster. Higher values indicate tighter clusters.

    Args:
        embeddings: All embeddings
        cluster_indices: Indices of embeddings in this cluster

    Returns:
        Compactness score (0.0 to 1.0). Returns 1.0 for single-item clusters.
    """
    n = len(cluster_indices)
    if n <= 1:
        return 1.0

    total_similarity = 0.0
    pair_count = 0

    for i, idx_i in enumerate(cluster_indices):
        for idx_j in cluster_indices[i + 1 :]:
            total_similarity += cosine_similarity(embeddings[idx_i], embeddings[idx_j])
            pair_count += 1

    return total_similarity / pair_count if pair_count > 0 else 1.0
