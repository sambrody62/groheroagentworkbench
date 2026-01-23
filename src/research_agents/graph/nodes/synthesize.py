"""Synthesize findings node - Clustering and scoring of claims.

This node groups similar claims into clusters and generates
synthesized findings with confidence scores and severity levels.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

import numpy as np

from research_agents.core.exceptions import EmbeddingError, MaxRetriesExceededError
from research_agents.core.retry import retry_embedding
from research_agents.core.state import AtomicClaim, ResearchState, SynthesizedFinding
from research_agents.graph.prompts.extraction import SEVERITY_CLASSIFICATION_PROMPT
from research_agents.providers.base import LLMMessage
from research_agents.providers.registry import ProviderRegistry, register_default_providers

logger = logging.getLogger(__name__)

# Default clustering threshold
DEFAULT_SIMILARITY_THRESHOLD = 0.85


@retry_embedding
async def _generate_embeddings(
    texts: list[str],
    embedding_model: str,
) -> list[list[float]]:
    """
    Generate embeddings for a list of texts.

    Args:
        texts: List of text strings to embed
        embedding_model: Model spec (e.g., "openai/text-embedding-3-small")

    Returns:
        List of embedding vectors

    Raises:
        EmbeddingError: On embedding generation failure
    """
    register_default_providers()
    registry = ProviderRegistry.get_instance()

    # Parse provider/model from embedding_model spec
    provider, model = embedding_model.split("/", 1) if "/" in embedding_model else ("unknown", embedding_model)

    try:
        embedder = registry.get_embedding(embedding_model)
    except (KeyError, ValueError) as e:
        raise EmbeddingError(
            f"Failed to get embedding provider: {e}",
            provider=provider,
            model=model,
        ) from e

    try:
        response = await embedder.embed_batch(texts)
        return response.embeddings
    except Exception as e:
        raise EmbeddingError(
            f"Embedding generation failed: {e}",
            provider=provider,
            model=model,
        ) from e


def _cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    Args:
        vec1: First embedding vector
        vec2: Second embedding vector

    Returns:
        Cosine similarity score (0.0 to 1.0)
    """
    a = np.array(vec1)
    b = np.array(vec2)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _cluster_by_similarity(
    embeddings: list[list[float]],
    threshold: float,
) -> list[list[int]]:
    """
    Cluster embeddings by cosine similarity using agglomerative approach.

    Args:
        embeddings: List of embedding vectors
        threshold: Minimum similarity to be in same cluster

    Returns:
        List of clusters, each containing indices into original list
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

            similarity = _cosine_similarity(embeddings[i], embeddings[j])
            if similarity >= threshold:
                cluster.append(j)
                clustered.add(j)

        clusters.append(cluster)

    return clusters


def _select_representative_claim(
    claims: list[AtomicClaim],
    embeddings: list[list[float]],
    cluster_indices: list[int],
) -> AtomicClaim:
    """
    Select the most representative claim from a cluster.

    Strategy: Select the claim closest to the cluster centroid.

    Args:
        claims: All claims
        embeddings: All embeddings
        cluster_indices: Indices of claims in this cluster

    Returns:
        Most representative AtomicClaim
    """
    if len(cluster_indices) == 1:
        return claims[cluster_indices[0]]

    # Compute centroid
    cluster_embeddings = [embeddings[i] for i in cluster_indices]
    centroid = np.mean(cluster_embeddings, axis=0).tolist()

    # Find closest to centroid
    best_idx = cluster_indices[0]
    best_similarity = 0.0

    for idx in cluster_indices:
        similarity = _cosine_similarity(embeddings[idx], centroid)
        if similarity > best_similarity:
            best_similarity = similarity
            best_idx = idx

    return claims[best_idx]


def _calculate_cluster_confidence(
    claims: list[AtomicClaim],
    cluster_indices: list[int],
    source_weights: dict[str, float],
) -> float:
    """
    Calculate weighted confidence score for a cluster.

    Args:
        claims: All claims
        cluster_indices: Indices of claims in this cluster
        source_weights: Weights by source type

    Returns:
        Weighted average confidence (0.0 to 1.0)
    """
    cluster_claims = [claims[i] for i in cluster_indices]

    total_weight = 0.0
    weighted_sum = 0.0

    for claim in cluster_claims:
        source_type = claim.get("source_type", "unknown")
        weight = source_weights.get(source_type, 1.0)
        confidence = claim.get("confidence_score", 0.5)

        weighted_sum += confidence * weight
        total_weight += weight

    if total_weight == 0:
        return 0.5

    return weighted_sum / total_weight


async def _classify_severity(
    finding_content: str,
    evidence_sources: list[str],
    llm_provider: str,
    llm_model: str,
) -> str:
    """
    Classify severity of a finding using LLM.

    Args:
        finding_content: Description of the finding
        evidence_sources: List of source URLs/references
        llm_provider: LLM provider name
        llm_model: LLM model name

    Returns:
        Severity level: critical, high, medium, low, or informational
    """
    register_default_providers()
    registry = ProviderRegistry.get_instance()

    try:
        llm = registry.get_llm(llm_provider, llm_model)
    except KeyError:
        logger.warning("LLM not available for severity classification, defaulting to medium")
        return "medium"

    prompt = SEVERITY_CLASSIFICATION_PROMPT.format(
        finding_content=finding_content,
        evidence_sources="\n".join(f"- {s}" for s in evidence_sources)
        if evidence_sources
        else "No sources",
    )

    messages = [LLMMessage(role="user", content=prompt)]

    try:
        response = await llm.generate(messages, temperature=0.0, max_tokens=10)
        severity = response.content.strip().lower()

        # Validate severity
        valid_severities = {"critical", "high", "medium", "low", "informational"}
        if severity in valid_severities:
            return severity

        logger.warning(f"Invalid severity '{severity}', defaulting to medium")
        return "medium"

    except Exception as e:
        logger.warning(f"Severity classification failed: {e}, defaulting to medium")
        return "medium"


def _extract_evidence_sources(
    claims: list[AtomicClaim],
    cluster_indices: list[int],
) -> list[str]:
    """
    Extract unique source URLs from cluster claims.

    Args:
        claims: All claims
        cluster_indices: Indices of claims in this cluster

    Returns:
        List of unique source URLs
    """
    sources: set[str] = set()

    for idx in cluster_indices:
        claim = claims[idx]
        source_url = claim.get("source_url")
        if source_url:
            sources.add(source_url)

    return list(sources)


async def synthesize_findings(state: ResearchState) -> dict[str, Any]:
    """
    Cluster claims and generate synthesized findings.

    This node:
    1. Generates embeddings for all claims
    2. Clusters claims by semantic similarity
    3. For each cluster:
       - Selects representative claim
       - Calculates frequency and confidence scores
       - Classifies severity
       - Aggregates evidence sources
    4. Optionally merges with previous_run_findings
    5. Sorts by severity and confidence

    Args:
        state: Current ResearchState with extracted_claims

    Returns:
        State updates with synthesized_findings and current_phase
    """
    extracted_claims = state.get("extracted_claims", [])
    embedding_model = state.get("embedding_model", "openai/text-embedding-3-small")
    llm_provider = state.get("llm_provider", "openai")
    llm_model = state.get("llm_model", "gpt-4o")
    clustering_config = state.get("clustering_config", {})
    source_weights = state.get("source_weights", {})
    cross_run_context = state.get("cross_run_context", "none")
    previous_run_findings = state.get("previous_run_findings", [])

    similarity_threshold = clustering_config.get(
        "similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD
    )

    logger.info(f"Synthesize findings: processing {len(extracted_claims)} claims")

    if not extracted_claims:
        logger.warning("No claims to synthesize")
        return {
            "synthesized_findings": [],
            "current_phase": "complete",
        }

    # Extract claim contents for embedding
    claim_contents = [c.get("content", "") for c in extracted_claims]

    # Generate embeddings
    try:
        embeddings = await _generate_embeddings(claim_contents, embedding_model)
    except (EmbeddingError, MaxRetriesExceededError) as e:
        logger.error(f"Embedding generation failed: {e}")
        return {
            "synthesized_findings": [],
            "current_phase": "complete",
            "errors": [
                {
                    "type": "embedding_failed",
                    "message": str(e),
                    "embedding_model": embedding_model,
                }
            ],
        }

    # Cluster claims
    clusters = _cluster_by_similarity(embeddings, similarity_threshold)
    logger.info(f"Created {len(clusters)} clusters from {len(extracted_claims)} claims")

    # Generate findings from clusters
    findings: list[SynthesizedFinding] = []
    max_cluster_size = max(len(c) for c in clusters) if clusters else 1

    for cluster_indices in clusters:
        cluster_id = str(uuid.uuid4())[:8]

        # Get representative claim
        representative = _select_representative_claim(extracted_claims, embeddings, cluster_indices)

        # Calculate scores
        frequency_score = len(cluster_indices) / max_cluster_size
        confidence_score = _calculate_cluster_confidence(
            extracted_claims, cluster_indices, source_weights
        )

        # Extract evidence
        evidence_sources = _extract_evidence_sources(extracted_claims, cluster_indices)

        # Build finding content for severity classification
        finding_content = representative.get("content", "")

        # Classify severity
        severity = await _classify_severity(
            finding_content,
            evidence_sources,
            llm_provider,
            llm_model,
        )

        # Create finding
        finding = SynthesizedFinding(
            title=finding_content[:100] + ("..." if len(finding_content) > 100 else ""),
            description=finding_content,
            frequency_score=frequency_score,
            severity=severity,  # type: ignore[typeddict-item]
            confidence_score=confidence_score,
            evidence_sources=evidence_sources,
            cluster_id=cluster_id,
        )
        findings.append(finding)

    # Handle cross-run context
    if cross_run_context == "full" and previous_run_findings:
        logger.info(f"Merging with {len(previous_run_findings)} previous findings")
        # TODO: Implement proper merging with embedding-based deduplication
        # For now, just append (Phase 5 will implement this properly)
        pass

    # Sort by severity (critical > high > medium > low > informational), then confidence
    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "informational": 4}
    findings.sort(
        key=lambda f: (
            severity_order.get(f.get("severity", "medium"), 2),
            -f.get("confidence_score", 0),
        )
    )

    logger.info(f"Synthesized {len(findings)} findings")

    return {
        "synthesized_findings": findings,
        "current_phase": "complete",
    }
