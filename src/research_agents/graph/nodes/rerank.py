"""Rerank node for the research pipeline.

Reranks extracted claims using a configured reranker model
to improve relevance scoring.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from research_agents.core.state import ResearchState

logger = logging.getLogger(__name__)


async def rerank_claims(state: ResearchState) -> dict[str, Any]:
    """
    Rerank extracted claims using a reranker model.

    This node:
    1. Checks if a reranker model is configured
    2. Reranks claims by relevance to the target query
    3. Updates relevance scores based on reranking

    Args:
        state: Current pipeline state with extracted claims

    Returns:
        State update with reranked claims
    """
    reranker_model = state.get("reranker_model")
    claims = state.get("extracted_claims", [])

    # Skip if no reranker configured or no claims
    if not reranker_model:
        logger.debug("No reranker model configured, skipping rerank")
        return {}

    if not claims:
        logger.debug("No claims to rerank")
        return {}

    logger.info(f"Reranking {len(claims)} claims with {reranker_model}")

    try:
        from research_agents.providers.registry import ProviderRegistry

        registry = ProviderRegistry.get_instance()
        reranker = registry.get_reranker(reranker_model)

        # Check if reranker is available
        if not await reranker.is_available():
            logger.warning(f"Reranker {reranker_model} not available, skipping")
            return {}

        # Extract claim contents for reranking
        query = state.get("target_query", "")
        documents = [claim["content"] for claim in claims]

        # Perform reranking
        result = await reranker.rerank(
            query=query,
            documents=documents,
            top_k=None,  # Keep all claims, just reorder
        )

        # Build index -> new score mapping
        score_map = {doc.index: doc.relevance_score for doc in result.documents}

        # Update claims with new relevance scores
        reranked_claims = []
        for i, claim in enumerate(claims):
            updated_claim = dict(claim)
            if i in score_map:
                # Blend original and rerank scores (weighted average)
                original_score = claim.get("relevance_score", 0.5)
                rerank_score = score_map[i]
                updated_claim["relevance_score"] = 0.3 * original_score + 0.7 * rerank_score
            reranked_claims.append(updated_claim)

        # Sort by new relevance score
        reranked_claims.sort(
            key=lambda x: float(x.get("relevance_score", 0)),  # type: ignore[arg-type]
            reverse=True,
        )

        logger.info(f"Reranking complete, updated {len(reranked_claims)} claims")

        # Return as a replacement (not accumulation)
        return {"extracted_claims": reranked_claims}

    except KeyError as e:
        logger.warning(f"Reranker not registered: {e}")
        return {}
    except Exception as e:
        logger.error(f"Reranking failed: {e}", exc_info=True)
        return {
            "errors": [
                {
                    "phase": "rerank",
                    "error_type": type(e).__name__,
                    "message": str(e),
                }
            ]
        }
