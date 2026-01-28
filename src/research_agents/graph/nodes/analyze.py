"""Analyze node for the research pipeline.

Enriches extracted claims with NLP analysis (sentiment, NER, emotion).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from research_agents.core.state import ResearchState

logger = logging.getLogger(__name__)


async def analyze_claims(state: ResearchState) -> dict[str, Any]:
    """
    Enrich extracted claims with NLP analysis.

    This node:
    1. Checks which analysis models are configured
    2. Runs each analyzer on all claims
    3. Updates claims with analysis results

    Args:
        state: Current pipeline state with extracted claims

    Returns:
        State update with enriched claims
    """
    analysis_models = state.get("analysis_models", [])
    claims = state.get("extracted_claims", [])

    # Skip if no analyzers configured or no claims
    if not analysis_models:
        logger.debug("No analysis models configured, skipping analysis")
        return {}

    if not claims:
        logger.debug("No claims to analyze")
        return {}

    logger.info(f"Analyzing {len(claims)} claims with {len(analysis_models)} models")

    try:
        from research_agents.analysis.base import AnalysisType
        from research_agents.analysis.registry import AnalysisRegistry

        registry = AnalysisRegistry.get_instance()

        # Prepare claims for batch analysis
        texts = [claim["content"] for claim in claims]
        enriched_claims = [dict(claim) for claim in claims]

        # Initialize analysis fields
        for claim in enriched_claims:
            if "sentiment" not in claim:
                claim["sentiment"] = None
            if "entities" not in claim:
                claim["entities"] = None
            if "emotions" not in claim:
                claim["emotions"] = None

        # Run each analyzer
        for model_name in analysis_models:
            try:
                if not registry.is_registered(model_name):
                    logger.warning(f"Analyzer not registered: {model_name}")
                    continue

                analyzer = registry.get_analyzer(model_name)

                if not await analyzer.is_available():
                    logger.warning(f"Analyzer {model_name} not available, skipping")
                    continue

                logger.debug(f"Running analyzer: {model_name}")
                results = await analyzer.analyze_batch(texts)

                # Update claims with results
                for claim, result in zip(enriched_claims, results):
                    if result.error:
                        logger.warning(f"Analysis error for {model_name}: {result.error}")
                        continue

                    if result.analysis_type == AnalysisType.SENTIMENT:
                        claim["sentiment"] = result.data
                    elif result.analysis_type == AnalysisType.NER:
                        claim["entities"] = result.data.get("entities", [])
                    elif result.analysis_type == AnalysisType.EMOTION:
                        claim["emotions"] = result.data

            except KeyError:
                logger.warning(f"Analyzer not found: {model_name}")
            except Exception as e:
                logger.error(f"Analyzer {model_name} failed: {e}")

        logger.info(f"Analysis complete, enriched {len(enriched_claims)} claims")

        # Return as a replacement (not accumulation)
        return {"extracted_claims": enriched_claims}

    except ImportError:
        logger.warning("Analysis module not available, skipping")
        return {}
    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        return {
            "errors": [
                {
                    "phase": "analyze",
                    "error_type": type(e).__name__,
                    "message": str(e),
                }
            ]
        }
