"""Extract claims node - LLM-based claim extraction from tool results.

This node uses the configured LLM to extract atomic factual claims
from the accumulated tool results.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from research_agents.core.exceptions import LLMError
from research_agents.core.retry import retry_llm
from research_agents.core.state import AtomicClaim, ResearchState
from research_agents.graph.prompts import (
    build_extraction_prompt,
    format_tool_results_for_extraction,
)
from research_agents.providers.base import LLMMessage
from research_agents.providers.registry import ProviderRegistry, register_default_providers

logger = logging.getLogger(__name__)

# Minimum confidence threshold for claims
MIN_CONFIDENCE_THRESHOLD = 0.3


def _parse_claims_from_response(content: str) -> list[AtomicClaim]:
    """
    Parse LLM response into AtomicClaim objects.

    Handles JSON extraction from markdown code blocks or raw JSON.

    Args:
        content: Raw LLM response content

    Returns:
        List of validated AtomicClaim objects

    Raises:
        ValueError: If JSON parsing fails
    """
    # Try to extract JSON from markdown code block
    json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
    json_str = json_match.group(1).strip() if json_match else content.strip()

    # Parse JSON
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON: {e}") from e

    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array, got {type(data).__name__}")

    # Validate and convert to AtomicClaim
    claims: list[AtomicClaim] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            logger.warning(f"Claim {i}: Expected dict, got {type(item).__name__}, skipping")
            continue

        # Validate required fields
        content_val = item.get("content")
        if not content_val or not isinstance(content_val, str):
            logger.warning(f"Claim {i}: Missing or invalid 'content', skipping")
            continue

        # Get optional fields with defaults
        source_url = item.get("source_url")
        source_type = item.get("source_type", "unknown")
        confidence_score = item.get("confidence_score", 0.5)
        relevance_score = item.get("relevance_score", 0.5)

        # Type coercion and validation
        if not isinstance(source_type, str):
            source_type = "unknown"

        try:
            confidence_score = float(confidence_score)
            confidence_score = max(0.0, min(1.0, confidence_score))
        except (TypeError, ValueError):
            confidence_score = 0.5

        try:
            relevance_score = float(relevance_score)
            relevance_score = max(0.0, min(1.0, relevance_score))
        except (TypeError, ValueError):
            relevance_score = 0.5

        # Filter by minimum confidence
        if confidence_score < MIN_CONFIDENCE_THRESHOLD:
            logger.debug(
                f"Claim {i}: Confidence {confidence_score} below threshold "
                f"{MIN_CONFIDENCE_THRESHOLD}, skipping"
            )
            continue

        claim = AtomicClaim(
            content=content_val.strip(),
            source_url=source_url if isinstance(source_url, str) else None,
            source_type=source_type,
            confidence_score=confidence_score,
            relevance_score=relevance_score,
        )
        claims.append(claim)

    return claims


@retry_llm
async def _call_llm_for_extraction(
    llm_provider: str,
    llm_model: str,
    system_prompt: str,
    user_content: str,
) -> str:
    """
    Call LLM with retry support.

    Args:
        llm_provider: Provider name (e.g., "openai")
        llm_model: Model name (e.g., "gpt-4o")
        system_prompt: Formatted extraction system prompt
        user_content: Formatted tool results

    Returns:
        LLM response content

    Raises:
        LLMError: On API errors (retried by decorator)
    """
    # Ensure providers are registered
    register_default_providers()
    registry = ProviderRegistry.get_instance()

    try:
        llm = registry.get_llm(llm_provider, llm_model)
    except KeyError as e:
        raise LLMError(
            f"Failed to get LLM provider: {e}",
            provider=llm_provider,
            model=llm_model,
        ) from e

    messages = [
        LLMMessage(role="system", content=system_prompt),
        LLMMessage(role="user", content=user_content),
    ]

    try:
        response = await llm.generate(
            messages,
            temperature=0.1,  # Low temperature for consistent extraction
            max_tokens=4096,
        )
        return response.content
    except Exception as e:
        raise LLMError(
            f"LLM call failed: {e}",
            provider=llm_provider,
            model=llm_model,
        ) from e


async def extract_claims(state: ResearchState) -> dict[str, Any]:
    """
    Extract atomic claims from successful tool results.

    This node:
    1. Filters tool_results for successful ones
    2. Formats results into extraction prompt
    3. Calls LLM to extract claims
    4. Parses and validates claims
    5. Updates state with extracted_claims

    Args:
        state: Current ResearchState with tool_results

    Returns:
        State updates with extracted_claims and current_phase

    Note:
        If no successful tool results, returns empty claims list
        and proceeds to synthesis (which will handle the empty case).
    """
    tool_results = state.get("tool_results", [])
    instruction_prompt = state.get("instruction_prompt", "")
    target_persona = state.get("target_persona", {})
    llm_provider = state.get("llm_provider", "openai")
    llm_model = state.get("llm_model", "gpt-4o")

    logger.info(f"Extract claims: processing {len(tool_results)} tool results")

    # Filter for successful results
    successful_results = [r for r in tool_results if r.get("status") == "success"]

    if not successful_results:
        logger.warning("No successful tool results to extract claims from")
        return {
            "extracted_claims": [],
            "current_phase": "synthesis",
        }

    # Format inputs for LLM
    system_prompt = build_extraction_prompt(instruction_prompt, target_persona)
    user_content = format_tool_results_for_extraction(successful_results)

    logger.debug(f"Extraction prompt length: {len(system_prompt)} chars")
    logger.debug(f"Tool results content length: {len(user_content)} chars")

    # Call LLM for extraction
    try:
        response_content = await _call_llm_for_extraction(
            llm_provider,
            llm_model,
            system_prompt,
            user_content,
        )
    except Exception as e:
        logger.exception(f"LLM extraction failed: {e}")
        return {
            "extracted_claims": [],
            "current_phase": "synthesis",
            "errors": [
                {
                    "type": "extraction_failed",
                    "message": str(e),
                    "llm_provider": llm_provider,
                    "llm_model": llm_model,
                }
            ],
        }

    # Parse claims from response
    try:
        claims = _parse_claims_from_response(response_content)
    except ValueError as e:
        logger.error(f"Failed to parse claims: {e}")
        return {
            "extracted_claims": [],
            "current_phase": "synthesis",
            "errors": [
                {
                    "type": "claim_parsing_failed",
                    "message": str(e),
                    "response_preview": response_content[:500],
                }
            ],
        }

    logger.info(f"Extracted {len(claims)} claims from tool results")

    return {
        "extracted_claims": claims,
        "current_phase": "synthesis",
    }
