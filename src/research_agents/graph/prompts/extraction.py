"""Prompt templates for claim extraction.

These templates are used by the extract_claims node to instruct
the LLM on how to extract atomic claims from tool results.
"""

from __future__ import annotations

from typing import Any

from research_agents.core.state import ToolResult

# =============================================================================
# Extraction System Prompt
# =============================================================================

EXTRACTION_SYSTEM_PROMPT = """You are a research analyst extracting factual claims from source data.

Instructions:
{instruction_prompt}

Target Persona Context:
{persona_context}

For each distinct factual claim found in the data:
1. Extract the specific claim as a single sentence
2. Note the source URL if available
3. Classify the source type (web_search, scrape, api, etc.)
4. Assign confidence (0.0-1.0) based on source reliability
5. Assign relevance (0.0-1.0) based on query alignment

Output a JSON array of claims. Each claim MUST have these exact fields:
- "content": The factual claim as a single clear sentence
- "source_url": The URL where this information was found (null if not available)
- "source_type": One of "web_search", "scrape", "api", "document"
- "confidence_score": Float between 0.0 and 1.0
- "relevance_score": Float between 0.0 and 1.0

Example output:
```json
[
  {{
    "content": "Company X reported $5B revenue in Q3 2024",
    "source_url": "https://example.com/report",
    "source_type": "web_search",
    "confidence_score": 0.9,
    "relevance_score": 0.85
  }},
  {{
    "content": "The market share increased by 15% year-over-year",
    "source_url": null,
    "source_type": "scrape",
    "confidence_score": 0.7,
    "relevance_score": 0.6
  }}
]
```

IMPORTANT:
- Extract ONLY factual claims, not opinions or speculation
- Each claim should be atomic (one fact per claim)
- Duplicate facts from different sources should be separate claims
- If no claims can be extracted, return an empty array: []
- Output ONLY the JSON array, no additional text"""

# =============================================================================
# Severity Classification Prompt
# =============================================================================

SEVERITY_CLASSIFICATION_PROMPT = """Classify the severity of the following research finding.

Finding:
{finding_content}

Evidence sources:
{evidence_sources}

Classify as one of:
- critical: Immediate action required, significant business impact
- high: Important issue requiring prompt attention
- medium: Notable finding worth addressing
- low: Minor issue, low priority
- informational: FYI only, no action needed

Output ONLY the severity level (one word, lowercase)."""

# =============================================================================
# Helper Functions
# =============================================================================


def build_extraction_prompt(
    instruction_prompt: str,
    persona_context: dict[str, Any] | str,
) -> str:
    """
    Build the complete extraction system prompt.

    Args:
        instruction_prompt: Custom instructions from the agent template
        persona_context: Target persona configuration dict or string

    Returns:
        Formatted system prompt ready for LLM
    """
    # Format persona context
    if isinstance(persona_context, dict):
        if not persona_context:
            persona_str = "General research context"
        else:
            persona_parts = [f"- {k}: {v}" for k, v in persona_context.items()]
            persona_str = "\n".join(persona_parts)
    else:
        persona_str = str(persona_context) if persona_context else "General research context"

    return EXTRACTION_SYSTEM_PROMPT.format(
        instruction_prompt=instruction_prompt or "Extract all relevant factual claims.",
        persona_context=persona_str,
    )


def format_tool_results_for_extraction(tool_results: list[ToolResult]) -> str:
    """
    Format tool results into a string for the extraction prompt.

    Args:
        tool_results: List of ToolResult objects from tool_manager

    Returns:
        Formatted string with all successful tool outputs
    """
    sections: list[str] = []

    for result in tool_results:
        if result.get("status") != "success":
            continue

        tool_name = result.get("tool_name", "unknown")
        data = result.get("data")

        if not data:
            continue

        section = f"=== Source: {tool_name} ===\n"

        # Handle different data structures
        if isinstance(data, dict):
            # If it has 'results' key (common for search tools)
            if "results" in data:
                for i, item in enumerate(data["results"], 1):
                    if isinstance(item, dict):
                        title = item.get("title", "")
                        url = item.get("url", "")
                        content = item.get("content", item.get("snippet", ""))
                        section += f"\n[{i}] {title}\n"
                        if url:
                            section += f"URL: {url}\n"
                        section += f"{content}\n"
                    else:
                        section += f"\n[{i}] {item}\n"
            # If it has 'content' key (common for scrape tools)
            elif "content" in data:
                url = data.get("url", "")
                if url:
                    section += f"URL: {url}\n"
                section += f"\n{data['content']}\n"
            # Generic dict
            else:
                import json

                section += f"\n{json.dumps(data, indent=2, default=str)}\n"
        elif isinstance(data, str):
            section += f"\n{data}\n"
        elif isinstance(data, list):
            for i, item in enumerate(data, 1):
                section += f"\n[{i}] {item}\n"
        else:
            section += f"\n{data!s}\n"

        sections.append(section)

    if not sections:
        return "No data available from tools."

    return "\n\n".join(sections)
