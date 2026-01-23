"""Prompt templates for LLM interactions.

Templates use Python string formatting for variable interpolation.
Each template is designed for a specific pipeline stage.

Available templates:
- EXTRACTION_SYSTEM_PROMPT: System prompt for claim extraction
- SEVERITY_CLASSIFICATION_PROMPT: Prompt for severity classification
"""

from .extraction import (
    EXTRACTION_SYSTEM_PROMPT,
    SEVERITY_CLASSIFICATION_PROMPT,
    build_extraction_prompt,
    format_tool_results_for_extraction,
)

__all__ = [
    "EXTRACTION_SYSTEM_PROMPT",
    "SEVERITY_CLASSIFICATION_PROMPT",
    "build_extraction_prompt",
    "format_tool_results_for_extraction",
]
