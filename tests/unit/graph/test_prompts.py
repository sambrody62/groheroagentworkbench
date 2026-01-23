"""Tests for prompt templates."""

from __future__ import annotations

from research_agents.core.state import ToolResult
from research_agents.graph.prompts.extraction import (
    EXTRACTION_SYSTEM_PROMPT,
    build_extraction_prompt,
    format_tool_results_for_extraction,
)


class TestBuildExtractionPrompt:
    """Tests for build_extraction_prompt function."""

    def test_basic_prompt_building(self) -> None:
        """Should build prompt with basic inputs."""
        prompt = build_extraction_prompt(
            instruction_prompt="Extract competitor information",
            persona_context={"industry": "tech", "focus": "enterprise"},
        )

        assert "Extract competitor information" in prompt
        assert "industry: tech" in prompt
        assert "focus: enterprise" in prompt

    def test_handles_empty_persona(self) -> None:
        """Should handle empty persona context."""
        prompt = build_extraction_prompt(
            instruction_prompt="Test prompt",
            persona_context={},
        )

        assert "Test prompt" in prompt
        assert "General research context" in prompt

    def test_handles_string_persona(self) -> None:
        """Should handle string persona context."""
        prompt = build_extraction_prompt(
            instruction_prompt="Test prompt",
            persona_context="Enterprise software buyer",
        )

        assert "Enterprise software buyer" in prompt

    def test_handles_none_instruction(self) -> None:
        """Should provide default for empty instruction."""
        prompt = build_extraction_prompt(
            instruction_prompt="",
            persona_context={},
        )

        # Should have the default extraction instruction
        assert "Extract all relevant factual claims" in prompt

    def test_includes_json_format_instructions(self) -> None:
        """Should include JSON output format instructions."""
        prompt = build_extraction_prompt(
            instruction_prompt="Test",
            persona_context={},
        )

        assert "JSON" in prompt
        assert "content" in prompt
        assert "confidence_score" in prompt
        assert "relevance_score" in prompt


class TestFormatToolResultsForExtraction:
    """Tests for format_tool_results_for_extraction function."""

    def test_formats_successful_results(self) -> None:
        """Should format successful tool results."""
        results = [
            ToolResult(
                tool_name="tavily_search",
                status="success",
                data={
                    "results": [
                        {
                            "title": "Test Result",
                            "url": "https://example.com",
                            "content": "This is test content",
                        }
                    ]
                },
                error=None,
                duration_ms=100,
            )
        ]

        formatted = format_tool_results_for_extraction(results)

        assert "tavily_search" in formatted
        assert "Test Result" in formatted
        assert "https://example.com" in formatted
        assert "This is test content" in formatted

    def test_skips_failed_results(self) -> None:
        """Should skip failed tool results."""
        results = [
            ToolResult(
                tool_name="tavily_search",
                status="failed",
                data=None,
                error="API error",
                duration_ms=100,
            ),
            ToolResult(
                tool_name="firecrawl_scrape",
                status="success",
                data={"content": "Scraped content"},
                error=None,
                duration_ms=150,
            ),
        ]

        formatted = format_tool_results_for_extraction(results)

        assert "tavily_search" not in formatted
        assert "firecrawl_scrape" in formatted
        assert "Scraped content" in formatted

    def test_handles_scrape_content_format(self) -> None:
        """Should format scrape tool content correctly."""
        results = [
            ToolResult(
                tool_name="firecrawl_scrape",
                status="success",
                data={
                    "url": "https://example.com/page",
                    "content": "Full page content here",
                },
                error=None,
                duration_ms=200,
            )
        ]

        formatted = format_tool_results_for_extraction(results)

        assert "firecrawl_scrape" in formatted
        assert "https://example.com/page" in formatted
        assert "Full page content here" in formatted

    def test_handles_empty_results(self) -> None:
        """Should handle empty results list."""
        formatted = format_tool_results_for_extraction([])

        assert "No data available" in formatted

    def test_handles_results_without_data(self) -> None:
        """Should handle results with None data."""
        results = [
            ToolResult(
                tool_name="tavily_search",
                status="success",
                data=None,
                error=None,
                duration_ms=100,
            )
        ]

        formatted = format_tool_results_for_extraction(results)

        # Should not crash, might have minimal output
        assert isinstance(formatted, str)

    def test_handles_list_data(self) -> None:
        """Should format list data correctly."""
        results = [
            ToolResult(
                tool_name="custom_tool",
                status="success",
                data=["Item 1", "Item 2", "Item 3"],
                error=None,
                duration_ms=100,
            )
        ]

        formatted = format_tool_results_for_extraction(results)

        assert "Item 1" in formatted
        assert "Item 2" in formatted
        assert "Item 3" in formatted

    def test_handles_multiple_search_results(self) -> None:
        """Should format multiple search results."""
        results = [
            ToolResult(
                tool_name="tavily_search",
                status="success",
                data={
                    "results": [
                        {"title": "Result 1", "url": "https://a.com", "content": "Content 1"},
                        {"title": "Result 2", "url": "https://b.com", "content": "Content 2"},
                    ]
                },
                error=None,
                duration_ms=100,
            )
        ]

        formatted = format_tool_results_for_extraction(results)

        assert "Result 1" in formatted
        assert "Result 2" in formatted
        assert "https://a.com" in formatted
        assert "https://b.com" in formatted


class TestExtractionSystemPrompt:
    """Tests for EXTRACTION_SYSTEM_PROMPT template."""

    def test_template_has_placeholders(self) -> None:
        """Template should have required placeholders."""
        assert "{instruction_prompt}" in EXTRACTION_SYSTEM_PROMPT
        assert "{persona_context}" in EXTRACTION_SYSTEM_PROMPT

    def test_template_has_json_format(self) -> None:
        """Template should specify JSON output format."""
        assert "JSON" in EXTRACTION_SYSTEM_PROMPT
        assert "content" in EXTRACTION_SYSTEM_PROMPT
        assert "source_url" in EXTRACTION_SYSTEM_PROMPT
        assert "source_type" in EXTRACTION_SYSTEM_PROMPT
        assert "confidence_score" in EXTRACTION_SYSTEM_PROMPT
        assert "relevance_score" in EXTRACTION_SYSTEM_PROMPT

    def test_template_has_scoring_instructions(self) -> None:
        """Template should have scoring guidance."""
        assert "0.0" in EXTRACTION_SYSTEM_PROMPT or "0" in EXTRACTION_SYSTEM_PROMPT
        assert "1.0" in EXTRACTION_SYSTEM_PROMPT or "1" in EXTRACTION_SYSTEM_PROMPT
