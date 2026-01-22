"""Unit tests for core modules."""

from __future__ import annotations

import pytest

from research_agents.core.config import get_settings
from research_agents.core.exceptions import (
    LLMError,
    MaxRetriesExceededError,
    ResearchAgentError,
    ToolExecutionError,
)
from research_agents.core.retry import retry_async, retry_sync
from research_agents.core.state import (
    AtomicClaim,
    SynthesizedFinding,
    ToolResult,
    create_initial_state,
)


class TestExceptions:
    """Tests for exception hierarchy."""

    def test_base_exception_has_message(self):
        """Base exception stores message and details."""
        exc = ResearchAgentError("test error", details={"key": "value"})
        assert exc.message == "test error"
        assert exc.details == {"key": "value"}

    def test_llm_error_has_provider_info(self):
        """LLMError stores provider and model info."""
        exc = LLMError(
            "API rate limited",
            provider="openai",
            model="gpt-4o",
            is_retryable=True,
        )
        assert exc.provider == "openai"
        assert exc.model == "gpt-4o"
        assert exc.is_retryable is True

    def test_tool_execution_error(self):
        """ToolExecutionError stores tool name."""
        exc = ToolExecutionError(
            "Connection timeout",
            tool_name="tavily_search",
            is_retryable=True,
        )
        assert exc.tool_name == "tavily_search"
        assert exc.is_retryable is True

    def test_max_retries_exceeded_error(self):
        """MaxRetriesExceededError stores retry info."""
        original = ValueError("original error")
        exc = MaxRetriesExceededError(
            "Operation failed",
            operation="test_op",
            max_retries=3,
            last_error=original,
        )
        assert exc.operation == "test_op"
        assert exc.max_retries == 3
        assert exc.last_error is original


class TestConfig:
    """Tests for configuration loading."""

    def test_settings_loads_from_env(self, mock_env_vars):
        """Settings loads values from environment variables."""
        # Clear the cache to force reload
        get_settings.cache_clear()

        settings = get_settings()
        assert settings.supabase_url == "https://test-project.supabase.co"
        assert settings.get_supabase_key() == "test-key-for-testing-only"
        assert settings.get_openai_key() == "sk-test-key"

    def test_settings_has_defaults(self, mock_env_vars):
        """Settings has sensible defaults."""
        get_settings.cache_clear()

        settings = get_settings()
        assert settings.default_llm_provider == "openai"
        assert settings.default_llm_model == "gpt-4o"
        assert settings.max_tool_retries == 2
        assert settings.max_llm_retries == 3

    def test_settings_singleton(self, mock_env_vars):
        """get_settings returns cached instance."""
        get_settings.cache_clear()

        settings1 = get_settings()
        settings2 = get_settings()
        assert settings1 is settings2


class TestState:
    """Tests for state types."""

    def test_tool_result_structure(self):
        """ToolResult has correct fields."""
        result: ToolResult = {
            "tool_name": "tavily_search",
            "status": "success",
            "data": {"results": []},
            "error": None,
            "duration_ms": 1234,
        }
        assert result["tool_name"] == "tavily_search"
        assert result["status"] == "success"

    def test_atomic_claim_structure(self):
        """AtomicClaim has correct fields."""
        claim: AtomicClaim = {
            "content": "Test claim content",
            "source_url": "https://example.com",
            "source_type": "reddit",
            "confidence_score": 0.85,
            "relevance_score": 0.92,
        }
        assert claim["confidence_score"] == 0.85

    def test_synthesized_finding_structure(self):
        """SynthesizedFinding has correct fields."""
        finding: SynthesizedFinding = {
            "title": "Key Finding",
            "description": "Description of finding",
            "frequency_score": 3.5,
            "severity": "high",
            "confidence_score": 0.88,
            "evidence_sources": ["source1", "source2"],
            "cluster_id": "cluster-abc",
        }
        assert finding["severity"] == "high"

    def test_create_initial_state(
        self, sample_run_id, sample_template_id, sample_instruction_prompt, sample_enabled_tools
    ):
        """create_initial_state produces valid state."""
        state = create_initial_state(
            run_id=sample_run_id,
            template_id=sample_template_id,
            target_query="What are competitors doing?",
            instruction_prompt=sample_instruction_prompt,
            enabled_tools=sample_enabled_tools,
            is_test_mode=True,
        )

        assert state["run_id"] == sample_run_id
        assert state["template_id"] == sample_template_id
        assert state["is_test_mode"] is True
        assert state["current_phase"] == "tool_execution"
        assert state["enabled_tools"] == sample_enabled_tools
        assert state["pending_tools"] == sample_enabled_tools
        assert state["tool_results"] == []
        assert state["errors"] == []

    def test_create_initial_state_with_defaults(
        self, sample_run_id, sample_template_id, sample_instruction_prompt, sample_enabled_tools
    ):
        """create_initial_state has sensible defaults."""
        state = create_initial_state(
            run_id=sample_run_id,
            template_id=sample_template_id,
            target_query="Query",
            instruction_prompt=sample_instruction_prompt,
            enabled_tools=sample_enabled_tools,
        )

        assert state["is_test_mode"] is False
        assert state["cross_run_context"] == "none"
        assert state["llm_provider"] == "openai"
        assert state["llm_model"] == "gpt-4o"
        assert state["clustering_config"]["similarity_threshold"] == 0.85


class TestRetry:
    """Tests for retry decorators."""

    @pytest.mark.asyncio
    async def test_retry_async_succeeds_first_try(self):
        """Async retry returns immediately on success."""
        call_count = 0

        @retry_async(max_retries=3)
        async def succeed_immediately():
            nonlocal call_count
            call_count += 1
            return "success"

        result = await succeed_immediately()
        assert result == "success"
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_retry_async_retries_on_failure(self):
        """Async retry retries on failure."""
        call_count = 0

        @retry_async(max_retries=3, base_delay=0.01)
        async def fail_twice():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("temporary failure")
            return "success"

        result = await fail_twice()
        assert result == "success"
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_retry_async_raises_after_max_retries(self):
        """Async retry raises MaxRetriesExceededError after exhausting retries."""

        @retry_async(max_retries=2, base_delay=0.01, operation_name="test_op")
        async def always_fail():
            raise ValueError("permanent failure")

        with pytest.raises(MaxRetriesExceededError) as exc_info:
            await always_fail()

        assert exc_info.value.operation == "test_op"
        assert exc_info.value.max_retries == 2

    @pytest.mark.asyncio
    async def test_retry_async_respects_is_retryable(self):
        """Async retry stops immediately for non-retryable errors."""
        call_count = 0

        @retry_async(max_retries=3, base_delay=0.01)
        async def non_retryable_error():
            nonlocal call_count
            call_count += 1
            raise LLMError(
                "Invalid API key",
                provider="openai",
                model="gpt-4o",
                is_retryable=False,
            )

        with pytest.raises(LLMError):
            await non_retryable_error()

        assert call_count == 1  # No retries for non-retryable

    def test_retry_sync_succeeds_first_try(self):
        """Sync retry returns immediately on success."""
        call_count = 0

        @retry_sync(max_retries=3)
        def succeed_immediately():
            nonlocal call_count
            call_count += 1
            return "success"

        result = succeed_immediately()
        assert result == "success"
        assert call_count == 1

    def test_retry_sync_retries_on_failure(self):
        """Sync retry retries on failure."""
        call_count = 0

        @retry_sync(max_retries=3, base_delay=0.01)
        def fail_twice():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("temporary failure")
            return "success"

        result = fail_twice()
        assert result == "success"
        assert call_count == 3
