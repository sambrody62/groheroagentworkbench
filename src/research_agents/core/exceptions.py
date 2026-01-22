"""Custom exception hierarchy for the research pipeline."""

from __future__ import annotations

from typing import Any


class ResearchAgentError(Exception):
    """Base exception for all research agent errors."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


# --- Provider Errors ---


class ProviderError(ResearchAgentError):
    """Base for all provider-related errors."""

    pass


class LLMError(ProviderError):
    """Error during LLM API call."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model: str,
        is_retryable: bool = True,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message, details=details)
        self.provider = provider
        self.model = model
        self.is_retryable = is_retryable


class EmbeddingError(ProviderError):
    """Error during embedding generation."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model: str,
        is_retryable: bool = True,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message, details=details)
        self.provider = provider
        self.model = model
        self.is_retryable = is_retryable


# --- Tool Errors ---


class ToolError(ResearchAgentError):
    """Base for all tool-related errors."""

    pass


class ToolExecutionError(ToolError):
    """Error during tool execution."""

    def __init__(
        self,
        message: str,
        *,
        tool_name: str,
        is_retryable: bool = True,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message, details=details)
        self.tool_name = tool_name
        self.is_retryable = is_retryable


class ToolNotFoundError(ToolError):
    """Requested tool not registered."""

    def __init__(self, tool_name: str):
        super().__init__(f"Tool not found: {tool_name}")
        self.tool_name = tool_name


class MockDataError(ToolError):
    """Error loading mock data for test mode."""

    def __init__(self, message: str, *, scenario_id: str | None = None):
        super().__init__(message)
        self.scenario_id = scenario_id


# --- Database Errors ---


class DatabaseError(ResearchAgentError):
    """Base for all database-related errors."""

    pass


class ConnectionError(DatabaseError):
    """Failed to connect to database."""

    pass


class QueryError(DatabaseError):
    """Error executing database query."""

    def __init__(self, message: str, *, query: str | None = None):
        super().__init__(message)
        self.query = query


# --- Pipeline Errors ---


class PipelineError(ResearchAgentError):
    """Base for pipeline execution errors."""

    pass


class StateValidationError(PipelineError):
    """Invalid pipeline state."""

    pass


class MaxRetriesExceededError(PipelineError):
    """Maximum retry attempts exceeded."""

    def __init__(
        self,
        message: str,
        *,
        operation: str,
        max_retries: int,
        last_error: Exception | None = None,
    ):
        super().__init__(message)
        self.operation = operation
        self.max_retries = max_retries
        self.last_error = last_error
