"""Retry logic with exponential backoff for flaky operations."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from functools import wraps
from typing import ParamSpec, TypeVar, cast

from .exceptions import MaxRetriesExceededError, ResearchAgentError

logger = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")


def retry_async(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    exponential_base: float = 2.0,
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
    operation_name: str | None = None,
) -> Callable[[Callable[P, Awaitable[T]]], Callable[P, Awaitable[T]]]:
    """
    Decorator for async functions with exponential backoff retry.

    Args:
        max_retries: Maximum number of retry attempts (0 = no retries)
        base_delay: Initial delay between retries in seconds
        max_delay: Maximum delay between retries
        exponential_base: Multiplier for exponential backoff
        retryable_exceptions: Exception types that trigger retry
        operation_name: Name for logging (defaults to function name)

    Example:
        @retry_async(max_retries=2, operation_name="tool_execution")
        async def execute_tool(tool_name: str) -> dict:
            ...
    """

    def decorator(func: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
        name = operation_name or func.__name__

        @wraps(func)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            last_exception: Exception | None = None

            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except retryable_exceptions as e:
                    last_exception = e

                    # Check if exception is marked as non-retryable
                    if (
                        isinstance(e, ResearchAgentError)
                        and hasattr(e, "is_retryable")
                        and not e.is_retryable
                    ):
                        logger.warning(f"{name}: Non-retryable error, giving up: {e}")
                        raise

                    if attempt < max_retries:
                        delay = min(base_delay * (exponential_base**attempt), max_delay)
                        logger.warning(
                            f"{name}: Attempt {attempt + 1}/{max_retries + 1} failed: {e}. "
                            f"Retrying in {delay:.1f}s..."
                        )
                        await asyncio.sleep(delay)
                    else:
                        logger.error(f"{name}: All {max_retries + 1} attempts failed")

            raise MaxRetriesExceededError(
                f"{name} failed after {max_retries + 1} attempts",
                operation=name,
                max_retries=max_retries,
                last_error=last_exception,
            )

        return cast(Callable[P, Awaitable[T]], wrapper)

    return decorator


def retry_sync(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    exponential_base: float = 2.0,
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
    operation_name: str | None = None,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """
    Decorator for sync functions with exponential backoff retry.

    Same parameters as retry_async but for synchronous functions.
    Uses time.sleep instead of asyncio.sleep.
    """

    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        name = operation_name or func.__name__

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            last_exception: Exception | None = None

            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except retryable_exceptions as e:
                    last_exception = e

                    if (
                        isinstance(e, ResearchAgentError)
                        and hasattr(e, "is_retryable")
                        and not e.is_retryable
                    ):
                        logger.warning(f"{name}: Non-retryable error, giving up: {e}")
                        raise

                    if attempt < max_retries:
                        delay = min(base_delay * (exponential_base**attempt), max_delay)
                        logger.warning(
                            f"{name}: Attempt {attempt + 1}/{max_retries + 1} failed: {e}. "
                            f"Retrying in {delay:.1f}s..."
                        )
                        time.sleep(delay)
                    else:
                        logger.error(f"{name}: All {max_retries + 1} attempts failed")

            raise MaxRetriesExceededError(
                f"{name} failed after {max_retries + 1} attempts",
                operation=name,
                max_retries=max_retries,
                last_error=last_exception,
            )

        return wrapper

    return decorator


# --- Pre-configured decorators for common use cases ---

# Tools: 2 retries, faster backoff
retry_tool = retry_async(
    max_retries=2,
    base_delay=0.5,
    max_delay=10.0,
    operation_name="tool_execution",
)

# LLM: 3 retries, slower backoff (API rate limits)
retry_llm = retry_async(
    max_retries=3,
    base_delay=1.0,
    max_delay=30.0,
    operation_name="llm_call",
)

# Embeddings: 3 retries
retry_embedding = retry_async(
    max_retries=3,
    base_delay=0.5,
    max_delay=15.0,
    operation_name="embedding_generation",
)

# Database: 2 retries, fast
retry_db = retry_async(
    max_retries=2,
    base_delay=0.2,
    max_delay=5.0,
    operation_name="database_operation",
)
