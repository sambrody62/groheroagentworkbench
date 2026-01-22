"""Supabase client wrapper with connection management."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

from research_agents.core.config import get_settings
from research_agents.core.exceptions import ConnectionError, QueryError
from supabase import Client, create_client

logger = logging.getLogger(__name__)


class SupabaseClient:
    """
    Singleton wrapper for Supabase client.

    Provides connection management, error handling, and
    convenience methods for common operations.
    """

    _instance: SupabaseClient | None = None
    _client: Client | None = None

    def __new__(cls) -> SupabaseClient:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @property
    def client(self) -> Client:
        """Get or create the Supabase client."""
        if self._client is None:
            settings = get_settings()
            try:
                self._client = create_client(
                    settings.supabase_url,
                    settings.get_supabase_key(),
                )
                logger.info("Supabase client initialized")
            except Exception as e:
                logger.error(f"Failed to initialize Supabase client: {e}")
                raise ConnectionError(f"Failed to connect to Supabase: {e}") from e
        return self._client

    def table(self, table_name: str) -> Any:
        """Get a table reference for queries."""
        return self.client.table(table_name)

    def execute_query(
        self,
        table_name: str,
        query_fn: Callable[[Any], Any],
        *,
        operation: str = "query",
    ) -> Any:
        """
        Execute a query with error handling.

        Args:
            table_name: Name of the table
            query_fn: Function that takes table ref and returns query
            operation: Description for error messages

        Returns:
            Query result data

        Raises:
            QueryError: If query execution fails
        """
        try:
            table = self.table(table_name)
            response = query_fn(table).execute()
            return response.data
        except Exception as e:
            logger.error(f"Query failed on {table_name}: {e}")
            raise QueryError(
                f"Failed to {operation} on {table_name}: {e}",
                query=str(query_fn),
            ) from e

    async def execute_query_async(
        self,
        table_name: str,
        query_fn: Callable[[Any], Any],
        *,
        operation: str = "query",
    ) -> Any:
        """Async version of execute_query."""
        # Note: supabase-py doesn't have native async yet
        # This wraps the sync call for consistency
        return await asyncio.to_thread(
            self.execute_query, table_name, query_fn, operation=operation
        )

    def health_check(self) -> bool:
        """
        Check if the connection is healthy.

        Returns:
            True if connection is working, False otherwise
        """
        try:
            # Simple query to verify connection
            self.client.table("agent_templates").select("id").limit(1).execute()
            return True
        except Exception as e:
            logger.warning(f"Health check failed: {e}")
            return False

    def close(self) -> None:
        """Close the client connection."""
        if self._client is not None:
            # Note: supabase-py client doesn't have explicit close
            self._client = None
            logger.info("Supabase client closed")

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton instance (useful for testing)."""
        if cls._instance is not None:
            cls._instance._client = None
            cls._instance = None


# Module-level convenience function
def get_db() -> SupabaseClient:
    """Get the singleton database client."""
    return SupabaseClient()


@contextmanager
def get_db_session() -> Generator[SupabaseClient, None, None]:
    """
    Context manager for database operations.

    Example:
        with get_db_session() as db:
            data = db.table("agent_templates").select("*").execute()
    """
    client = get_db()
    try:
        yield client
    finally:
        # No explicit cleanup needed for Supabase client
        pass
