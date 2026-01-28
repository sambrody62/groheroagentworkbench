"""Base repository protocol and common implementation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar, runtime_checkable
from uuid import UUID

from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

logger = logging.getLogger(__name__)

# Generic type variables for entities (invariant for both Protocol and implementation)
EntityT = TypeVar("EntityT", bound=BaseModel)
CreateT = TypeVar("CreateT", bound=BaseModel)
UpdateT = TypeVar("UpdateT", bound=BaseModel)


@runtime_checkable
class Repository(Protocol[EntityT, CreateT, UpdateT]):  # type: ignore[misc]
    """
    Base protocol for all repositories.

    Defines standard CRUD operations with async interface.
    Implementations should use the SupabaseClient for database access.
    """

    @property
    def table_name(self) -> str:
        """Name of the database table."""
        ...

    async def get(self, id: UUID) -> EntityT | None:
        """
        Get a single entity by ID.

        Args:
            id: Entity UUID

        Returns:
            Entity if found, None otherwise
        """
        ...

    async def get_many(self, ids: Sequence[UUID]) -> list[EntityT]:
        """
        Get multiple entities by IDs.

        Args:
            ids: Sequence of UUIDs

        Returns:
            List of found entities (may be shorter than input if some not found)
        """
        ...

    async def create(self, data: CreateT) -> EntityT:
        """
        Create a new entity.

        Args:
            data: Creation DTO with required fields

        Returns:
            Created entity with generated ID and timestamps

        Raises:
            QueryError: On database error
        """
        ...

    async def create_many(self, data: Sequence[CreateT]) -> list[EntityT]:
        """
        Create multiple entities in a batch.

        Args:
            data: Sequence of creation DTOs

        Returns:
            List of created entities

        Raises:
            QueryError: On database error
        """
        ...

    async def update(self, id: UUID, data: UpdateT) -> EntityT | None:
        """
        Update an existing entity.

        Args:
            id: Entity UUID
            data: Update DTO with fields to change (None fields ignored)

        Returns:
            Updated entity if found, None if not found

        Raises:
            QueryError: On database error
        """
        ...

    async def delete(self, id: UUID) -> bool:
        """
        Delete an entity by ID.

        Args:
            id: Entity UUID

        Returns:
            True if deleted, False if not found
        """
        ...


class BaseRepository(Generic[EntityT, CreateT, UpdateT]):
    """
    Base implementation with common CRUD logic.

    Subclasses should:
    - Set table_name class attribute
    - Set entity_class for deserialization
    - Override methods for custom logic
    """

    table_name: str
    entity_class: type[EntityT]

    def __init__(self) -> None:
        """Initialize repository with database client."""
        from research_agents.db.client import get_db

        self._db = get_db()

    def _build_select_query(
        self,
        columns: str = "*",
    ) -> Callable[[Any], Any]:
        """Build a simple select query function."""
        return lambda t: t.select(columns)

    async def get(self, id: UUID) -> EntityT | None:
        """Get entity by ID."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*").eq("id", str(id)),
                operation="get",
            )
            if not data:
                return None
            return self.entity_class.model_validate(data[0])
        except Exception as e:
            logger.error(f"Failed to get {self.table_name} {id}: {e}")
            raise

    async def get_many(self, ids: Sequence[UUID]) -> list[EntityT]:
        """Get multiple entities by IDs."""
        if not ids:
            return []
        try:
            str_ids = [str(id) for id in ids]
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*").in_("id", str_ids),
                operation="get_many",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get_many from {self.table_name}: {e}")
            raise

    async def create(self, data: CreateT) -> EntityT:
        """Create a new entity."""
        try:
            insert_data = data.model_dump(exclude_none=True, mode="json")
            # Convert UUIDs to strings for JSON serialization
            insert_data = self._serialize_for_db(insert_data)

            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.insert(insert_data),
                operation="create",
            )
            # Handle both dict and list responses from Supabase
            if isinstance(result, list) and len(result) > 0:
                return self.entity_class.model_validate(result[0])
            elif isinstance(result, dict):
                return self.entity_class.model_validate(result)
            else:
                # If no data returned, query for the created record
                # This handles cases where the insert doesn't return data
                raise ValueError(f"Insert returned unexpected result: {result}")
        except Exception as e:
            logger.error(f"Failed to create in {self.table_name}: {e}")
            raise

    async def create_many(self, data: Sequence[CreateT]) -> list[EntityT]:
        """Batch create entities."""
        if not data:
            return []
        try:
            insert_data = [
                self._serialize_for_db(d.model_dump(exclude_none=True, mode="json"))
                for d in data
            ]
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.insert(insert_data).select(),
                operation="create_many",
            )
            return [self.entity_class.model_validate(row) for row in result]
        except Exception as e:
            logger.error(f"Failed to create_many in {self.table_name}: {e}")
            raise

    async def update(self, id: UUID, data: UpdateT) -> EntityT | None:
        """Update an entity."""
        try:
            update_data = data.model_dump(exclude_none=True, mode="json")
            if not update_data:
                # No fields to update, return current entity
                return await self.get(id)

            update_data = self._serialize_for_db(update_data)

            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.update(update_data).eq("id", str(id)).select(),
                operation="update",
            )
            if not result:
                return None
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to update {self.table_name} {id}: {e}")
            raise

    async def delete(self, id: UUID) -> bool:
        """Delete an entity."""
        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.delete().eq("id", str(id)).select(),
                operation="delete",
            )
            return len(result) > 0
        except Exception as e:
            logger.error(f"Failed to delete from {self.table_name} {id}: {e}")
            raise

    async def exists(self, id: UUID) -> bool:
        """Check if an entity exists."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("id").eq("id", str(id)),
                operation="exists",
            )
            return len(data) > 0
        except Exception as e:
            logger.error(f"Failed to check existence in {self.table_name}: {e}")
            raise

    async def count(self) -> int:
        """Count all entities in the table."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("id", count="exact"),
                operation="count",
            )
            # Supabase returns count in a special way
            return len(data)
        except Exception as e:
            logger.error(f"Failed to count {self.table_name}: {e}")
            raise

    @staticmethod
    def _serialize_for_db(data: dict[str, Any]) -> dict[str, Any]:
        """
        Serialize data for database insertion.

        Converts UUIDs to strings and handles other type conversions.
        """
        result: dict[str, Any] = {}
        for key, value in data.items():
            if isinstance(value, UUID):
                result[key] = str(value)
            elif isinstance(value, list):
                # Handle lists (including UUID lists)
                result[key] = [
                    str(v) if isinstance(v, UUID) else v for v in value
                ]
            elif isinstance(value, dict):
                # Recursively handle nested dicts
                result[key] = BaseRepository._serialize_for_db(value)
            else:
                result[key] = value
        return result
