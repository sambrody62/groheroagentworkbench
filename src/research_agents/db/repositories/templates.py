"""Repository for agent templates with versioning support."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from research_agents.db.models import (
    AgentTemplate,
    AgentTemplateCreate,
    AgentTemplateUpdate,
)
from research_agents.db.repositories.base import BaseRepository

logger = logging.getLogger(__name__)


class TemplateRepository(BaseRepository[AgentTemplate, AgentTemplateCreate, AgentTemplateUpdate]):
    """
    Repository for AgentTemplate CRUD operations.

    Supports:
    - Standard CRUD operations
    - Version incrementing on updates
    - Template duplication with new name
    - Active/inactive filtering
    """

    table_name = "agent_templates"
    entity_class = AgentTemplate

    async def update(
        self,
        id: UUID,
        data: AgentTemplateUpdate,
    ) -> AgentTemplate | None:
        """
        Update template and increment version.

        Args:
            id: Template UUID
            data: Fields to update

        Returns:
            Updated template with incremented version, or None if not found
        """
        # Get current version
        current = await self.get(id)
        if not current:
            return None

        # Prepare update with incremented version
        update_data = data.model_dump(exclude_none=True, mode="json")
        update_data["version"] = current.version + 1
        update_data = self._serialize_for_db(update_data)

        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.update(update_data).eq("id", str(id)).select(),
                operation="update",
            )
            if not result:
                return None
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to update template {id}: {e}")
            raise

    async def duplicate(
        self,
        id: UUID,
        new_name: str,
        *,
        description: str | None = None,
    ) -> AgentTemplate | None:
        """
        Duplicate a template with a new name.

        Args:
            id: Source template ID
            new_name: Name for the duplicate
            description: Optional description (defaults to "Duplicated from {source}")

        Returns:
            New template with version 1, or None if source not found
        """
        source = await self.get(id)
        if not source:
            return None

        # Create new template from source
        create_data = AgentTemplateCreate(
            name=new_name,
            description=description or f"Duplicated from {source.name}",
            instruction_prompt=source.instruction_prompt,
            target_persona=source.target_persona,
            enabled_tools=source.enabled_tools,
            negative_constraints=source.negative_constraints,
            embedding_model=source.embedding_model,
            llm_provider=source.llm_provider,
            llm_model=source.llm_model,
            similarity_threshold=source.similarity_threshold,
            source_weights=source.source_weights,
            max_iterations=source.max_iterations,
            cross_run_context=source.cross_run_context,
            is_active=True,
        )
        return await self.create(create_data)


    async def list(self) -> list[AgentTemplate]:
        """Get all templates, ordered by name."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*").order("name"),
                operation="list",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to list templates: {e}")
            raise

    async def get_active(self) -> list[AgentTemplate]:
        """Get all active templates, ordered by name."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*").eq("is_active", True).order("name"),
                operation="get_active",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get active templates: {e}")
            raise

    async def get_by_name(self, name: str) -> AgentTemplate | None:
        """Get template by unique name."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*").eq("name", name),
                operation="get_by_name",
            )
            if not data:
                return None
            return self.entity_class.model_validate(data[0])
        except Exception as e:
            logger.error(f"Failed to get template by name {name}: {e}")
            raise

    async def set_active(self, id: UUID, is_active: bool) -> AgentTemplate | None:
        """
        Set template active status.

        Note: This does NOT increment version (status change only).
        """
        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.update({"is_active": is_active}).eq("id", str(id)).select(),
                operation="set_active",
            )
            if not result:
                return None
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to set active status for template {id}: {e}")
            raise

    async def get_by_provider(
        self,
        provider: str,
        model: str | None = None,
    ) -> list[AgentTemplate]:
        """Get templates by LLM provider and optionally model."""
        try:
            def build_query(t: Any) -> Any:
                q = t.select("*").eq("llm_provider", provider).eq("is_active", True)
                if model:
                    q = q.eq("llm_model", model)
                return q.order("name")

            data = await self._db.execute_query_async(
                self.table_name,
                build_query,
                operation="get_by_provider",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get templates by provider {provider}: {e}")
            raise
