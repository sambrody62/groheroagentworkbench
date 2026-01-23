"""Repository for atomic findings with vector search and duplicate detection."""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING, Any
from uuid import UUID

from research_agents.db.models import AtomicFinding, AtomicFindingBase
from research_agents.db.repositories.base import BaseRepository

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)


class AtomicFindingCreate(AtomicFindingBase):
    """Create DTO for atomic findings."""

    pass


class AtomicFindingUpdate(AtomicFindingBase):
    """Update DTO - all fields optional."""

    run_id: UUID | None = None  # type: ignore[assignment]
    content: str | None = None  # type: ignore[assignment]
    source_type: str | None = None  # type: ignore[assignment]


class FindingsRepository(BaseRepository[AtomicFinding, AtomicFindingCreate, AtomicFindingUpdate]):
    """
    Repository for AtomicFinding CRUD and vector operations.

    Supports:
    - Standard CRUD operations
    - Batch insert with embeddings
    - Similarity search via RPC function
    - Duplicate detection (exact hash + semantic)
    """

    table_name = "atomic_findings"
    entity_class = AtomicFinding

    async def create_with_embedding(
        self,
        data: AtomicFindingCreate,
        embedding: list[float],
        embedding_model: str,
    ) -> AtomicFinding:
        """
        Create finding with pre-computed embedding.

        Args:
            data: Finding data
            embedding: Pre-computed embedding vector
            embedding_model: Model used for embedding

        Returns:
            Created finding
        """
        insert_data = data.model_dump(exclude_none=True, mode="json")
        insert_data["embedding"] = embedding
        insert_data["embedding_model"] = embedding_model
        insert_data = self._serialize_for_db(insert_data)

        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.insert(insert_data).select(),
                operation="create_with_embedding",
            )
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to create finding with embedding: {e}")
            raise

    async def create_many_with_embeddings(
        self,
        items: Sequence[tuple[AtomicFindingCreate, list[float]]],
        embedding_model: str,
    ) -> list[AtomicFinding]:
        """
        Batch create findings with embeddings.

        Args:
            items: Sequence of (create_data, embedding) tuples
            embedding_model: Model used for all embeddings

        Returns:
            List of created findings
        """
        if not items:
            return []

        insert_data = []
        for data, embedding in items:
            row = data.model_dump(exclude_none=True, mode="json")
            row["embedding"] = embedding
            row["embedding_model"] = embedding_model
            row = self._serialize_for_db(row)
            insert_data.append(row)

        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.insert(insert_data).select(),
                operation="create_many_with_embeddings",
            )
            return [self.entity_class.model_validate(row) for row in result]
        except Exception as e:
            logger.error(f"Failed to batch create findings with embeddings: {e}")
            raise

    async def search_similar(
        self,
        query_embedding: list[float],
        *,
        threshold: float = 0.85,
        limit: int = 20,
        exclude_run_id: UUID | None = None,
    ) -> list[tuple[AtomicFinding, float]]:
        """
        Search for similar findings using vector similarity.

        Uses the search_similar_findings RPC function.

        Args:
            query_embedding: Query vector (1536 dims)
            threshold: Minimum similarity score (0-1)
            limit: Maximum results
            exclude_run_id: Exclude findings from this run

        Returns:
            List of (finding, similarity_score) tuples
        """
        params: dict[str, Any] = {
            "query_embedding": query_embedding,
            "similarity_threshold": threshold,
            "max_results": limit,
        }
        if exclude_run_id:
            params["exclude_run_id"] = str(exclude_run_id)

        try:
            # Call RPC function via Supabase
            result = await self._db.execute_query_async(
                "rpc",
                lambda t: t.rpc("search_similar_findings", params),
                operation="search_similar",
            )

            findings = []
            for row in result:
                # Build a partial finding from RPC result
                finding_data = {
                    "id": row["id"],
                    "run_id": row["run_id"],
                    "content": row["content"],
                    "source_type": row["source_type"],
                    "source_url": row.get("source_url"),
                    "confidence_score": row.get("confidence_score"),
                    "relevance_score": row.get("relevance_score"),
                    # These fields may not be returned by RPC
                    "content_hash": "",
                    "extracted_at": "2024-01-01T00:00:00Z",
                }
                finding = self.entity_class.model_validate(finding_data)
                similarity = row.get("similarity", 0.0)
                findings.append((finding, similarity))

            return findings
        except Exception as e:
            logger.error(f"Failed to search similar findings: {e}")
            raise

    async def find_duplicate(
        self,
        content: str,
        run_id: UUID,
        embedding: list[float] | None = None,
        similarity_threshold: float = 0.95,
    ) -> UUID | None:
        """
        Check if a finding is a duplicate within the run.

        Uses content hash for exact match, then semantic similarity.

        Args:
            content: Finding content
            run_id: Current run ID
            embedding: Pre-computed embedding (optional)
            similarity_threshold: Threshold for semantic matching

        Returns:
            ID of duplicate finding, or None if not duplicate
        """
        content_hash = hashlib.sha256(content.encode()).hexdigest()

        params: dict[str, Any] = {
            "p_content_hash": content_hash,
            "p_run_id": str(run_id),
            "p_similarity_threshold": similarity_threshold,
        }
        if embedding:
            params["p_embedding"] = embedding

        try:
            result = await self._db.execute_query_async(
                "rpc",
                lambda t: t.rpc("find_duplicate_finding", params),
                operation="find_duplicate",
            )

            # RPC returns single value
            if result:
                dup_id = result if isinstance(result, str) else None
                if dup_id:
                    return UUID(dup_id)
            return None
        except Exception as e:
            logger.error(f"Failed to find duplicate: {e}")
            raise

    async def mark_duplicate(
        self,
        id: UUID,
        duplicate_of: UUID,
    ) -> AtomicFinding | None:
        """Mark a finding as a duplicate of another."""
        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.update({
                    "is_duplicate": True,
                    "duplicate_of": str(duplicate_of),
                }).eq("id", str(id)).select(),
                operation="mark_duplicate",
            )
            if not result:
                return None
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to mark duplicate {id}: {e}")
            raise

    async def get_by_run(
        self,
        run_id: UUID,
        *,
        include_duplicates: bool = False,
    ) -> list[AtomicFinding]:
        """Get all findings for a run."""
        try:
            def build_query(t: Any) -> Any:
                q = t.select("*").eq("run_id", str(run_id))
                if not include_duplicates:
                    q = q.eq("is_duplicate", False)
                return q.order("extracted_at")

            data = await self._db.execute_query_async(
                self.table_name,
                build_query,
                operation="get_by_run",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get findings for run {run_id}: {e}")
            raise

    async def get_by_source_type(
        self,
        run_id: UUID,
        source_type: str,
    ) -> list[AtomicFinding]:
        """Get findings for a run filtered by source type."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*")
                .eq("run_id", str(run_id))
                .eq("source_type", source_type)
                .eq("is_duplicate", False)
                .order("confidence_score", desc=True),
                operation="get_by_source_type",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get findings by source type: {e}")
            raise

    async def get_high_confidence(
        self,
        run_id: UUID,
        *,
        min_confidence: float = 0.8,
        limit: int = 50,
    ) -> list[AtomicFinding]:
        """Get high-confidence findings for a run."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*")
                .eq("run_id", str(run_id))
                .eq("is_duplicate", False)
                .gte("confidence_score", min_confidence)
                .order("confidence_score", desc=True)
                .limit(limit),
                operation="get_high_confidence",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get high confidence findings: {e}")
            raise

    async def count_by_run(self, run_id: UUID) -> dict[str, int]:
        """
        Count findings for a run.

        Returns dict with:
        - total: Total findings
        - unique: Non-duplicate findings
        - duplicates: Duplicate findings
        """
        try:
            all_findings = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("id, is_duplicate").eq("run_id", str(run_id)),
                operation="count_by_run",
            )

            total = len(all_findings)
            duplicates = sum(1 for f in all_findings if f.get("is_duplicate"))

            return {
                "total": total,
                "unique": total - duplicates,
                "duplicates": duplicates,
            }
        except Exception as e:
            logger.error(f"Failed to count findings for run {run_id}: {e}")
            raise
