"""Repository for synthesized insights with clustering support."""

from __future__ import annotations

import logging
from typing import Any, Literal
from uuid import UUID

from research_agents.db.models import SynthesizedInsight, SynthesizedInsightBase
from research_agents.db.repositories.base import BaseRepository

logger = logging.getLogger(__name__)


class SynthesizedInsightCreate(SynthesizedInsightBase):
    """Create DTO for synthesized insights."""

    pass


class SynthesizedInsightUpdate(SynthesizedInsightBase):
    """Update DTO - all fields optional."""

    run_id: UUID | None = None  # type: ignore[assignment]
    title: str | None = None  # type: ignore[assignment]
    description: str | None = None  # type: ignore[assignment]


class InsightsRepository(BaseRepository[SynthesizedInsight, SynthesizedInsightCreate, SynthesizedInsightUpdate]):
    """
    Repository for SynthesizedInsight CRUD and clustering.

    Supports:
    - Standard CRUD operations
    - Batch insert with embeddings
    - Evidence linking
    - Cluster grouping
    - Severity filtering
    """

    table_name = "synthesized_insights"
    entity_class = SynthesizedInsight

    async def create_with_embedding(
        self,
        data: SynthesizedInsightCreate,
        embedding: list[float] | None = None,
    ) -> SynthesizedInsight:
        """Create insight with optional embedding."""
        insert_data = data.model_dump(exclude_none=True, mode="json")
        if embedding:
            insert_data["embedding"] = embedding

        # Convert UUID list to strings for JSON
        if "evidence_finding_ids" in insert_data:
            insert_data["evidence_finding_ids"] = [
                str(uuid) for uuid in insert_data["evidence_finding_ids"]
            ]

        insert_data = self._serialize_for_db(insert_data)

        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.insert(insert_data).select(),
                operation="create_with_embedding",
            )
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to create insight with embedding: {e}")
            raise

    async def create_many_batch(
        self,
        items: list[tuple[SynthesizedInsightCreate, list[float] | None]],
    ) -> list[SynthesizedInsight]:
        """Batch create insights with optional embeddings."""
        if not items:
            return []

        insert_data = []
        for data, embedding in items:
            row = data.model_dump(exclude_none=True, mode="json")
            if embedding:
                row["embedding"] = embedding
            if "evidence_finding_ids" in row:
                row["evidence_finding_ids"] = [str(uuid) for uuid in row["evidence_finding_ids"]]
            row = self._serialize_for_db(row)
            insert_data.append(row)

        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.insert(insert_data).select(),
                operation="create_many_batch",
            )
            return [self.entity_class.model_validate(row) for row in result]
        except Exception as e:
            logger.error(f"Failed to batch create insights: {e}")
            raise

    async def get_by_run(
        self,
        run_id: UUID,
        *,
        severity: Literal["critical", "high", "medium", "low", "informational"] | None = None,
    ) -> list[SynthesizedInsight]:
        """Get insights for a run, optionally filtered by severity."""
        try:
            def build_query(t: Any) -> Any:
                q = t.select("*").eq("run_id", str(run_id))
                if severity:
                    q = q.eq("severity", severity)
                return q.order("frequency_score", desc=True)

            data = await self._db.execute_query_async(
                self.table_name,
                build_query,
                operation="get_by_run",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get insights for run {run_id}: {e}")
            raise

    async def get_by_cluster(
        self,
        cluster_id: str,
        *,
        run_id: UUID | None = None,
    ) -> list[SynthesizedInsight]:
        """Get all insights in a cluster."""
        try:
            def build_query(t: Any) -> Any:
                q = t.select("*").eq("cluster_id", cluster_id)
                if run_id:
                    q = q.eq("run_id", str(run_id))
                return q.order("confidence_score", desc=True)

            data = await self._db.execute_query_async(
                self.table_name,
                build_query,
                operation="get_by_cluster",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get insights by cluster {cluster_id}: {e}")
            raise

    async def link_evidence(
        self,
        insight_id: UUID,
        finding_ids: list[UUID],
    ) -> SynthesizedInsight | None:
        """Add evidence findings to an insight."""
        current = await self.get(insight_id)
        if not current:
            return None

        # Merge existing and new evidence
        existing_ids = set(current.evidence_finding_ids)
        all_ids = list(existing_ids | set(finding_ids))
        str_ids = [str(uid) for uid in all_ids]

        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.update({"evidence_finding_ids": str_ids})
                .eq("id", str(insight_id))
                .select(),
                operation="link_evidence",
            )
            if not result:
                return None
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to link evidence to insight {insight_id}: {e}")
            raise

    async def get_high_severity(
        self,
        run_id: UUID,
    ) -> list[SynthesizedInsight]:
        """Get critical and high severity insights."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*")
                .eq("run_id", str(run_id))
                .in_("severity", ["critical", "high"])
                .order("severity")
                .order("confidence_score", desc=True),
                operation="get_high_severity",
            )
            return [self.entity_class.model_validate(row) for row in data]
        except Exception as e:
            logger.error(f"Failed to get high severity insights for run {run_id}: {e}")
            raise

    async def get_by_severity_order(
        self,
        run_id: UUID,
        *,
        limit: int = 50,
    ) -> list[SynthesizedInsight]:
        """
        Get insights ordered by severity (critical > high > medium > low > informational).
        """
        try:
            # Fetch all and sort in Python since Supabase doesn't support custom sort orders easily
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("*").eq("run_id", str(run_id)),
                operation="get_by_severity_order",
            )

            insights = [self.entity_class.model_validate(row) for row in data]

            # Define severity order
            severity_order = {
                "critical": 0,
                "high": 1,
                "medium": 2,
                "low": 3,
                "informational": 4,
            }

            # Sort by severity, then confidence
            insights.sort(
                key=lambda i: (
                    severity_order.get(i.severity, 99),
                    -(i.confidence_score or 0),
                )
            )

            return insights[:limit]
        except Exception as e:
            logger.error(f"Failed to get insights by severity order: {e}")
            raise

    async def count_by_severity(self, run_id: UUID) -> dict[str, int]:
        """Count insights by severity for a run."""
        try:
            data = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.select("severity").eq("run_id", str(run_id)),
                operation="count_by_severity",
            )

            counts: dict[str, int] = {
                "critical": 0,
                "high": 0,
                "medium": 0,
                "low": 0,
                "informational": 0,
            }

            for row in data:
                severity = row.get("severity", "medium")
                counts[severity] = counts.get(severity, 0) + 1

            return counts
        except Exception as e:
            logger.error(f"Failed to count insights by severity: {e}")
            raise

    async def update_cluster(
        self,
        insight_id: UUID,
        cluster_id: str,
    ) -> SynthesizedInsight | None:
        """Update the cluster assignment for an insight."""
        try:
            result = await self._db.execute_query_async(
                self.table_name,
                lambda t: t.update({"cluster_id": cluster_id})
                .eq("id", str(insight_id))
                .select(),
                operation="update_cluster",
            )
            if not result:
                return None
            return self.entity_class.model_validate(result[0])
        except Exception as e:
            logger.error(f"Failed to update cluster for insight {insight_id}: {e}")
            raise
