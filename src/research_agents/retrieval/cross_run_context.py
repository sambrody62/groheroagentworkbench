"""Cross-run context retrieval for the R axis (Retrieval)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from research_agents.core.state import SynthesizedFinding
from research_agents.db.client import get_db

if TYPE_CHECKING:
    from research_agents.db.models import AgentTemplate

logger = logging.getLogger(__name__)


@dataclass
class CrossRunConfig:
    """
    Configuration for cross-run context retrieval.

    Attributes:
        mode: Context mode - none, read_only, or full
        max_age_days: Maximum age of findings to include
        max_findings: Maximum number of findings to retrieve
        similarity_threshold: Threshold for relevance filtering
    """

    mode: Literal["none", "read_only", "full"]
    max_age_days: int = 30
    max_findings: int = 100
    similarity_threshold: float = 0.85

    @classmethod
    def from_template(cls, template: AgentTemplate) -> CrossRunConfig:
        """
        Create config from an AgentTemplate.

        Args:
            template: Agent template with cross_run_context and similarity_threshold

        Returns:
            CrossRunConfig with values from template
        """
        return cls(
            mode=template.cross_run_context,
            similarity_threshold=template.similarity_threshold,
        )

    @classmethod
    def disabled(cls) -> CrossRunConfig:
        """Create a config with context disabled."""
        return cls(mode="none")


class CrossRunContextManager:
    """
    Manages cross-run context retrieval based on Axis R configuration.

    Modes:
    - none: No cross-run context (fresh start each run)
    - read_only: Read previous findings but don't track usage
    - full: Read and track which findings influenced current run

    Performance considerations:
    - Uses database RPC function for efficient retrieval
    - Caches results within a run
    - Limits by recency and count

    Example:
        config = CrossRunConfig(mode="read_only")
        manager = CrossRunContextManager(config)

        if manager.is_enabled:
            previous = await manager.get_previous_findings(
                template_id, current_run_id
            )
            # Use previous findings to inform synthesis
    """

    def __init__(
        self,
        config: CrossRunConfig,
        *,
        embedding_model: str = "openai/text-embedding-3-small",
    ):
        """
        Initialize context manager.

        Args:
            config: Cross-run configuration
            embedding_model: Model for similarity search (if filtering by relevance)
        """
        self._config = config
        self._embedding_model = embedding_model
        self._db = get_db()
        self._cache: dict[tuple[UUID, UUID], list[SynthesizedFinding]] = {}

    @property
    def mode(self) -> Literal["none", "read_only", "full"]:
        """Current cross-run mode."""
        return self._config.mode

    @property
    def is_enabled(self) -> bool:
        """Whether cross-run context is enabled."""
        return self._config.mode != "none"

    @property
    def config(self) -> CrossRunConfig:
        """Get the current configuration."""
        return self._config

    async def get_previous_findings(
        self,
        template_id: UUID,
        current_run_id: UUID,
        *,
        query: str | None = None,
    ) -> list[SynthesizedFinding]:
        """
        Get relevant findings from previous runs.

        Args:
            template_id: Template to get history for
            current_run_id: Current run to exclude
            query: Optional query for relevance filtering

        Returns:
            List of previous findings in SynthesizedFinding format
        """
        if not self.is_enabled:
            return []

        # Check cache
        cache_key = (template_id, current_run_id)
        if cache_key in self._cache:
            logger.debug(f"Using cached cross-run context for {template_id}")
            return self._cache[cache_key]

        # Use RPC function for efficient retrieval
        params: dict[str, Any] = {
            "p_template_id": str(template_id),
            "p_current_run_id": str(current_run_id),
            "p_max_age_days": self._config.max_age_days,
            "p_max_results": self._config.max_findings,
        }

        try:
            result = await self._db.execute_query_async(
                "rpc",
                lambda t: t.rpc("get_cross_run_findings", params),
                operation="get_cross_run_findings",
            )
        except Exception as e:
            logger.error(f"Failed to get cross-run findings: {e}")
            return []

        # Convert to SynthesizedFinding format
        findings: list[SynthesizedFinding] = []
        for row in result:
            content = row.get("content", "")
            finding: SynthesizedFinding = {
                "title": f"Previous: {content[:50]}..." if len(content) > 50 else f"Previous: {content}",
                "description": content,
                "frequency_score": 1.0,  # From previous run
                "severity": "informational",
                "confidence_score": row.get("confidence_score", 0.5) or 0.5,
                "evidence_sources": [row.get("source_type", "unknown")],
                "cluster_id": None,
            }
            findings.append(finding)

        # If query provided, filter by relevance
        if query and findings:
            findings = await self._filter_by_relevance(findings, query)

        # Cache results
        self._cache[cache_key] = findings
        logger.info(f"Retrieved {len(findings)} cross-run findings for template {template_id}")

        return findings

    async def _filter_by_relevance(
        self,
        findings: list[SynthesizedFinding],
        query: str,
    ) -> list[SynthesizedFinding]:
        """
        Filter findings by semantic relevance to query.

        Args:
            findings: Findings to filter
            query: Query for relevance comparison

        Returns:
            Filtered findings above similarity threshold
        """
        if not findings:
            return []

        try:
            from research_agents.retrieval.vector_store import VectorStore

            vector_store = VectorStore(self._embedding_model)

            # Embed query
            query_embedding = await vector_store.embed_text(query)

            # Embed findings
            finding_texts = [f["description"] for f in findings]
            finding_embeddings = await vector_store.embed_texts(finding_texts)

            # Calculate similarities and filter
            relevant = []
            for finding, embedding in zip(findings, finding_embeddings, strict=True):
                similarity = vector_store.cosine_similarity(query_embedding, embedding)
                if similarity >= self._config.similarity_threshold:
                    relevant.append(finding)

            logger.debug(
                f"Filtered {len(findings)} findings to {len(relevant)} by relevance"
            )
            return relevant

        except Exception as e:
            logger.warning(f"Failed to filter by relevance: {e}, returning all findings")
            return findings

    def clear_cache(self) -> None:
        """Clear the findings cache."""
        self._cache.clear()
        logger.debug("Cross-run context cache cleared")

    async def record_context_usage(
        self,
        current_run_id: UUID,
        used_finding_ids: list[UUID],
    ) -> None:
        """
        Record which findings were used in the current run.

        Only applicable in 'full' mode. This enables tracking of
        which historical findings influenced the current run.

        Args:
            current_run_id: Current run ID
            used_finding_ids: IDs of findings that influenced this run
        """
        if self._config.mode != "full":
            logger.debug("Context usage recording skipped (not in full mode)")
            return

        if not used_finding_ids:
            return

        # Log the usage (full tracking would require an additional table)
        logger.info(
            f"Run {current_run_id} used {len(used_finding_ids)} "
            f"cross-run findings: {used_finding_ids[:5]}..."
        )

        # Future enhancement: Insert into run_context_usage junction table
        # This would allow querying "which runs were influenced by this finding?"
        # and "what findings influenced this run?"
        #
        # await self._db.execute_query_async(
        #     "run_context_usage",
        #     lambda t: t.insert([
        #         {"run_id": str(current_run_id), "finding_id": str(fid)}
        #         for fid in used_finding_ids
        #     ]),
        #     operation="record_context_usage",
        # )

    async def get_context_summary(
        self,
        template_id: UUID,
        current_run_id: UUID,
    ) -> dict[str, Any]:
        """
        Get a summary of available cross-run context.

        Useful for UI display and debugging.

        Args:
            template_id: Template ID
            current_run_id: Current run ID

        Returns:
            Dict with mode, finding count, and sample content
        """
        findings = await self.get_previous_findings(template_id, current_run_id)

        return {
            "mode": self._config.mode,
            "is_enabled": self.is_enabled,
            "finding_count": len(findings),
            "max_age_days": self._config.max_age_days,
            "samples": [f["title"] for f in findings[:3]] if findings else [],
        }
