"""Vector store for similarity search operations."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from uuid import UUID

from research_agents.db.repositories.findings import FindingsRepository
from research_agents.providers import ProviderRegistry

if TYPE_CHECKING:
    from research_agents.db.models import AtomicFinding

logger = logging.getLogger(__name__)


class VectorStore:
    """
    High-level interface for vector similarity operations.

    Combines embedding generation with database vector search.
    Uses the embedding model specified in configuration.

    Example:
        store = VectorStore("openai/text-embedding-3-small")

        # Embed text
        embedding = await store.embed_text("competitor analysis")

        # Search for similar findings
        results = await store.search_findings("market research", threshold=0.8)
        for finding, similarity in results:
            print(f"{similarity:.2f}: {finding.content[:50]}")
    """

    def __init__(self, embedding_model: str = "openai/text-embedding-3-small"):
        """
        Initialize vector store.

        Args:
            embedding_model: Embedding model spec (provider/model format)
        """
        self._embedding_model = embedding_model
        self._findings_repo = FindingsRepository()
        self._registry = ProviderRegistry.get_instance()

    @property
    def embedding_model(self) -> str:
        """Get the embedding model spec."""
        return self._embedding_model

    @property
    def embedder(self) -> Any:
        """Get the embedding provider (lazy-loaded)."""
        return self._registry.get_embedding(self._embedding_model)

    @property
    def dimensions(self) -> int:
        """Get the embedding dimensions for the current model."""
        result: int = self.embedder.dimensions
        return result

    async def embed_text(self, text: str) -> list[float]:
        """
        Generate embedding for text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        result: list[float] = await self.embedder.embed(text)
        return result

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Batch embed multiple texts.

        Args:
            texts: Texts to embed

        Returns:
            List of embedding vectors (same order as input)
        """
        if not texts:
            return []
        response = await self.embedder.embed_batch(texts)
        result: list[list[float]] = response.embeddings
        return result

    async def search_findings(
        self,
        query: str,
        *,
        threshold: float = 0.85,
        limit: int = 20,
        exclude_run_id: UUID | None = None,
    ) -> list[tuple[AtomicFinding, float]]:
        """
        Search for findings similar to query text.

        Args:
            query: Search query text
            threshold: Minimum similarity score (0-1)
            limit: Maximum results
            exclude_run_id: Exclude findings from this run

        Returns:
            List of (finding, similarity) tuples sorted by similarity desc
        """
        # Generate query embedding
        query_embedding = await self.embed_text(query)

        # Search database
        return await self._findings_repo.search_similar(
            query_embedding,
            threshold=threshold,
            limit=limit,
            exclude_run_id=exclude_run_id,
        )

    async def search_by_embedding(
        self,
        embedding: list[float],
        *,
        threshold: float = 0.85,
        limit: int = 20,
        exclude_run_id: UUID | None = None,
    ) -> list[tuple[AtomicFinding, float]]:
        """
        Search for findings using pre-computed embedding.

        Args:
            embedding: Query embedding vector
            threshold: Minimum similarity score
            limit: Maximum results
            exclude_run_id: Exclude findings from this run

        Returns:
            List of (finding, similarity) tuples
        """
        return await self._findings_repo.search_similar(
            embedding,
            threshold=threshold,
            limit=limit,
            exclude_run_id=exclude_run_id,
        )

    async def find_similar_to_finding(
        self,
        finding_id: UUID,
        *,
        threshold: float = 0.85,
        limit: int = 10,
    ) -> list[tuple[AtomicFinding, float]]:
        """
        Find findings similar to an existing finding.

        Args:
            finding_id: Source finding ID
            threshold: Minimum similarity
            limit: Maximum results

        Returns:
            List of (finding, similarity) tuples, excluding the source
        """
        # Get source finding
        source = await self._findings_repo.get(finding_id)
        if not source or not source.embedding:
            logger.warning(f"Finding {finding_id} not found or has no embedding")
            return []

        # Search, excluding the source finding's run
        results = await self._findings_repo.search_similar(
            source.embedding,
            threshold=threshold,
            limit=limit + 1,  # +1 to account for potential self-match
            exclude_run_id=source.run_id,
        )

        # Filter out self-match if present
        return [(f, s) for f, s in results if f.id != finding_id][:limit]

    async def deduplicate_findings(
        self,
        findings: list[tuple[str, list[float]]],
        run_id: UUID,
        *,
        similarity_threshold: float = 0.95,
    ) -> list[tuple[str, list[float], UUID | None]]:
        """
        Check findings for duplicates before insertion.

        Args:
            findings: List of (content, embedding) tuples
            run_id: Current run ID
            similarity_threshold: Threshold for semantic matching

        Returns:
            List of (content, embedding, duplicate_of_id) tuples
            duplicate_of_id is None if not a duplicate
        """
        results = []

        for content, embedding in findings:
            duplicate_id = await self._findings_repo.find_duplicate(
                content,
                run_id,
                embedding=embedding,
                similarity_threshold=similarity_threshold,
            )
            results.append((content, embedding, duplicate_id))

        return results

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        """
        Calculate cosine similarity between two vectors.

        Args:
            a: First vector
            b: Second vector

        Returns:
            Similarity score (0-1 for normalized vectors)
        """
        import math

        dot = sum(x * y for x, y in zip(a, b, strict=True))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot / (norm_a * norm_b)

    async def compute_similarity_matrix(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        Compute pairwise similarity matrix for a list of texts.

        Useful for clustering and grouping similar content.

        Args:
            texts: Texts to compare

        Returns:
            NxN similarity matrix
        """
        if not texts:
            return []

        embeddings = await self.embed_texts(texts)
        n = len(embeddings)
        matrix = [[0.0] * n for _ in range(n)]

        for i in range(n):
            for j in range(i, n):
                if i == j:
                    matrix[i][j] = 1.0
                else:
                    sim = self.cosine_similarity(embeddings[i], embeddings[j])
                    matrix[i][j] = sim
                    matrix[j][i] = sim

        return matrix
