"""Finalize node - Success terminal that persists results.

This node completes a successful run by persisting all results
to the database and updating the run status.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from research_agents.core.state import ResearchState
from research_agents.db.repositories import (
    AtomicFindingCreate,
    SynthesizedInsightCreate,
    get_executions_repo,
    get_findings_repo,
    get_insights_repo,
    get_runs_repo,
)
from research_agents.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


async def finalize_run(state: ResearchState) -> dict[str, Any]:
    """
    Finalize a successful run and persist results.

    This node:
    1. Persists tool_executions to DB
    2. Generates embeddings for extracted_claims
    3. Persists atomic_findings with embeddings and duplicate detection
    4. Persists synthesized_insights with embeddings
    5. Updates AgentRun with completion status and metrics

    Args:
        state: Final ResearchState with all results

    Returns:
        State updates with current_phase set to "complete"
    """
    run_id = state.get("run_id")
    if not run_id:
        logger.error("No run_id in state, cannot finalize")
        return {"current_phase": "error"}

    tool_results = state.get("tool_results", [])
    extracted_claims = state.get("extracted_claims", [])
    synthesized_findings = state.get("synthesized_findings", [])
    embedding_model = state.get("embedding_model", "openai/text-embedding-3-small")

    logger.info(
        f"Finalizing run {run_id}: "
        f"{len(tool_results)} tool results, "
        f"{len(extracted_claims)} claims, "
        f"{len(synthesized_findings)} findings"
    )

    # Initialize repositories
    runs_repo = get_runs_repo()
    executions_repo = get_executions_repo()
    findings_repo = get_findings_repo()
    insights_repo = get_insights_repo()
    vector_store = VectorStore(embedding_model)

    # Calculate execution metrics
    total_duration_ms = sum(r.get("duration_ms", 0) for r in tool_results)
    successful_tools = sum(1 for r in tool_results if r.get("status") == "success")
    failed_tools = sum(1 for r in tool_results if r.get("status") == "failed")

    findings_created = 0
    findings_duplicates = 0
    insights_created = 0

    try:
        # 1. Persist tool executions
        if tool_results:
            # Convert ToolResult TypedDicts to list[dict] for repository
            tool_results_dicts: list[dict[str, Any]] = [dict(r) for r in tool_results]
            await executions_repo.create_many_from_results(run_id, tool_results_dicts)
            logger.debug(f"Persisted {len(tool_results)} tool executions")

        # 2. Generate embeddings and persist atomic findings
        if extracted_claims:
            # Batch embed all claims
            claim_texts = [claim["content"] for claim in extracted_claims]
            embeddings = await vector_store.embed_texts(claim_texts)

            # Process each claim with duplicate detection
            for claim, embedding in zip(extracted_claims, embeddings, strict=True):
                # Check for duplicate
                duplicate_id = await findings_repo.find_duplicate(
                    claim["content"],
                    run_id,
                    embedding=embedding,
                )

                create_data = AtomicFindingCreate(
                    run_id=run_id,
                    content=claim["content"],
                    source_url=claim.get("source_url"),
                    source_type=claim.get("source_type", "unknown"),
                    confidence_score=claim.get("confidence_score"),
                    relevance_score=claim.get("relevance_score"),
                    is_duplicate=duplicate_id is not None,
                    duplicate_of=duplicate_id,
                )

                await findings_repo.create_with_embedding(
                    create_data,
                    embedding,
                    embedding_model,
                )

                if duplicate_id:
                    findings_duplicates += 1
                else:
                    findings_created += 1

            logger.debug(
                f"Persisted {findings_created} findings, "
                f"{findings_duplicates} duplicates detected"
            )

        # 3. Persist synthesized insights with embeddings
        if synthesized_findings:
            # Batch embed all insights
            insight_texts = [f["description"] for f in synthesized_findings]
            insight_embeddings = await vector_store.embed_texts(insight_texts)

            insight_items: list[tuple[SynthesizedInsightCreate, list[float] | None]] = []
            for finding, embedding in zip(synthesized_findings, insight_embeddings, strict=True):
                # Convert evidence_sources from list[str] to list[dict]
                raw_sources = finding.get("evidence_sources", [])
                evidence_sources: list[dict[str, Any]] = [
                    {"url": src} if isinstance(src, str) else src
                    for src in raw_sources
                ]
                insight_data = SynthesizedInsightCreate(
                    run_id=run_id,
                    title=finding["title"],
                    description=finding["description"],
                    frequency_score=finding.get("frequency_score", 1.0),
                    severity=finding.get("severity", "medium"),
                    confidence_score=finding.get("confidence_score"),
                    evidence_sources=evidence_sources,
                    cluster_id=finding.get("cluster_id"),
                )
                insight_items.append((insight_data, embedding))

            await insights_repo.create_many_batch(insight_items)
            insights_created = len(synthesized_findings)
            logger.debug(f"Persisted {insights_created} insights")

        # 4. Update run status to completed
        await runs_repo.update_status(
            run_id,
            "completed",
            execution_time_ms=total_duration_ms,
            # total_tokens would come from LLM tracking - not yet implemented
        )

        # Log completion summary
        severity_counts: dict[str, int] = {}
        for finding in synthesized_findings:
            severity = finding.get("severity", "unknown")
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

        severity_summary = ", ".join(f"{k}: {v}" for k, v in sorted(severity_counts.items()))

        logger.info(
            f"Run {run_id} completed successfully:\n"
            f"  - Tool executions: {successful_tools} success, {failed_tools} failed\n"
            f"  - Total tool duration: {total_duration_ms}ms\n"
            f"  - Findings: {findings_created} new, {findings_duplicates} duplicates\n"
            f"  - Insights: {insights_created}\n"
            f"  - Severity breakdown: {severity_summary or 'none'}"
        )

        return {"current_phase": "complete"}

    except Exception as e:
        logger.error(f"Failed to finalize run {run_id}: {e}", exc_info=True)

        # Update run status to failed
        try:
            await runs_repo.update_status(
                run_id,
                "failed",
                error_log=[{
                    "timestamp": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
                    "type": "finalize_error",
                    "message": str(e),
                }],
            )
        except Exception as update_err:
            logger.error(f"Failed to update run status: {update_err}")

        return {
            "current_phase": "error",
            "errors": [{"type": "finalize_error", "message": str(e)}],
        }
