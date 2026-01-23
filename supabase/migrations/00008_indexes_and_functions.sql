-- Additional indexes and utility functions for Phase 5

-- Foreign key from agent_runs to golden_scenarios (now that table exists)
ALTER TABLE agent_runs
    ADD CONSTRAINT fk_runs_scenario
    FOREIGN KEY (golden_scenario_id)
    REFERENCES golden_scenarios(id)
    ON DELETE SET NULL;

-- ============================================================================
-- Function: search_similar_findings
-- Vector similarity search for findings with cosine distance
-- ============================================================================
CREATE OR REPLACE FUNCTION search_similar_findings(
    query_embedding vector(1536),
    similarity_threshold float DEFAULT 0.85,
    max_results int DEFAULT 20,
    exclude_run_id uuid DEFAULT NULL
)
RETURNS TABLE (
    id uuid,
    run_id uuid,
    content text,
    source_type text,
    source_url text,
    confidence_score numeric,
    relevance_score numeric,
    similarity float
)
LANGUAGE sql STABLE
AS $$
    SELECT
        f.id,
        f.run_id,
        f.content,
        f.source_type,
        f.source_url,
        f.confidence_score,
        f.relevance_score,
        1 - (f.embedding <=> query_embedding) as similarity
    FROM atomic_findings f
    WHERE f.embedding IS NOT NULL
        AND f.is_duplicate = false
        AND (exclude_run_id IS NULL OR f.run_id != exclude_run_id)
        AND 1 - (f.embedding <=> query_embedding) >= similarity_threshold
    ORDER BY f.embedding <=> query_embedding
    LIMIT max_results;
$$;

COMMENT ON FUNCTION search_similar_findings IS 'Vector similarity search for findings using cosine distance';

-- ============================================================================
-- Function: find_duplicate_finding
-- Check for duplicate finding by hash or embedding similarity
-- ============================================================================
CREATE OR REPLACE FUNCTION find_duplicate_finding(
    p_content_hash text,
    p_run_id uuid,
    p_embedding vector(1536) DEFAULT NULL,
    p_similarity_threshold float DEFAULT 0.95
)
RETURNS uuid
LANGUAGE plpgsql STABLE
AS $$
DECLARE
    v_duplicate_id uuid;
BEGIN
    -- First check exact hash match within same run
    SELECT id INTO v_duplicate_id
    FROM atomic_findings
    WHERE content_hash = p_content_hash
        AND run_id = p_run_id
        AND is_duplicate = false
    LIMIT 1;

    IF v_duplicate_id IS NOT NULL THEN
        RETURN v_duplicate_id;
    END IF;

    -- Then check semantic similarity if embedding provided
    IF p_embedding IS NOT NULL THEN
        SELECT id INTO v_duplicate_id
        FROM atomic_findings
        WHERE run_id = p_run_id
            AND embedding IS NOT NULL
            AND is_duplicate = false
            AND 1 - (embedding <=> p_embedding) >= p_similarity_threshold
        ORDER BY embedding <=> p_embedding
        LIMIT 1;
    END IF;

    RETURN v_duplicate_id;
END;
$$;

COMMENT ON FUNCTION find_duplicate_finding IS 'Find duplicate finding by content hash or embedding similarity';

-- ============================================================================
-- Function: get_cross_run_findings
-- Get historical findings from previous runs of same template (Axis R)
-- ============================================================================
CREATE OR REPLACE FUNCTION get_cross_run_findings(
    p_template_id uuid,
    p_current_run_id uuid,
    p_max_age_days int DEFAULT 30,
    p_max_results int DEFAULT 100
)
RETURNS TABLE (
    id uuid,
    run_id uuid,
    content text,
    source_type text,
    source_url text,
    confidence_score numeric,
    relevance_score numeric,
    run_created_at timestamptz
)
LANGUAGE sql STABLE
AS $$
    SELECT
        f.id,
        f.run_id,
        f.content,
        f.source_type,
        f.source_url,
        f.confidence_score,
        f.relevance_score,
        r.created_at as run_created_at
    FROM atomic_findings f
    JOIN agent_runs r ON f.run_id = r.id
    WHERE r.template_id = p_template_id
        AND r.id != p_current_run_id
        AND r.status = 'completed'
        AND r.created_at >= now() - (p_max_age_days || ' days')::interval
        AND f.is_duplicate = false
        AND f.confidence_score IS NOT NULL
    ORDER BY r.created_at DESC, f.confidence_score DESC
    LIMIT p_max_results;
$$;

COMMENT ON FUNCTION get_cross_run_findings IS 'Get historical findings from previous runs of same template for cross-run context';

-- ============================================================================
-- Function: get_run_metrics
-- Aggregate metrics for a completed run
-- ============================================================================
CREATE OR REPLACE FUNCTION get_run_metrics(p_run_id uuid)
RETURNS TABLE (
    tool_count int,
    tool_success_count int,
    tool_failed_count int,
    finding_count int,
    insight_count int,
    critical_count int,
    high_count int,
    total_duration_ms bigint
)
LANGUAGE sql STABLE
AS $$
    SELECT
        (SELECT count(*)::int FROM tool_executions WHERE run_id = p_run_id) as tool_count,
        (SELECT count(*)::int FROM tool_executions WHERE run_id = p_run_id AND status = 'success') as tool_success_count,
        (SELECT count(*)::int FROM tool_executions WHERE run_id = p_run_id AND status = 'failed') as tool_failed_count,
        (SELECT count(*)::int FROM atomic_findings WHERE run_id = p_run_id AND is_duplicate = false) as finding_count,
        (SELECT count(*)::int FROM synthesized_insights WHERE run_id = p_run_id) as insight_count,
        (SELECT count(*)::int FROM synthesized_insights WHERE run_id = p_run_id AND severity = 'critical') as critical_count,
        (SELECT count(*)::int FROM synthesized_insights WHERE run_id = p_run_id AND severity = 'high') as high_count,
        (SELECT coalesce(sum(duration_ms), 0)::bigint FROM tool_executions WHERE run_id = p_run_id) as total_duration_ms;
$$;

COMMENT ON FUNCTION get_run_metrics IS 'Aggregate metrics for a completed research run';
