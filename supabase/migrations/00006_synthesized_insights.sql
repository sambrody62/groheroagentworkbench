-- Synthesized Insights table: clustered and scored findings

CREATE TABLE synthesized_insights (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,

    -- Content
    title text NOT NULL,
    description text NOT NULL,

    -- Scoring
    frequency_score numeric(5,3) DEFAULT 1.0,
    severity text DEFAULT 'medium',
    confidence_score numeric(4,3),

    -- Evidence linking
    evidence_finding_ids uuid[] DEFAULT '{}',
    evidence_sources jsonb DEFAULT '[]',

    -- Clustering
    embedding vector(1536),
    cluster_id text,

    -- Timestamps
    created_at timestamptz DEFAULT now(),

    -- Constraints
    CONSTRAINT valid_severity CHECK (severity IN ('critical', 'high', 'medium', 'low', 'informational')),
    CONSTRAINT valid_frequency CHECK (frequency_score >= 0),
    CONSTRAINT valid_insight_confidence CHECK (confidence_score IS NULL OR (confidence_score >= 0 AND confidence_score <= 1))
);

-- Standard indexes
CREATE INDEX idx_insights_run ON synthesized_insights (run_id);
CREATE INDEX idx_insights_severity ON synthesized_insights (severity);
CREATE INDEX idx_insights_cluster ON synthesized_insights (cluster_id) WHERE cluster_id IS NOT NULL;
CREATE INDEX idx_insights_run_severity ON synthesized_insights (run_id, severity);

-- HNSW index for insight similarity
CREATE INDEX idx_insights_embedding ON synthesized_insights
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN index for evidence_finding_ids array queries
CREATE INDEX idx_insights_evidence ON synthesized_insights USING gin (evidence_finding_ids);

-- Comments
COMMENT ON TABLE synthesized_insights IS 'Clustered and scored findings from synthesis phase';
COMMENT ON COLUMN synthesized_insights.evidence_finding_ids IS 'Array of atomic_findings IDs that support this insight';
COMMENT ON COLUMN synthesized_insights.frequency_score IS 'How often this insight theme appears across sources';
COMMENT ON COLUMN synthesized_insights.cluster_id IS 'Identifier for grouping similar insights';
