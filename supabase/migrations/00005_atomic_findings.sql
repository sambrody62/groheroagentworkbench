-- Atomic Findings table: individual claims extracted from tool results

CREATE TABLE atomic_findings (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,

    -- Content
    content text NOT NULL,
    content_hash text GENERATED ALWAYS AS (encode(digest(content, 'sha256'), 'hex')) STORED,

    -- Source attribution
    source_url text,
    source_type text NOT NULL,
    source_metadata jsonb DEFAULT '{}',

    -- Vector embedding (1536 for OpenAI text-embedding-3-small)
    embedding vector(1536),
    embedding_model text,

    -- Scoring
    confidence_score numeric(4,3),
    relevance_score numeric(4,3),

    -- Duplicate detection
    is_duplicate boolean DEFAULT false,
    duplicate_of uuid REFERENCES atomic_findings(id) ON DELETE SET NULL,

    -- Timestamps
    extracted_at timestamptz DEFAULT now(),

    -- Constraints
    CONSTRAINT valid_confidence CHECK (confidence_score IS NULL OR (confidence_score >= 0 AND confidence_score <= 1)),
    CONSTRAINT valid_relevance CHECK (relevance_score IS NULL OR (relevance_score >= 0 AND relevance_score <= 1))
);

-- Standard indexes
CREATE INDEX idx_findings_run ON atomic_findings (run_id);
CREATE INDEX idx_findings_source_type ON atomic_findings (source_type);
CREATE INDEX idx_findings_duplicate ON atomic_findings (duplicate_of) WHERE duplicate_of IS NOT NULL;
CREATE INDEX idx_findings_content_hash ON atomic_findings (content_hash);
CREATE INDEX idx_findings_not_duplicate ON atomic_findings (run_id, is_duplicate) WHERE is_duplicate = false;

-- HNSW index for vector similarity search
-- Using cosine distance which is standard for text embeddings
-- Parameters: m=16 (connections per node), ef_construction=64 (build-time accuracy)
CREATE INDEX idx_findings_embedding ON atomic_findings
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Comments
COMMENT ON TABLE atomic_findings IS 'Individual claims extracted from research tool results';
COMMENT ON COLUMN atomic_findings.embedding IS 'Vector embedding for semantic similarity (1536 dims for OpenAI)';
COMMENT ON COLUMN atomic_findings.content_hash IS 'SHA256 hash for exact duplicate detection';
COMMENT ON COLUMN atomic_findings.source_type IS 'Source category: reddit, twitter, g2, news, etc.';
