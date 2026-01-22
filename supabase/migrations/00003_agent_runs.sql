-- Agent Runs table: tracks research pipeline executions

CREATE TABLE agent_runs (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    template_id uuid REFERENCES agent_templates(id) ON DELETE SET NULL,

    -- Input
    input_query text NOT NULL,

    -- Status
    status text DEFAULT 'running',
    is_test_mode boolean DEFAULT false,
    golden_scenario_id uuid, -- Will reference golden_scenarios when created

    -- Per-run overrides
    cross_run_context text,
    parent_run_id uuid REFERENCES agent_runs(id) ON DELETE SET NULL,

    -- Tracking
    error_log jsonb DEFAULT '[]',
    total_tokens_used integer DEFAULT 0,
    total_execution_time_ms integer,

    -- Timestamps
    created_at timestamptz DEFAULT now(),
    started_at timestamptz,
    completed_at timestamptz,

    -- Constraints
    CONSTRAINT valid_run_status CHECK (status IN ('running', 'completed', 'partial', 'failed')),
    CONSTRAINT valid_run_cross_context CHECK (
        cross_run_context IS NULL
        OR cross_run_context IN ('none', 'read_only', 'full')
    )
);

-- Indexes
CREATE INDEX idx_runs_template ON agent_runs (template_id);
CREATE INDEX idx_runs_status ON agent_runs (status);
CREATE INDEX idx_runs_created ON agent_runs (created_at DESC);
CREATE INDEX idx_runs_parent ON agent_runs (parent_run_id) WHERE parent_run_id IS NOT NULL;
CREATE INDEX idx_runs_test_mode ON agent_runs (is_test_mode) WHERE is_test_mode = true;

-- Composite index for common query patterns
CREATE INDEX idx_runs_template_status_created ON agent_runs (template_id, status, created_at DESC);

-- Comments
COMMENT ON TABLE agent_runs IS 'Individual research pipeline execution records';
COMMENT ON COLUMN agent_runs.parent_run_id IS 'Links deep-dive runs to their parent runs';
COMMENT ON COLUMN agent_runs.error_log IS 'JSON array of error objects with timestamp, type, and message';
