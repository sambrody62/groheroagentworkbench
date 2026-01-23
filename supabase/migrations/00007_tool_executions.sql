-- Tool Executions table: tracks individual tool invocations

CREATE TABLE tool_executions (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,

    -- Tool info
    tool_name text NOT NULL,
    status text DEFAULT 'pending',

    -- Input/Output
    input_params jsonb DEFAULT '{}',
    output_data jsonb,
    error_message text,

    -- Retry tracking
    retry_count integer DEFAULT 0,

    -- Timestamps
    started_at timestamptz,
    completed_at timestamptz,
    duration_ms integer,

    -- Constraints
    CONSTRAINT valid_tool_status CHECK (status IN ('pending', 'running', 'success', 'failed', 'skipped'))
);

-- Indexes
CREATE INDEX idx_executions_run ON tool_executions (run_id);
CREATE INDEX idx_executions_tool ON tool_executions (tool_name);
CREATE INDEX idx_executions_status ON tool_executions (status);

-- Composite for common query pattern
CREATE INDEX idx_executions_run_tool ON tool_executions (run_id, tool_name);
CREATE INDEX idx_executions_run_status ON tool_executions (run_id, status);

-- Comments
COMMENT ON TABLE tool_executions IS 'Individual tool invocation records within a run';
COMMENT ON COLUMN tool_executions.input_params IS 'Parameters passed to the tool';
COMMENT ON COLUMN tool_executions.output_data IS 'Tool response data (may be large for web scraping)';
COMMENT ON COLUMN tool_executions.retry_count IS 'Number of retry attempts (max 2)';
