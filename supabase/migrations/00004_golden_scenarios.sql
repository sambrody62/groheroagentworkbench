-- Golden Scenarios table: stores test scenarios with frozen inputs/outputs

CREATE TABLE golden_scenarios (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL,
    description text,

    -- Configuration
    input_query text NOT NULL,
    template_id uuid REFERENCES agent_templates(id) ON DELETE SET NULL,

    -- Frozen data
    mock_tool_outputs jsonb NOT NULL DEFAULT '{}',
    expected_insights jsonb DEFAULT '[]',
    expected_findings jsonb DEFAULT '[]',

    -- Metadata
    is_active boolean DEFAULT true,
    created_at timestamptz DEFAULT now(),

    -- Constraints
    CONSTRAINT unique_scenario_name UNIQUE (name)
);

-- Indexes
CREATE INDEX idx_scenarios_template ON golden_scenarios (template_id);
CREATE INDEX idx_scenarios_active ON golden_scenarios (is_active) WHERE is_active = true;

-- Comments
COMMENT ON TABLE golden_scenarios IS 'Frozen test scenarios for deterministic agent testing';
COMMENT ON COLUMN golden_scenarios.mock_tool_outputs IS 'Map of tool_name to mock output data';
COMMENT ON COLUMN golden_scenarios.expected_insights IS 'Expected synthesized insights for validation';
COMMENT ON COLUMN golden_scenarios.expected_findings IS 'Expected atomic findings for validation';
