-- Agent Templates table: stores research agent configurations

CREATE TABLE agent_templates (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL UNIQUE,
    description text,

    -- Axis P: Prompts
    instruction_prompt text NOT NULL,

    -- Axis C: Context
    target_persona text,

    -- Axis T: Tools
    enabled_tools jsonb NOT NULL DEFAULT '[]',
    negative_constraints jsonb DEFAULT '[]',

    -- Axis E: Embeddings
    embedding_model text NOT NULL DEFAULT 'openai/text-embedding-3-small',

    -- Axis M: Model
    llm_provider text NOT NULL DEFAULT 'openai',
    llm_model text NOT NULL DEFAULT 'gpt-4o',

    -- Axis S: Synthesis
    similarity_threshold numeric(3,2) DEFAULT 0.85,
    source_weights jsonb DEFAULT '{}',

    -- Execution Config
    max_iterations integer DEFAULT 10,
    cross_run_context text DEFAULT 'none',

    -- Metadata
    is_active boolean DEFAULT true,
    version integer DEFAULT 1,
    created_at timestamptz DEFAULT now(),
    updated_at timestamptz DEFAULT now(),

    -- Constraints
    CONSTRAINT valid_llm_provider CHECK (llm_provider IN ('openai', 'anthropic')),
    CONSTRAINT valid_cross_run_context CHECK (cross_run_context IN ('none', 'read_only', 'full')),
    CONSTRAINT valid_similarity_threshold CHECK (similarity_threshold >= 0 AND similarity_threshold <= 1),
    CONSTRAINT valid_max_iterations CHECK (max_iterations >= 1 AND max_iterations <= 100)
);

-- Indexes
CREATE INDEX idx_templates_name ON agent_templates (name);
CREATE INDEX idx_templates_active ON agent_templates (is_active) WHERE is_active = true;
CREATE INDEX idx_templates_provider ON agent_templates (llm_provider, llm_model);

-- Updated_at trigger
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$ language 'plpgsql';

CREATE TRIGGER update_agent_templates_updated_at
    BEFORE UPDATE ON agent_templates
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- Comments
COMMENT ON TABLE agent_templates IS 'Research agent configurations with 7-axis GAQF parameters';
COMMENT ON COLUMN agent_templates.enabled_tools IS 'JSON array of tool names from the registry';
COMMENT ON COLUMN agent_templates.cross_run_context IS 'How to use findings from previous runs: none, read_only, or full';
