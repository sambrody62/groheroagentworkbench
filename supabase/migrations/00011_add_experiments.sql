-- Migration: Add experiments and experiment_variants tables for A/B testing
-- Enables controlled testing with single-axis isolation across 10 GAQF axes

-- ============================================================================
-- Experiments Table
-- ============================================================================

CREATE TABLE experiments (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL,
    description text,

    -- Experiment status
    status text DEFAULT 'draft',

    -- Configuration: which template and axis to test
    base_template_id uuid REFERENCES agent_templates(id) ON DELETE SET NULL,
    varied_axis text NOT NULL,

    -- Input for all variants
    input_query text NOT NULL,

    -- Optional: link to golden scenario for baseline comparison
    golden_scenario_id uuid REFERENCES golden_scenarios(id) ON DELETE SET NULL,

    -- Winner tracking
    winner_variant_id uuid,  -- FK added after experiment_variants created
    winner_ratings jsonb,    -- Structured ratings: {actionability, novelty, accuracy, relevance, efficiency, notes}

    -- Timestamps
    created_at timestamptz DEFAULT now(),
    completed_at timestamptz,

    -- Constraints
    CONSTRAINT valid_experiment_status CHECK (status IN ('draft', 'running', 'completed', 'archived')),
    CONSTRAINT valid_varied_axis CHECK (varied_axis IN ('P', 'C', 'T', 'X', 'E', 'S', 'M', 'R', 'A', 'F')),
    CONSTRAINT unique_experiment_name UNIQUE (name)
);

-- ============================================================================
-- Experiment Variants Table
-- ============================================================================

CREATE TABLE experiment_variants (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    experiment_id uuid NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,

    -- Variant identification
    name text NOT NULL,
    is_control boolean DEFAULT false,

    -- Axis value override (varies based on varied_axis)
    axis_value jsonb NOT NULL,

    -- Linked run (populated after execution)
    run_id uuid REFERENCES agent_runs(id) ON DELETE SET NULL,

    -- Timestamps
    created_at timestamptz DEFAULT now(),

    -- Constraints
    CONSTRAINT unique_variant_per_experiment UNIQUE (experiment_id, name)
);

-- ============================================================================
-- Add FK from experiments.winner_variant_id to experiment_variants
-- ============================================================================

ALTER TABLE experiments
ADD CONSTRAINT fk_winner_variant
    FOREIGN KEY (winner_variant_id)
    REFERENCES experiment_variants(id)
    ON DELETE SET NULL;

-- ============================================================================
-- Add experiment tracking columns to agent_runs
-- ============================================================================

ALTER TABLE agent_runs
ADD COLUMN IF NOT EXISTS experiment_id uuid REFERENCES experiments(id) ON DELETE SET NULL,
ADD COLUMN IF NOT EXISTS variant_id uuid REFERENCES experiment_variants(id) ON DELETE SET NULL;

-- ============================================================================
-- Indexes
-- ============================================================================

-- Experiments indexes
CREATE INDEX idx_experiments_status ON experiments (status);
CREATE INDEX idx_experiments_base_template ON experiments (base_template_id);
CREATE INDEX idx_experiments_created ON experiments (created_at DESC);
CREATE INDEX idx_experiments_varied_axis ON experiments (varied_axis);

-- Experiment variants indexes
CREATE INDEX idx_variants_experiment ON experiment_variants (experiment_id);
CREATE INDEX idx_variants_run ON experiment_variants (run_id) WHERE run_id IS NOT NULL;
CREATE INDEX idx_variants_control ON experiment_variants (experiment_id, is_control) WHERE is_control = true;

-- Agent runs experiment tracking indexes
CREATE INDEX idx_runs_experiment ON agent_runs (experiment_id) WHERE experiment_id IS NOT NULL;
CREATE INDEX idx_runs_variant ON agent_runs (variant_id) WHERE variant_id IS NOT NULL;

-- ============================================================================
-- Comments
-- ============================================================================

COMMENT ON TABLE experiments IS 'A/B testing experiments with single-axis isolation for GAQF framework';
COMMENT ON COLUMN experiments.varied_axis IS 'Which GAQF axis is being tested: P(rompts), C(ontext), T(ools), X(cross-run), E(mbeddings), S(ynthesis), M(odel), R(eranking), A(nalysis), F(ine-tuning)';
COMMENT ON COLUMN experiments.winner_ratings IS 'Structured ratings: {actionability: 1-5, novelty: 1-5, accuracy: 1-5, relevance: 1-5, efficiency: 1-5, notes: text}';

COMMENT ON TABLE experiment_variants IS 'Individual variants within an experiment, each with a specific axis value';
COMMENT ON COLUMN experiment_variants.axis_value IS 'JSON value for the varied axis (format depends on axis type)';
COMMENT ON COLUMN experiment_variants.is_control IS 'True if this variant uses the base template value (control group)';

COMMENT ON COLUMN agent_runs.experiment_id IS 'Links run to an experiment (if run via experiment)';
COMMENT ON COLUMN agent_runs.variant_id IS 'Links run to a specific variant (if run via experiment)';
