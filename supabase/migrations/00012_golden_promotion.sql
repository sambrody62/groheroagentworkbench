-- Golden Scenario Promotion: Add source tracking for experiment-promoted scenarios

-- Add source tracking columns
ALTER TABLE golden_scenarios
ADD COLUMN source_experiment_id uuid REFERENCES experiments(id) ON DELETE SET NULL,
ADD COLUMN source_run_id uuid REFERENCES agent_runs(id) ON DELETE SET NULL;

-- Unique constraint to prevent duplicate promotions of the same run
-- Partial unique constraint: only enforced when source_run_id is not null
CREATE UNIQUE INDEX idx_golden_source_run_unique ON golden_scenarios (source_run_id)
WHERE source_run_id IS NOT NULL;

-- Index for finding scenarios by source experiment
CREATE INDEX idx_golden_source_experiment ON golden_scenarios (source_experiment_id)
WHERE source_experiment_id IS NOT NULL;

-- Comments
COMMENT ON COLUMN golden_scenarios.source_experiment_id IS 'If promoted from experiment, the source experiment';
COMMENT ON COLUMN golden_scenarios.source_run_id IS 'If promoted from experiment, the winning run';
