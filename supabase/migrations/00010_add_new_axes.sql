-- Migration: Add 3 new axes to agent_templates (R, A, F)
-- Expands GAQF framework from 7 to 10 axes

-- Axis R: Reranking - model for reranking search results
ALTER TABLE agent_templates
ADD COLUMN IF NOT EXISTS reranker_model text DEFAULT NULL;

-- Axis A: Analysis - NLP analysis models to apply
ALTER TABLE agent_templates
ADD COLUMN IF NOT EXISTS analysis_models jsonb DEFAULT '[]';

-- Axis F: Fine-tuning - datasets for fine-tuning
ALTER TABLE agent_templates
ADD COLUMN IF NOT EXISTS finetune_datasets jsonb DEFAULT '[]';

-- Comments
COMMENT ON COLUMN agent_templates.reranker_model IS 'Reranking model: cohere-rerank-v3, jina-reranker-v2, bge-reranker-large';
COMMENT ON COLUMN agent_templates.analysis_models IS 'JSON array of NLP analysis models: finbert, twitter-roberta-sentiment, bert-base-NER, go-emotions';
COMMENT ON COLUMN agent_templates.finetune_datasets IS 'JSON array of fine-tuning dataset references';

-- Update table comment
COMMENT ON TABLE agent_templates IS 'Research agent configurations with 10-axis GAQF parameters (P, C, T, M, E, S, R, A, F + cross-run context)';
