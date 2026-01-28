"""Experiments package for A/B testing research agents.

This package provides experiment execution and management for controlled
A/B testing of research agents with single-axis isolation.

The 10 GAQF Axes:
- P: Prompts (instruction_prompt)
- C: Context (target_persona)
- T: Tools (enabled_tools)
- X: Cross-Run Context (cross_run_context)
- E: Embeddings (embedding_model)
- S: Synthesis (similarity_threshold, source_weights)
- M: Model (llm_provider, llm_model)
- R: Reranking (reranker_model)
- A: Analysis (analysis_models)
- F: Fine-tuning (finetune_datasets)
"""

from .runner import ExperimentRunner, apply_axis_override

__all__ = [
    "ExperimentRunner",
    "apply_axis_override",
]
