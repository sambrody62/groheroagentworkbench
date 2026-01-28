# Todo: Experiment System for A/B Testing

**Status**: ✅ COMPLETE
**Created**: 2026-01-27
**File**: claudedocs/todos/2026-01-27-experiment-system-ab-testing.md

## Summary
Building proper experiment tracking for controlled A/B testing with:
- Single-axis isolation (vary one of 10 GAQF axes)
- Sequential variant execution
- Structured winner ratings (5 dimensions)
- Golden dataset promotion

## Phases
1. Database Schema (4 tasks) - P0 ✅ COMPLETE
2. Pydantic Models (4 tasks) - P0 ✅ COMPLETE
3. Repository Layer (8 tasks) - P0 ✅ COMPLETE
4. Execution Logic (5 tasks) - P0 ✅ COMPLETE
5. UI - Builder (5 tasks) - P0 ✅ COMPLETE
6. UI - Results (5 tasks) - P0 ✅ COMPLETE
7. Golden Promotion (4 tasks) - P1 ✅ COMPLETE
8. Integration (5 tasks) - P1 ✅ COMPLETE

## Key Files
- supabase/migrations/00011_add_experiments.sql
- supabase/migrations/00012_golden_promotion.sql (NEW - Phase 7)
- src/research_agents/db/models.py
- src/research_agents/db/repositories/experiment.py
- src/research_agents/db/repositories/scenarios.py (NEW - Phase 7)
- src/research_agents/experiments/runner.py
- app/pages/5_experiments.py
- app/components/experiment_builder.py
- app/components/experiment_results.py
- tests/unit/db/test_experiment_repository.py (NEW - Phase 8)
- tests/integration/test_experiment_runner.py (NEW - Phase 8)

## Design Decisions
- Smart axis-specific UI inputs
- Sequential execution (not parallel)
- Database-only golden storage
- Structured ratings: actionability, novelty, accuracy, relevance, efficiency (1-5)
