# GroHero Research Agent Workbench

A modular research pipeline with 7-Axis GAQF framework for A/B testing agent configurations.

## Quick Start

```bash
# Install dependencies
uv sync

# Copy environment template
cp .env.example .env
# Edit .env with your credentials

# Run tests
uv run pytest tests/unit -v
```

## Project Structure

```
src/research_agents/
├── core/           # Core abstractions (state, config, retry)
├── db/             # Database layer (Supabase client, models)
├── providers/      # LLM & embedding providers (Phase 2)
├── tools/          # Tool registry and implementations (Phase 3)
├── graph/          # LangGraph pipeline (Phase 4)
└── retrieval/      # Vector search (Phase 5)
```

## The 7 Axes (GAQF Framework)

| Axis | Variable | Description |
|------|----------|-------------|
| **P** | Prompts | Instruction prompts |
| **C** | Context | Target persona |
| **T** | Tools | Enabled tool set |
| **R** | Retrieval | Cross-run context |
| **E** | Embeddings | Embedding model |
| **S** | Synthesis | Clustering config |
| **M** | Model | LLM provider/model |
