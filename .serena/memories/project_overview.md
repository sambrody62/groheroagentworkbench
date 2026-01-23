# Research Agents Project Overview

## Purpose
GroHero Research Agent Workbench - A modular research pipeline with 7-Axis GAQF (Generative Agent Quality Framework) for A/B testing agent configurations.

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

## Tech Stack
- **Python**: 3.11+
- **Package Manager**: uv
- **Framework**: LangGraph + LangChain
- **Database**: Supabase (Postgres + pgvector)
- **LLM Providers**: OpenAI, Anthropic
- **Embeddings**: sentence-transformers, OpenAI embeddings
- **Data Validation**: Pydantic v2
- **UI**: Streamlit + Plotly
- **Testing**: pytest, pytest-asyncio
- **Linting**: ruff
- **Type Checking**: mypy (strict mode)

## Project Structure
```
src/research_agents/
├── core/           # Core abstractions (state, config, retry, exceptions)
├── db/             # Database layer (Supabase client, models, repositories)
├── providers/      # LLM & embedding providers (Phase 2)
├── tools/          # Tool registry and implementations (Phase 3)
├── graph/          # LangGraph pipeline (Phase 4)
└── retrieval/      # Vector search (Phase 5)

app/                # Streamlit UI (Phase 6) ✓ COMPLETE
├── app.py          # Main entry point with landing page
├── pages/          # Multi-page Streamlit app
│   ├── 1_build.py  # Template editor (7-axis GAQF)
│   ├── 2_run.py    # Run execution with progress
│   ├── 3_results.py # Findings/insights viewer
│   └── 4_compare.py # A/B comparison with radar chart
├── components/     # Reusable UI components
├── services/       # Business logic layer (sync wrappers)
└── utils/          # Session state, path management

tests/
├── unit/           # Unit tests
└── conftest.py     # Shared fixtures

supabase/
└── migrations/     # SQL migration files

golden_scenarios/   # Test scenarios for agent validation
```

## Launch Commands
```bash
# Run Streamlit UI
streamlit run app/app.py

# Run tests
uv run pytest

# Lint
uv run ruff check .
```

## Key Abstractions
- **AgentTemplate**: Configuration template for research agents (all 7 axes)
- **AgentRun**: Single execution of a template against a query
- **ResearchState**: LangGraph state for pipeline execution
- **ToolResult/AtomicClaim/SynthesizedFinding**: Pipeline data types
