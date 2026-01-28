# Research Agents Project Overview

## Purpose
GroHero Research Agent Workbench - A modular research pipeline with 10-Axis GAQF (Generative Agent Quality Framework) for A/B testing agent configurations.

## The 10 Axes (GAQF Framework)
| Axis | Variable | Description |
|------|----------|-------------|
| **P** | Prompts | Instruction prompts |
| **C** | Context | Target persona |
| **T** | Tools | Enabled tool set |
| **X** | Cross-Run | Context mode (none/read_only/full) |
| **E** | Embeddings | Embedding model |
| **S** | Synthesis | Clustering config |
| **M** | Model | LLM provider/model |
| **R** | Reranking | Reranker model (Cohere, Jina, BGE) |
| **A** | Analysis | NLP analysis models (sentiment, NER, emotion) |
| **F** | Fine-tuning | Fine-tuning datasets |

## Tech Stack
- **Python**: 3.11+
- **Package Manager**: uv
- **Framework**: LangGraph + LangChain
- **Database**: Supabase (Postgres + pgvector)
- **LLM Providers**: OpenAI, Anthropic
- **Embeddings**: sentence-transformers, OpenAI embeddings
- **Rerankers**: Cohere, Jina, BGE cross-encoders
- **Analysis**: transformers (FinBERT, RoBERTa, GoEmotions), flair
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
├── providers/      # LLM, embedding, and reranking providers
│   ├── llm/        # OpenAI, Anthropic
│   ├── embedding/  # OpenAI, sentence-transformers
│   └── reranking/  # Cohere, Jina, local BGE
├── analysis/       # NLP analysis providers (sentiment, NER, emotion)
├── tools/          # Tool registry and implementations
├── graph/          # LangGraph pipeline (10-axis GAQF)
│   └── nodes/      # initialize, tool_manager, extract, rerank, analyze, synthesize, finalize
└── retrieval/      # Vector search

app/                # Streamlit UI
├── app.py          # Main entry point with landing page
├── pages/          # Multi-page Streamlit app
│   ├── 1_build.py  # Template editor (10-axis GAQF with 9 tabs)
│   ├── 2_run.py    # Run execution with progress
│   ├── 3_results.py # Findings/insights viewer
│   └── 4_compare.py # A/B comparison with radar chart
├── components/     # Reusable UI components
├── services/       # Business logic layer (sync wrappers)
└── utils/          # Session state, path management

tests/
├── unit/           # Unit tests (242 tests)
└── conftest.py     # Shared fixtures

supabase/
└── migrations/     # SQL migration files (00001-00010)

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
- **AgentTemplate**: Configuration template for research agents (all 10 axes)
- **AgentRun**: Single execution of a template against a query
- **ResearchState**: LangGraph state for pipeline execution
- **ToolResult/AtomicClaim/SynthesizedFinding**: Pipeline data types
- **RerankerProvider**: Protocol for reranking (Cohere, Jina, BGE)
- **AnalysisProvider**: Protocol for NLP analysis (sentiment, NER, emotion)

## Pipeline Flow
```
initialize → tool_manager → [retry] → extract_claims → rerank → analyze → synthesize → finalize
                                                          ↑         ↑
                                                      (Axis R)  (Axis A)
```
