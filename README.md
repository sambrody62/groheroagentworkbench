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

## Golden Data Testing

The `golden_scenarios/` directory contains reproducible test scenarios for validating agent behavior across configuration changes.

### How It Works

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Golden Input   │────▶│   Agent Run      │────▶│  Compare Output │
│  (query + axes) │     │  (deterministic) │     │  vs Golden Data │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

1. **Capture**: Run an agent with a known configuration (all 7 axes pinned) and save the output as "golden data"
2. **Replay**: Re-run the same scenario after code/config changes
3. **Compare**: Diff outputs to detect regressions or validate improvements

### Scenario Structure

```
golden_scenarios/
├── competitive_analysis/
│   ├── input.json          # Query + 7-axis configuration
│   ├── golden_output.json  # Expected results (claims, findings)
│   └── metadata.yaml       # Scenario description, tags, thresholds
├── market_research/
│   └── ...
└── README.md               # Scenario catalog
```

### Example Scenario (`input.json`)

```json
{
  "query": "Research AI customer service market leaders",
  "template": {
    "instruction_prompt": "Analyze competitive landscape...",
    "persona_context": "Senior market analyst",
    "enabled_tools": ["tavily_search", "firecrawl_scrape"],
    "llm_provider": "anthropic",
    "llm_model": "claude-sonnet-4-20250514",
    "embedding_provider": "openai",
    "embedding_model": "text-embedding-3-small"
  }
}
```

### Running Golden Tests

```bash
# Run all golden scenarios
uv run pytest tests/golden -v

# Run specific scenario
uv run pytest tests/golden -k "competitive_analysis"

# Update golden data after intentional changes
uv run pytest tests/golden --update-golden
```

### Comparison Modes

| Mode | Use Case | Tolerance |
|------|----------|-----------|
| **Exact** | Deterministic outputs (temp=0) | 0% diff |
| **Semantic** | LLM outputs with variation | Embedding similarity > 0.95 |
| **Structural** | Schema validation only | Keys match, types correct |

### Benefits

- **Regression Detection**: Catch unintended behavior changes early
- **A/B Validation**: Compare outputs between axis configurations
- **CI Integration**: Automated quality gates in pull requests
- **Reproducibility**: Pin all variables for debugging and analysis
