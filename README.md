# GroHero Research Agent Workbench

A modular research pipeline with 10-Axis GAQF (Generative Agent Quality Framework) for A/B testing agent configurations.

## Features

- **10-Axis Configuration**: Fine-grained control over prompts, context, tools, cross-run retrieval, embeddings, synthesis, models, reranking, analysis, and fine-tuning
- **LangGraph Pipeline**: Robust research pipeline with retry logic, error handling, and state persistence
- **Streamlit UI**: Five-page interface for building, running, viewing, comparing, and experimenting with research runs
- **A/B Testing & Experiments**: Compare configurations side-by-side with radar charts, run controlled experiments varying single axes
- **Cross-Run Context**: Chain research runs with read-only or full context sharing
- **Golden Scenarios**: Deterministic testing with frozen tool outputs, promote experiment winners to golden data
- **Analysis Pipeline**: Sentiment, emotion, and NER enrichment for extracted claims
- **Reranking Support**: Cohere, Jina, and local reranking providers for result optimization

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager
- Supabase account (for database)
- OpenAI API key (for LLM and embeddings)

### Installation

```bash
# Clone the repository
git clone https://github.com/your-org/research-agents.git
cd research-agents

# Install dependencies
uv sync

# Copy environment template
cp .env.example .env
```

### Configuration

Edit `.env` with your credentials:

```bash
# Database
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-anon-key

# LLM Providers
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...

# Tool APIs (optional)
TAVILY_API_KEY=tvly-...
FIRECRAWL_API_KEY=fc-...
```

### Database Setup

```bash
# Link to your Supabase project
supabase link --project-ref your-project-ref

# Apply migrations
supabase db push
```

### Launch the UI

```bash
streamlit run app/app.py
```

Navigate to `http://localhost:8501` to access the workbench.

## Project Structure

```
research-agents/
├── src/research_agents/
│   ├── core/           # State, config, retry, exceptions
│   ├── db/             # Supabase client, models, repositories
│   ├── providers/      # LLM, embedding, and reranking providers
│   ├── tools/          # Tool registry and implementations
│   ├── graph/          # LangGraph pipeline nodes and routing
│   ├── retrieval/      # Vector search and cross-run context
│   ├── synthesis/      # Clustering and scoring algorithms
│   ├── analysis/       # Sentiment, emotion, NER analyzers
│   └── experiments/    # Experiment runner and management
│
├── app/                # Streamlit UI
│   ├── app.py          # Landing page with dashboard
│   ├── pages/
│   │   ├── 1_build.py      # Template editor (10-axis GAQF)
│   │   ├── 2_run.py        # Run execution with progress
│   │   ├── 3_results.py    # Findings/insights viewer
│   │   ├── 4_compare.py    # A/B comparison with radar chart
│   │   └── 5_experiments.py # Experiment builder and results
│   ├── components/     # Reusable UI components
│   └── services/       # Business logic layer
│
├── tests/
│   ├── unit/           # Unit tests
│   ├── integration/    # Integration tests
│   └── e2e/            # End-to-end workflow tests
│
├── supabase/migrations/ # SQL migration files
└── golden_scenarios/    # Frozen test data
```

## The 10 Axes (GAQF Framework)

| Axis | Variable | Description | Storage |
|------|----------|-------------|---------|
| **P** | Prompts | Instruction prompts guiding extraction | `instruction_prompt` |
| **C** | Context | Target persona for analysis | `target_persona` |
| **T** | Tools | Enabled tool set for data gathering | `enabled_tools` |
| **X** | Cross-Run | Cross-run context mode | `cross_run_context` |
| **E** | Embeddings | Embedding model for clustering | `embedding_model` |
| **S** | Synthesis | Clustering threshold and weights | `similarity_threshold`, `source_weights` |
| **M** | Model | LLM provider and model | `llm_provider`, `llm_model` |
| **R** | Reranking | Reranker model for result optimization | `reranker_model` |
| **A** | Analysis | Analysis models (sentiment, NER, emotion) | `analysis_models` |
| **F** | Fine-tuning | Fine-tuning datasets (reserved) | `finetune_datasets` |

## Usage

### Creating a Template

1. Navigate to **Build** page
2. Configure each axis:
   - **Prompts (P)**: Write extraction instructions
   - **Context (C)**: Define target persona
   - **Tools (T)**: Select enabled tools (tavily_search, firecrawl_scrape)
   - **Cross-Run (X)**: Set context mode (none, read_only, full)
   - **Embeddings (E)**: Choose embedding model
   - **Synthesis (S)**: Set clustering threshold and source weights
   - **Model (M)**: Choose LLM provider/model
   - **Reranking (R)**: Select reranker (cohere, jina, local, or none)
   - **Analysis (A)**: Enable analysis enrichments (sentiment, emotion, ner)
   - **Fine-tuning (F)**: Configure fine-tuning datasets (future)
3. Save the template

### Running Research

1. Navigate to **Run** page
2. Select a template
3. Enter your research query
4. Optionally enable test mode (uses golden scenario data)
5. Click **Run Research**
6. Monitor progress in real-time

### Viewing Results

1. Navigate to **Results** page
2. Select a completed run
3. View:
   - **Findings**: Individual claims with sources
   - **Insights**: Synthesized findings with severity
4. Export to JSON or CSV

### A/B Comparison

1. Navigate to **Compare** page
2. Select 2-4 runs to compare
3. View:
   - **10-Axis Radar Chart**: Visual comparison
   - **Metrics Comparison**: Tokens, duration, counts
   - **Configuration Diff**: What changed between runs
   - **Insight Overlap**: Shared vs unique findings

### Running Experiments

1. Navigate to **Experiments** page
2. Create a new experiment:
   - Select base template
   - Choose axis to vary (P, C, T, X, E, S, M, R, A, or F)
   - Define variant configurations
   - Optionally use golden scenario for deterministic testing
3. Run the experiment
4. Review results and select winner
5. Optionally promote winning run to golden scenario

## Pipeline Architecture

```
START → initialize → tool_manager → [retry_router] → extract_claims → analyze → rerank → synthesize → finalize → END
                           ↑              │
                           └──────────────┘ (retry up to 2x)
```

### Nodes

- **initialize**: Load template, validate tools, set up state
- **tool_manager**: Execute tools in parallel with retry logic
- **extract_claims**: LLM extraction of atomic claims from tool results
- **analyze**: Enrich claims with sentiment, emotion, and NER analysis (Axis A)
- **rerank**: Reorder claims by relevance using reranking models (Axis R)
- **synthesize**: Cluster claims, calculate scores, classify severity
- **finalize**: Persist results to database

### Error Handling

- Tools retry up to 2 times on transient failures
- LLM calls retry up to 3 times with exponential backoff
- Partial results are preserved when some tools fail
- All errors are logged for debugging

## Development

### Running Tests

```bash
# All tests
uv run pytest -v

# Unit tests only
uv run pytest tests/unit -v

# Integration tests
uv run pytest tests/integration -v

# E2E workflow tests
uv run pytest tests/e2e -v

# With coverage
uv run pytest --cov=src/research_agents --cov-report=html
```

### Code Quality

```bash
# Linting
uv run ruff check src/ app/ tests/

# Auto-fix
uv run ruff check --fix src/ app/ tests/

# Type checking
uv run mypy src/research_agents
```

### Adding a New Tool

1. Create `src/research_agents/tools/implementations/your_tool.py`:

```python
from research_agents.tools.base import BaseTool, ToolContext
from research_agents.tools.registry import register_tool
from research_agents.core.state import ToolResult

@register_tool("your_tool")
class YourTool(BaseTool):
    @property
    def name(self) -> str:
        return "your_tool"

    @property
    def description(self) -> str:
        return "Description of what your tool does"

    @property
    def requires_api_key(self) -> bool:
        return True

    async def execute(self, context: ToolContext) -> ToolResult:
        # Implement live execution
        ...

    async def execute_mock(self, context: ToolContext) -> ToolResult:
        # Implement mock execution for testing
        ...
```

2. Add to `__init__.py` for auto-registration
3. Create golden scenario data in `golden_scenarios/`

### Adding an Analysis Provider (Axis A)

Analysis providers enrich extracted claims with additional metadata.

```python
from research_agents.analysis.base import BaseAnalyzer
from research_agents.analysis.registry import register_analyzer

@register_analyzer("your_analyzer")
class YourAnalyzer(BaseAnalyzer):
    async def analyze(self, text: str) -> dict:
        # Return analysis results
        return {"score": 0.8, "labels": ["positive"]}
```

Built-in analyzers: `sentiment`, `emotion`, `ner`

### Adding a Reranking Provider (Axis R)

Reranking providers reorder claims by relevance to the query.

```python
from research_agents.providers.reranking.base import BaseReranker
from research_agents.providers.registry import register_reranker

@register_reranker("your_reranker")
class YourReranker(BaseReranker):
    async def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        # Return list of (index, score) tuples
        return [(0, 0.95), (2, 0.87), (1, 0.72)]
```

Built-in rerankers: `cohere`, `jina`, `local`

## Experiments (A/B Testing)

The experiment system allows controlled testing of single-axis variations.

### Experiment Workflow

1. **Create Experiment**: Define base template and axis to vary
2. **Configure Variants**: Set different values for the varied axis
3. **Run Experiment**: Execute all variants (optionally with golden scenario)
4. **Compare Results**: View side-by-side metrics and radar charts
5. **Select Winner**: Rate variants and choose the best configuration
6. **Promote to Golden**: Optionally save winning run as a golden scenario

### Varied Axis Options

| Axis | What You Can Test |
|------|-------------------|
| **P** | Different prompt instructions |
| **C** | Different target personas |
| **T** | Different tool combinations |
| **M** | Different LLM models (GPT-4 vs Claude) |
| **E** | Different embedding models |
| **S** | Different clustering thresholds |
| **R** | Different reranking models |
| **A** | Different analysis enrichments |

## Golden Data Testing

The `golden_scenarios/` directory contains reproducible test scenarios.

### Scenario Structure

```
golden_scenarios/
├── scenario_001_competitor_research/
│   ├── manifest.json          # Scenario metadata
│   └── tools/
│       ├── tavily_search.json # Mock search results
│       └── firecrawl_scrape.json # Mock scrape results
```

### Running with Golden Data

1. Enable **Test Mode** on the Run page
2. Select a golden scenario
3. Pipeline uses frozen tool outputs for deterministic testing

## Deployment

### Docker

```bash
# Build image
docker build -t research-agents .

# Run container
docker run -p 8501:8501 --env-file .env research-agents
```

### Cloud Platforms

The Streamlit app can be deployed to:
- **Streamlit Cloud**: Connect your GitHub repo
- **Railway**: Use the provided Dockerfile
- **Render**: Use the provided Dockerfile
- **Google Cloud Run**: Build and deploy container

## API Reference

### Core State

```python
from research_agents.core.state import create_initial_state

state = create_initial_state(
    run_id=uuid4(),
    template_id=uuid4(),
    target_query="Your research query",
    instruction_prompt="Extraction instructions",
    enabled_tools=["tavily_search", "firecrawl_scrape"],
    llm_provider="openai",
    llm_model="gpt-4o",
    embedding_model="openai/text-embedding-3-small",
)
```

### Running the Pipeline

```python
from research_agents.graph import build_research_graph

graph = build_research_graph()
result = await graph.ainvoke(state)

print(f"Phase: {result['current_phase']}")
print(f"Findings: {len(result['synthesized_findings'])}")
```

### Synthesis Module

```python
from research_agents.synthesis import (
    cluster_by_similarity,
    calculate_cluster_confidence,
    calculate_frequency_score,
)

# Cluster embeddings
clusters = cluster_by_similarity(embeddings, threshold=0.85)

# Calculate scores
confidence = calculate_cluster_confidence(claims, cluster_indices, source_weights)
frequency = calculate_frequency_score(cluster_size, max_cluster_size)
```

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes
4. Run tests: `uv run pytest`
5. Run linting: `uv run ruff check --fix .`
6. Commit: `git commit -m "feat: your feature"`
7. Push: `git push origin feature/your-feature`
8. Open a Pull Request

## License

MIT License - see LICENSE file for details.
