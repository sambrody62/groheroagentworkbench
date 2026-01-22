# GroHero Research Agent Workbench - Implementation Plan

## Project Overview

**Location**: `/Users/sambrody/research_agents`
**Stack**: Python 3.11 + uv + LangGraph + Supabase + Streamlit
**Purpose**: Modular, deterministic research pipeline with 7-Axis GAQF framework for A/B testing

---

## The 7 Axes (GAQF Framework)

| Axis | Variable | Storage Location |
|------|----------|------------------|
| **P** | Prompts | `agent_templates.instruction_prompt` |
| **C** | Context | `agent_templates.target_persona` |
| **T** | Tools | `agent_templates.enabled_tools` + Registry |
| **R** | Retrieval | pgvector similarity search |
| **E** | Embeddings | `agent_templates.embedding_model` (swappable) |
| **S** | Synthesis | Clustering config + source weights |
| **M** | Model | `agent_templates.llm_provider` + `llm_model` |

---

## Project Structure

```
/Users/sambrody/research_agents/
├── pyproject.toml                    # uv package config
├── .env.example                      # Environment template
├── README.md
│
├── src/research_agents/
│   ├── __init__.py
│   │
│   ├── core/                         # Core abstractions
│   │   ├── state.py                  # LangGraph ResearchState TypedDict
│   │   ├── config.py                 # Runtime configuration
│   │   ├── exceptions.py             # Custom exceptions
│   │   └── retry.py                  # Retry logic (2x tools, 3x LLM)
│   │
│   ├── providers/                    # Swappable providers (Axis M + E)
│   │   ├── llm/
│   │   │   ├── base.py               # BaseLLMProvider ABC
│   │   │   ├── openai.py
│   │   │   ├── anthropic.py
│   │   │   ├── huggingface.py
│   │   │   └── factory.py            # Provider factory from DB config
│   │   │
│   │   └── embeddings/
│   │       ├── base.py               # BaseEmbeddingProvider ABC
│   │       ├── openai.py             # text-embedding-3-small/large
│   │       ├── sentence_transformers.py
│   │       └── factory.py
│   │
│   ├── tools/                        # Dynamic Tool Registry (Axis T)
│   │   ├── registry.py               # @register_tool decorator + ToolRegistry
│   │   ├── base.py                   # BaseTool ABC (execute + execute_mock)
│   │   ├── mock_loader.py            # Golden scenario JSON loader
│   │   └── implementations/
│   │       ├── tavily_search.py
│   │       ├── firecrawl_scrape.py
│   │       └── __init__.py
│   │
│   ├── graph/                        # LangGraph pipeline
│   │   ├── builder.py                # StateGraph construction
│   │   ├── nodes/
│   │   │   ├── tool_manager.py       # Dynamic tool execution
│   │   │   ├── extractor.py          # LLM claim extraction
│   │   │   └── synthesizer.py        # Clustering + scoring
│   │   ├── edges.py                  # Conditional routing
│   │   └── checkpointer.py           # PostgreSQL state persistence
│   │
│   ├── db/                           # Database layer
│   │   ├── client.py                 # Supabase client wrapper
│   │   ├── models.py                 # Pydantic models
│   │   └── repositories/
│   │       ├── base.py               # Base CRUD
│   │       ├── templates.py
│   │       ├── runs.py
│   │       ├── findings.py           # Vector search methods
│   │       └── insights.py
│   │
│   ├── retrieval/                    # Axis R - pgvector RAG
│   │   ├── vector_store.py           # Similarity search functions
│   │   └── cross_run_context.py      # none|read_only|full queries
│   │
│   └── synthesis/                    # Axis S
│       ├── clustering.py             # Embedding-based clustering
│       └── scoring.py                # Source weighting
│
├── app/                              # Streamlit UI
│   ├── app.py                        # Main entry point
│   ├── pages/
│   │   ├── 1_build.py                # Template + Scenario config
│   │   ├── 2_run.py                  # Research execution
│   │   ├── 3_results.py              # Findings + Insights viewer
│   │   └── 4_axis_performance.py     # A/B Testing dashboard
│   ├── components/
│   │   ├── template_editor.py
│   │   ├── scenario_editor.py
│   │   ├── run_progress.py
│   │   ├── findings_display.py
│   │   ├── insights_display.py
│   │   └── run_comparison.py
│   └── services/
│       ├── database.py
│       └── runner.py
│
├── supabase/migrations/              # SQL migrations
│   ├── 00001_enable_extensions.sql
│   ├── 00002_agent_templates.sql
│   ├── 00003_agent_runs.sql
│   ├── 00004_golden_scenarios.sql
│   ├── 00005_atomic_findings.sql
│   ├── 00006_synthesized_insights.sql
│   ├── 00007_tool_executions.sql
│   ├── 00008_indexes_and_functions.sql
│   └── 00009_rls_policies.sql
│
├── tests/
│   ├── unit/
│   └── integration/
│
└── golden_scenarios/                 # Frozen test data
    └── scenario_1/
        ├── manifest.json
        └── tools/
            ├── tavily_search.json
            └── firecrawl_scrape.json
```

---

## Database Schema (6 Tables)

### 1. `agent_templates`
```sql
CREATE TABLE agent_templates (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL UNIQUE,
    description text,

    -- Axis P: Prompts
    instruction_prompt text NOT NULL,

    -- Axis C: Context
    target_persona text,

    -- Axis T: Tools
    enabled_tools jsonb NOT NULL DEFAULT '[]',
    negative_constraints jsonb DEFAULT '[]',

    -- Axis E: Embeddings
    embedding_model text NOT NULL DEFAULT 'openai/text-embedding-3-small',

    -- Axis M: Model
    llm_provider text NOT NULL DEFAULT 'openai',
    llm_model text NOT NULL DEFAULT 'gpt-4o',

    -- Axis S: Synthesis
    similarity_threshold numeric(3,2) DEFAULT 0.85,
    source_weights jsonb DEFAULT '{}',

    -- Execution Config
    max_iterations integer DEFAULT 10,
    cross_run_context text DEFAULT 'none', -- none|read_only|full

    -- Metadata
    is_active boolean DEFAULT true,
    version integer DEFAULT 1,
    created_at timestamptz DEFAULT now(),
    updated_at timestamptz DEFAULT now()
);
```

### 2. `agent_runs`
```sql
CREATE TABLE agent_runs (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    template_id uuid REFERENCES agent_templates(id),

    -- Input
    input_query text NOT NULL,

    -- Status
    status text DEFAULT 'running', -- running|completed|partial|failed
    is_test_mode boolean DEFAULT false,
    golden_scenario_id uuid REFERENCES golden_scenarios(id),

    -- Per-run overrides
    cross_run_context text, -- Override template default
    parent_run_id uuid REFERENCES agent_runs(id), -- Run chaining

    -- Tracking
    error_log jsonb DEFAULT '[]',
    total_tokens_used integer DEFAULT 0,
    total_execution_time_ms integer,

    created_at timestamptz DEFAULT now(),
    started_at timestamptz,
    completed_at timestamptz
);
```

### 3. `golden_scenarios`
```sql
CREATE TABLE golden_scenarios (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL UNIQUE,
    description text,

    input_query text NOT NULL,
    template_id uuid REFERENCES agent_templates(id),

    mock_tool_outputs jsonb NOT NULL, -- {tool_name: response}
    expected_insights jsonb DEFAULT '[]',
    expected_findings jsonb DEFAULT '[]',

    is_active boolean DEFAULT true,
    created_at timestamptz DEFAULT now()
);
```

### 4. `atomic_findings`
```sql
CREATE TABLE atomic_findings (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid REFERENCES agent_runs(id) ON DELETE CASCADE,

    content text NOT NULL,
    content_hash text GENERATED ALWAYS AS (encode(sha256(content::bytea), 'hex')) STORED,

    source_url text,
    source_type text NOT NULL, -- reddit, twitter, g2, etc.
    source_metadata jsonb DEFAULT '{}',

    embedding vector(1536),
    embedding_model text,

    confidence_score numeric(3,2),
    relevance_score numeric(3,2),

    is_duplicate boolean DEFAULT false,
    duplicate_of uuid REFERENCES atomic_findings(id),

    extracted_at timestamptz DEFAULT now()
);

-- Vector similarity index
CREATE INDEX idx_findings_embedding ON atomic_findings
    USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
```

### 5. `synthesized_insights`
```sql
CREATE TABLE synthesized_insights (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid REFERENCES agent_runs(id) ON DELETE CASCADE,

    title text NOT NULL,
    description text NOT NULL,

    frequency_score numeric(5,2) DEFAULT 1.0,
    severity text DEFAULT 'medium', -- critical|high|medium|low|informational
    confidence_score numeric(3,2),

    evidence_finding_ids uuid[] DEFAULT '{}',
    evidence_sources jsonb DEFAULT '[]',

    embedding vector(1536),
    cluster_id text,

    created_at timestamptz DEFAULT now()
);
```

### 6. `tool_executions`
```sql
CREATE TABLE tool_executions (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid REFERENCES agent_runs(id) ON DELETE CASCADE,

    tool_name text NOT NULL,
    status text DEFAULT 'pending', -- pending|running|success|failed|skipped

    input_params jsonb DEFAULT '{}',
    output_data jsonb,

    error_message text,
    retry_count integer DEFAULT 0,

    started_at timestamptz,
    completed_at timestamptz,
    duration_ms integer
);
```

---

## LangGraph Pipeline

### State Definition
```python
class ResearchState(TypedDict):
    # Run Configuration
    run_id: UUID
    template_id: UUID
    is_test_mode: bool
    cross_run_context: Literal["none", "read_only", "full"]

    # Input
    target_query: str
    target_persona: dict
    instruction_prompt: str

    # Provider Config (Axis M + E)
    llm_provider: str
    llm_model: str
    embedding_model: str

    # Tool Config (Axis T)
    enabled_tools: list[str]
    pending_tools: list[str]
    retry_queue: list[tuple[str, int]]

    # Results (with reducers for accumulation)
    tool_results: Annotated[list[ToolResult], add]
    extracted_claims: Annotated[list[AtomicClaim], add]
    synthesized_findings: Annotated[list[SynthesizedFinding], add]

    # Execution Control
    current_phase: Literal["tool_execution", "extraction", "synthesis", "complete", "error"]
    errors: Annotated[list[dict], add]

    # Cross-Run Context (Axis R)
    previous_run_findings: list[SynthesizedFinding]

    # Synthesis Config (Axis S)
    clustering_config: dict
    source_weights: dict
```

### Graph Flow
```
START → tool_manager_node → [conditional: more tools?]
              │                        │
              v (no more)              v (yes, loop)
        extractor_node ←──────── tool_manager_node
              │
              v
        synthesizer_node
              │
              v
             END
```

### Node Logic

**tool_manager_node**:
1. Check `is_test_mode` → load mock from golden_scenarios OR execute live
2. Iterate through `enabled_tools`
3. Retry 2x on failure, then skip + log error
4. Store results in `tool_results`

**extractor_node**:
1. Aggregate successful tool outputs
2. Call LLM with instruction_prompt + target_persona
3. Extract atomic claims with confidence scores
4. Apply negative_constraints filter
5. Retry LLM 3x on failure

**synthesizer_node**:
1. Embed claims using configured embedding model
2. Cluster using pgvector similarity (threshold from config)
3. Apply source_weights for scoring
4. Merge with previous_run_findings if cross_run_context != "none"
5. Output synthesized insights

---

## Tool Registry Pattern

```python
class ToolRegistry:
    _tools: dict[str, Type[BaseTool]] = {}

    @classmethod
    def register(cls, name: str):
        def decorator(tool_class):
            cls._tools[name] = tool_class
            return tool_class
        return decorator

    def get_enabled_tools(self, enabled_names: list[str]) -> list[BaseTool]:
        return [self._tools[n]() for n in enabled_names if n in self._tools]

@ToolRegistry.register("tavily_search")
class TavilySearchTool(BaseTool):
    async def execute(self, query, persona, **kwargs) -> dict:
        # Live API call
        ...

    async def execute_mock(self, query, persona, run_id, **kwargs) -> dict:
        # Load from golden_scenarios
        loader = MockDataLoader(scenario_id)
        return loader.get_tool_response("tavily_search", query)
```

---

## Streamlit UI Views

### 1. Build View (`pages/1_build.py`)
- **Template Editor**: Tabs for Prompt, Tools, Persona, Constraints, Model
- **Scenario Editor**: Mock data configuration for regression tests
- **Tool Browser**: See available tools and their schemas
- **Duplication**: Create A/B variants of templates

### 2. Run View (`pages/2_run.py`)
- **Template Selector**: Choose template or ad-hoc
- **Query Input**: Free-text research query
- **Advanced Options**: Test mode toggle, context override
- **Progress Display**: Real-time polling with logs

### 3. Results View (`pages/3_results.py`)
- **Run Browser**: Filter by template, status, date
- **Findings Display**: Expandable cards with sources
- **Insights Display**: Clustered results with frequency/severity
- **Deep Dive**: Trigger follow-up runs on specific findings

### 4. Axis Performance View (`pages/4_axis_performance.py`)
- **Run Selection**: Filter by axis changes (prompt A vs B)
- **Side-by-Side Comparison**: Metrics, findings overlap, config diff
- **Tool Timeline**: Execution waterfall chart
- **Error Analysis**: Breakdown of failures

---

## Implementation Phases

### Phase 1: Foundation (Days 1-3)
- [ ] Initialize project with uv, pyproject.toml
- [ ] Set up Supabase project
- [ ] Apply migrations 00001-00003
- [ ] Implement `core/state.py` - ResearchState TypedDict
- [ ] Implement `db/client.py` - Supabase wrapper
- [ ] Implement `db/models.py` - Pydantic models

### Phase 2: Provider Layer (Days 4-5)
- [ ] Implement `providers/llm/base.py` + factory
- [ ] Implement OpenAI + Anthropic LLM providers
- [ ] Implement `providers/embeddings/base.py` + factory
- [ ] Implement OpenAI + SentenceTransformer embeddings
- [ ] Add provider unit tests

### Phase 3: Tool System (Days 6-7)
- [ ] Implement `tools/registry.py` - decorator pattern
- [ ] Implement `tools/base.py` - BaseTool ABC
- [ ] Implement `tools/mock_loader.py`
- [ ] Implement Tavily + Firecrawl tools
- [ ] Set up golden_scenarios structure

### Phase 4: LangGraph Pipeline (Days 8-11)
- [ ] Implement `graph/nodes/tool_manager.py`
- [ ] Implement `graph/nodes/extractor.py`
- [ ] Implement `graph/nodes/synthesizer.py`
- [ ] Implement `graph/builder.py` + edges
- [ ] Add PostgreSQL checkpointing
- [ ] Integration tests with golden scenarios

### Phase 5: Database Layer (Days 12-13)
- [ ] Apply migrations 00004-00009
- [ ] Implement repositories (templates, runs, findings, insights)
- [ ] Implement vector search functions
- [ ] Implement cross-run context queries
- [ ] Test cross_run_context modes

### Phase 6: Streamlit UI (Days 14-18)
- [ ] Set up app structure with pages
- [ ] Implement Build view (template + scenario editors)
- [ ] Implement Run view with progress polling
- [ ] Implement Results view (findings + insights)
- [ ] Implement Axis Performance view
- [ ] Add session state management

### Phase 7: Integration & Polish (Days 19-21)
- [ ] End-to-end workflow testing
- [ ] Multi-run research flow testing
- [ ] Error handling edge cases
- [ ] Documentation
- [ ] Deployment configuration

---

## Key Architectural Decisions

1. **Multi-run research**: Run 1 finds targets → manual trigger → Run 2-N deep dives
2. **Error handling**: Retry 2x tools, 3x LLM, save partial results, log all failures
3. **Cross-run context**: `none`|`read_only`|`full`, template default + per-run override
4. **Depth control**: `enabled_tools` + `max_iterations` (no separate depth field)
5. **Clustering**: Embedding-based via pgvector, configurable similarity threshold (default 0.85)
6. **Test mode**: `is_test_mode` flag injects frozen JSON from golden_scenarios

---

## Critical Files to Create First

1. `src/research_agents/core/state.py` - Central state definition
2. `src/research_agents/tools/registry.py` - Tool registration system
3. `src/research_agents/graph/builder.py` - LangGraph orchestration
4. `src/research_agents/providers/llm/factory.py` - Swappable LLM providers
5. `supabase/migrations/00002_agent_templates.sql` - Core config table

---

## Dependencies (pyproject.toml)

```toml
[project]
name = "research-agents"
version = "0.1.0"
requires-python = ">=3.11"

dependencies = [
    "langgraph>=0.2.0",
    "langchain-core>=0.3.0",
    "supabase>=2.0.0",
    "pydantic>=2.0.0",
    "pydantic-settings>=2.0.0",
    "streamlit>=1.30.0",
    "openai>=1.0.0",
    "anthropic>=0.20.0",
    "sentence-transformers>=2.2.0",
    "httpx>=0.25.0",
    "numpy>=1.24.0",
    "pandas>=2.0.0",
    "plotly>=5.18.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0.0",
    "pytest-asyncio>=0.21.0",
]
```
