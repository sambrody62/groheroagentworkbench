# Suggested Commands

## Development Setup
```bash
# Install all dependencies (including dev)
uv sync

# Copy environment template and configure
cp .env.example .env
```

## Testing
```bash
# Run all unit tests
uv run pytest tests/unit -v

# Run tests with coverage
uv run pytest tests/unit -v --cov=src/research_agents

# Run specific test file
uv run pytest tests/unit/test_core.py -v

# Run tests matching pattern
uv run pytest tests/unit -v -k "test_config"
```

## Code Quality
```bash
# Run linter (ruff)
uv run ruff check src/ tests/

# Auto-fix linting issues
uv run ruff check src/ tests/ --fix

# Format code
uv run ruff format src/ tests/

# Type checking (strict mode)
uv run mypy src/
```

## Database (Supabase)
```bash
# Migrations are in supabase/migrations/
# Apply via Supabase CLI or dashboard
```

## Running the Application
```bash
# Python scripts
uv run python -m research_agents.<module>

# Streamlit UI (when available)
uv run streamlit run src/research_agents/ui/app.py
```

## Utility Commands (Darwin/macOS)
```bash
# Git operations
git status
git diff
git add -p
git commit -m "message"

# File operations
ls -la
find . -name "*.py"
```
