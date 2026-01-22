# Task Completion Checklist

Run these commands before marking any task as complete:

## 1. Code Quality Checks
```bash
# Linting - must pass with no errors
uv run ruff check src/ tests/

# Formatting - ensure consistent style
uv run ruff format src/ tests/

# Type checking - strict mode must pass
uv run mypy src/
```

## 2. Testing
```bash
# Run unit tests - all must pass
uv run pytest tests/unit -v

# With coverage if significant changes
uv run pytest tests/unit -v --cov=src/research_agents
```

## 3. Pre-Commit Verification
- [ ] All new code has type hints
- [ ] Docstrings added for public classes/functions
- [ ] No secrets or credentials in code
- [ ] Migrations added if DB schema changed
- [ ] Tests added for new functionality

## 4. Git Hygiene
```bash
# Check status
git status

# Review changes
git diff

# Stage and commit with meaningful message
git add -p
git commit -m "feat: description of change"
```

## Quick One-Liner
```bash
uv run ruff check src/ tests/ && uv run ruff format src/ tests/ && uv run mypy src/ && uv run pytest tests/unit -v
```
