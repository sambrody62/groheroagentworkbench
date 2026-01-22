# Code Style & Conventions

## Python Version
- Python 3.11+ required
- Use modern Python features (type hints, `from __future__ import annotations`)

## Type Hints
- **Strict mypy**: All code must pass `mypy --strict`
- Use `from __future__ import annotations` for forward references
- Use `|` union syntax: `str | None` not `Optional[str]`
- Generic types: `list[str]`, `dict[str, int]`
- TypedDict for structured dictionaries

## Imports
- Use `from __future__ import annotations` at top of every file
- Organize with ruff (isort-compatible)
- Prefer absolute imports within the package

## Naming Conventions
- **Classes**: PascalCase (`AgentTemplate`, `ResearchState`)
- **Functions/Methods**: snake_case (`get_settings`, `create_initial_state`)
- **Constants**: UPPER_SNAKE_CASE (`MAX_TOOL_RETRIES`)
- **Private**: Leading underscore (`_internal_method`)
- **Type aliases**: PascalCase

## Pydantic Models
- Inherit from `BaseModel` or custom `DBModel`
- Use `Field()` for validation and documentation
- ConfigDict for model configuration
- Create/Update/Full model pattern for DB entities

## Docstrings
- Use triple-quoted docstrings for modules, classes, and functions
- First line is summary, blank line, then details
- Document parameters for complex functions

## File Structure
```python
"""Module docstring."""

from __future__ import annotations

# Standard library imports
# Third-party imports
# Local imports

# Constants
# Type definitions
# Classes/Functions
```

## Ruff Configuration
- Line length: 100
- Select: E, F, I, N, W, UP, B, C4, SIM
- Ignore: E501 (line too long - using 100 limit)

## Testing
- Use pytest with async support
- Fixtures in conftest.py
- Mock environment variables in tests
- Test files: `test_<module>.py`
