"""Path configuration for the Streamlit application.

This module sets up the Python path to allow importing from both
the src/ directory (research_agents package) and the app/ directory.

Import this module at the top of any Streamlit page file:
    import app.utils.paths  # noqa: F401
"""

from __future__ import annotations

import sys
from pathlib import Path

# Get project root (parent of app directory)
_app_dir = Path(__file__).parent.parent
_project_root = _app_dir.parent

# Add paths for imports
_src_path = str(_project_root / "src")
_root_path = str(_project_root)

if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

if _root_path not in sys.path:
    sys.path.insert(0, _root_path)
