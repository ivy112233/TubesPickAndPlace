"""Box transfer project."""

# Standalone scripts may put only this project's src directory on sys.path.
from pathlib import Path as _Path
import sys as _sys

_projects = _Path(__file__).resolve().parents[3]
if (_projects / "common" / "__init__.py").is_file() and str(_projects) not in _sys.path:
    _sys.path.insert(0, str(_projects))
