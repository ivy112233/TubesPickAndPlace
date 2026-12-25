"""Modular V4 recorded-slot tube handling."""
__version__ = "4.0.0.dev0"

# Standalone scripts may put only this project's src directory on sys.path.
from pathlib import Path as _Path
import sys as _sys

_projects = _Path(__file__).resolve().parents[3]
if (_projects / "common" / "__init__.py").is_file() and str(_projects) not in _sys.path:
    _sys.path.insert(0, str(_projects))


def source_files():
    """Enumerate the import tree, including packages mapped to shared source."""
    root = _Path(__file__).parent
    yield from root.glob("*.py")
    for package in root.iterdir():
        if (package / "__init__.py").is_file():
            yield from package.rglob("*.py")
