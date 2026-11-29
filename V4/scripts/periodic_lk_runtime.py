"""Compatibility import for the standalone script and its existing diagnostics."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wrist_tube_sorter.grasp import periodic_lk_stream as _implementation

sys.modules[__name__] = _implementation
