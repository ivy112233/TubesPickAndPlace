#!/usr/bin/env python3
"""Run V4 directly from the project source tree."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wrist_tube_sorter.interface.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
