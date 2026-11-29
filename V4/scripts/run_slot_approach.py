#!/usr/bin/env python3
"""Run wrist observation, TCP approach and arrival-view target marking."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wrist_tube_sorter.interface.slot_approach_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
