#!/usr/bin/env python3
"""Run wrist observation, TCP approach and arrival-view target marking."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tube_sorting.visual_servo.interface.slot_approach_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
