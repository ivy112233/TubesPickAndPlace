#!/usr/bin/env python3
"""Load on Enter, align XY at 210 mm, open on O and descend on Z for teaching."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tube_sorting.visual_servo.interface.placement_teaching import main

if __name__ == "__main__":
    raise SystemExit(main())
