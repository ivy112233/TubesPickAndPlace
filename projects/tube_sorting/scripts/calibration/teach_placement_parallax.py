#!/usr/bin/env python3
"""Load on Enter, align XY at 210 mm, open on O and descend on Z for teaching."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from wrist_tube_sorter.interface.placement_teaching import main

if __name__ == "__main__":
    raise SystemExit(main())
