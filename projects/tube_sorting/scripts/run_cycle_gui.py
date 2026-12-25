#!/usr/bin/env python3
"""Start the V4 PPO rack-selection GUI without installing packages."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wrist_tube_sorter.interface.gui import main

if __name__ == "__main__":
    raise SystemExit(main())
