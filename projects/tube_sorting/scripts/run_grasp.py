#!/usr/bin/env python3
"""Keep V4 observation, coarse geometry and servo; replace only tracking."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wrist_tube_sorter.interface.grasp_cli import main


if __name__ == "__main__":
    raise SystemExit(main())
