#!/usr/bin/env python3
"""Interactively record the gripper center in native D435 pixels, without CAN."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from wrist_tube_sorter.interface.pixel_calibration import main

if __name__ == "__main__":
    raise SystemExit(main("gripper_center"))
