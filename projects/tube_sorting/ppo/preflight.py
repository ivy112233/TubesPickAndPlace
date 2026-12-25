"""Load the calibrated V4 rack profile."""
from __future__ import annotations

from pathlib import Path

from tube_sorting.common.workflow import central_batch
from tube_sorting.common.workflow.config import Config

from .policy import require

REFERENCE = Path("output/runs/central_placement/D9_tube_teach_20261213_200923/placement_reference.json")
OBS2 = Path("output/runs/central_grasp/20261214_163754_564884_box1_H8")


def v4_profile(pair: tuple) -> dict:
    require(pair[0][0] == "A" and pair[1][0] == "B", "V4 handles box 1 to box 2")
    cfg = Config.load()
    profile = central_batch.rack_profile(cfg, None, pair[0][1:], pair[1][1:], REFERENCE)
    central_batch.preflight_rack(cfg, profile)
    return profile
