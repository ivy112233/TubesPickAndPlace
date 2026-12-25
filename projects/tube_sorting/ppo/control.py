"""Grid02 physical limits."""
from __future__ import annotations

import numpy as np

from tube_sorting.common.workflow.central_auto import RELEASE_Z_M
from tube_sorting.common.workflow.central_heights import ALIGN_Z_M, GRIP_Z_MM, SERVO_Z_M
from .policy import require

GRIP = GRIP_Z_MM / 1000
CARRY = .279
LOCAL_SPEED = 10  # Piper SDK percentages, not physical velocities.
TRANSFER_SPEED = 20  # Only for the guarded high MoveL across racks.
TIP = np.array([0., 0., .113])
CELL_PITCH_M = .012545


def speed(percent: int, *, transfer=False) -> int:
    require(type(percent) is int and
            (percent == TRANSFER_SPEED if transfer else 1 <= percent <= LOCAL_SPEED),
            "Wrong high-transfer speed" if transfer else "Speed outside local deployment limit")
    return percent
