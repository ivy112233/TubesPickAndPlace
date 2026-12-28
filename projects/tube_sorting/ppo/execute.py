"""Grid02 grip verification."""
from __future__ import annotations

from collections import deque
from statistics import median

import numpy as np

from tube_sorting.common.recording.central_pick import CONTACT_MIN_N, CONTACT_SAMPLES
from tube_sorting.common.workflow import central_auto

from .policy import require


def held(row: dict, profile: dict, samples: deque) -> None:
    central_auto.check_width(row, profile)
    force = row["force_n"]
    require(force is not None and np.isfinite(force) and -3. <= force < 0.,
            "Missing, reversed or out-of-range gripping force")
    # The control loop can read one cached CAN message several times.
    stamp = row["gripper_source_s"]
    if not samples or stamp > samples[-1][0]:
        samples.append((stamp, -force))
    if len(samples) == CONTACT_SAMPLES:
        measured = median(value for _, value in samples)
        require(measured >= CONTACT_MIN_N, f"持管夹持力中位数不足 {measured:.4f} N")
