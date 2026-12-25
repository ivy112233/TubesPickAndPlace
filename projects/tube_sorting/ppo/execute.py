"""Grid02 grip verification."""
from __future__ import annotations

import numpy as np

from wrist_tube_sorter.recording.central_pick import CONTACT_MIN_N
from wrist_tube_sorter.workflow import central_auto

from .policy import require


def held(row: dict, profile: dict) -> None:
    central_auto.check_width(row, profile)
    force = row["force_n"]
    require(force is not None and np.isfinite(force) and -3. <= force <= -CONTACT_MIN_N,
            "Missing or reversed gripping force")
