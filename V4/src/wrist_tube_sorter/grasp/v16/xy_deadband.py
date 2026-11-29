"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

import numpy as np

class XYDeadbandAccumulator:
    """Emit a pulse only after consistent fresh-image corrections accumulate."""

    def __init__(self, minimum_m, maximum_m):
        if not (np.isfinite([minimum_m, maximum_m]).all()
                and 0 < minimum_m <= maximum_m <= .005):
            raise ValueError("invalid XY deadband bounds")
        self.minimum = float(minimum_m)
        self.maximum = float(maximum_m)
        self.pending = np.zeros(2)

    def reset(self):
        self.pending[:] = 0

    def update(self, command):
        value = np.asarray(command, dtype=float)
        if value.shape != (2,) or not np.isfinite(value).all():
            raise ValueError("invalid XY deadband command")
        norm = float(np.linalg.norm(value))
        if norm >= self.minimum:
            self.reset()
            return value * min(1., self.maximum / norm), "normal"
        if np.dot(self.pending, value) <= 0:
            self.reset()
        self.pending += value
        accumulated = float(np.linalg.norm(self.pending))
        if accumulated < self.minimum:
            return None, "accumulate"
        # Consume the entire accumulator: no stored pulse survives movement.
        pulse = self.pending * min(1., self.maximum / accumulated)
        self.reset()
        return pulse, "accumulated-pulse"


