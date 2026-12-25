"""Streaming joint references. No camera, robot SDK, or V4 dependencies."""
from __future__ import annotations

import numpy as np

POLICY_HZ = 30
RATE_HZ = 120
SUBSTEPS = RATE_HZ // POLICY_HZ
PERIOD = 1.0 / RATE_HZ


class Spline:
    """Sample a uniform cubic B-spline causally with one reference tick of delay.

    For knots x[i-2], x[i-1], x[i], the exact curve value at knot i-1 is
    (x[i-2] + 4*x[i-1] + x[i])/6. Clamp only the ends, never every PPO
    boundary. Nonnegative weights bound each component and its first difference
    by those of the incoming 120 Hz polygon. FK and limits are checked separately.
    """

    def __init__(self, q: np.ndarray):
        self.a = self.b = np.array(q, dtype=np.float64, copy=True)
        if self.b.shape != (6,) or not np.isfinite(self.b).all():
            raise ValueError("Invalid initial joint vector")

    def sample(self, knot: np.ndarray) -> np.ndarray:
        knot = np.asarray(knot, dtype=np.float64)
        if knot.shape != (6,) or not np.isfinite(knot).all():
            raise ValueError("Invalid joint reference")
        y = (self.a + 4 * self.b + knot) / 6
        self.a, self.b = self.b, knot.copy()
        return y

    def ramp(self, target: np.ndarray, count: int = SUBSTEPS) -> np.ndarray:
        if not isinstance(count, int) or count < SUBSTEPS:
            raise ValueError("A policy interval needs at least four reference ticks")
        return np.stack([self.sample(x) for x in np.linspace(self.b, target, count + 1)[1:]])

    def finish(self) -> np.ndarray:
        """Reach the last reference before contact checks or an intentional dwell."""
        return self.sample(self.b)
