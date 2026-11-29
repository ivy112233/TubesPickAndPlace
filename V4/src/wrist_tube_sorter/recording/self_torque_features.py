"""Two causal J3 change features, independent of other recordings or labels."""

from collections import deque
import math

FEATURE_FIELDS = ["j3_window_mean_diff_nm", "j3_fast_slow_diff_nm",
                  "j3_window_ready", "j3_fast_slow_ready"]
FEATURE_METADATA = {
    "version": 1,
    "input": "joint3_torque_nm, joint3_source_unix_s; distinct SDK frames only",
    "window_mean_diff": "abs(mean(last160ms) - mean(preceding640ms))",
    "fast_slow_diff": "abs(EWMA(tau=80ms) - EWMA(tau=640ms))",
    "initialization": "first descending frame; baseline excluded; gap>250ms resets",
    "warmup_s": {"window_mean_diff": .8, "fast_slow_diff": .64},
    "threshold": None,
    "use": "record and plot only; not a contact label or motion stop trigger",
}


class J3ChangeFeatures:
    """Keep a bounded past buffer and update using SDK source timestamps."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Discard history when a new descent starts or feedback is interrupted."""
        self.samples = deque()
        self.first = self.last = None
        self.fast = self.slow = None
        self.values = dict(zip(FEATURE_FIELDS, [math.nan, math.nan, 0, 0]))

    def prime_moving_reference(self, stamp: float, torque_nm: float, rate_hz: float):
        """Initialize filter history with a measured free-motion torque prior.

        This is filter state, not additional sensor observations. It prevents a
        stationary-to-moving friction change from entering the long window as
        contact evidence. Call at the first measured downward movement, before
        consuming that frame's actual torque; raw telemetry is never changed.
        """
        if not all(math.isfinite(v) for v in (stamp, torque_nm, rate_hz)) or rate_hz <= 0:
            raise ValueError("Moving torque reference and sampling rate must be finite")
        self.reset()
        count = math.ceil(.8*rate_hz)+2
        for index in range(count, 0, -1):
            self.update(stamp-index/rate_hz, torque_nm)

    def update(self, stamp: float, torque: float) -> dict:
        """Return SI-unit features; repeated SDK frames never advance state."""
        stamp, torque = float(stamp), float(torque)
        if not math.isfinite(stamp) or not math.isfinite(torque):
            self.reset()
            return self.values.copy()
        if self.last is not None:
            if stamp == self.last:
                return self.values.copy()
            if stamp < self.last or stamp-self.last > .25:
                self.reset()
        if self.first is None:
            self.first = stamp
            self.fast = self.slow = torque
        else:
            dt = stamp-self.last
            self.fast += -math.expm1(-dt/.08)*(torque-self.fast)
            self.slow += -math.expm1(-dt/.64)*(torque-self.slow)
        self.last = stamp
        self.samples.append((stamp, torque))
        # Absolute SDK timestamps have sub-microsecond floating-point rounding.
        epsilon = 1e-6
        while self.samples and self.samples[0][0] <= stamp-.8+epsilon:
            self.samples.popleft()
        elapsed = stamp-self.first
        if elapsed >= .64-epsilon:
            self.values.update(j3_fast_slow_diff_nm=abs(self.fast-self.slow),
                               j3_fast_slow_ready=1)
        if elapsed >= .8-epsilon:
            recent = [v for t, v in self.samples if t > stamp-.16+epsilon]
            earlier = [v for t, v in self.samples if t <= stamp-.16+epsilon]
            if recent and earlier:
                self.values.update(j3_window_mean_diff_nm=abs(
                    sum(recent)/len(recent)-sum(earlier)/len(earlier)), j3_window_ready=1)
        return self.values.copy()
