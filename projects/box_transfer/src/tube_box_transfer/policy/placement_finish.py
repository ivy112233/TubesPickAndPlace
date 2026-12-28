"""Read-only end detector for the 30 Hz ACT placement policies."""
from collections import deque

import numpy as np

from ..motion.relative_tcp import PushYAggregation
from . import roll_jepa


class PostPushFinish:
    """Gate quiet 50-step predictions on an observed push followed by retreat."""

    horizon = 50
    min_advance_m = .070
    min_retreat_m = .015
    max_prediction_m = .005
    max_span_m = .002
    window = 16  # 15 elapsed intervals at 30 Hz

    def __init__(self):
        # Only observe the existing release -> close -> push sequence. Never call apply().
        self.phase = PushYAggregation()
        self.events = self.phase.events
        self.start_y = None
        self.peak_y = None
        self.last_tick = None
        self.quiet = deque(maxlen=self.window)
        self.done = False
        self.report = dict(events=self.events, min_advance_mm=self.min_advance_m*1000,
                           min_retreat_mm=self.min_retreat_m*1000,
                           prediction_limit_mm=self.max_prediction_m*1000,
                           span_limit_mm=self.max_span_m*1000, window_ticks=self.window)

    def update(self, tick: int, xyz: np.ndarray, width: float, chunk: np.ndarray | None) -> None:
        if self.done:
            return
        y = float(xyz[1])
        self.phase.update(tick, y, xyz[2], width)
        if "push" not in self.events:
            return
        if self.start_y is None:
            self.start_y = self.peak_y = y
        self.peak_y = max(self.peak_y, y)
        if self.peak_y < self.start_y + self.min_advance_m:
            return
        self.events.setdefault("advance", tick)
        if tick - 1 != self.last_tick:
            self.quiet.clear()
        self.last_tick = tick
        retreat = self.peak_y - y
        if y > self.peak_y - self.min_retreat_m:
            self.quiet.clear()
            return
        self.events.setdefault("withdraw", tick)
        if chunk is None:
            self.quiet.clear()
            return
        # Each relative target uses this query's measured TCP as its anchor.
        distance = float(np.linalg.norm(chunk[:, :3], axis=1).max())
        if not np.isfinite(distance) or distance > self.max_prediction_m:
            self.quiet.clear()
            return
        self.quiet.append((xyz.copy(), distance))
        if len(self.quiet) < self.window:
            return
        positions, distances = zip(*self.quiet)
        span = float(np.ptp(positions, axis=0).max())
        if span <= self.max_span_m:
            self.done = True
            self.events["finish"] = tick
            self.report.update(advance_mm=(self.peak_y-self.start_y)*1000,
                               retreat_mm=retreat*1000, max_prediction_mm=max(distances)*1000,
                               max_span_mm=span*1000)


class RollJepaFinish(PostPushFinish):
    """Same feedback gates and quiet duration, using the full native 16-step forecast."""
    horizon = roll_jepa.HORIZON
