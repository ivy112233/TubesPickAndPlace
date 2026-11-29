"""Recent stationary tube and numbered-slot evidence, tolerant of missed frames."""

import numpy as np


class WristInitialConfirmation:
    """Confirm independent geometry streams without accepting cached frames."""

    def __init__(self, required=3, spread_px=3., window_s=2., previous_edges=None,
                 previous_y=None):
        self.required = int(required)
        self.spread_px = float(spread_px)
        self.window_s = float(window_s)
        if (not 2 <= self.required <= 5
                or not np.isfinite([self.spread_px, self.window_s]).all()
                or not 0 < self.spread_px <= 6 or self.window_s <= 0):
            raise ValueError("D435 initial confirmation settings are invalid")
        self.tubes = []
        self.slots = []
        self.changes = []
        self.previous_edges = None
        if previous_edges is not None:
            edges = np.asarray(previous_edges, dtype=float)
            if (edges.shape != (2,) or not np.isfinite(edges).all()
                    or edges[1] <= edges[0]):
                raise ValueError("D435 previous measured edges must be finite and ordered")
            self.previous_edges = edges
        self.reidentifications = 0
        self.observed_y = previous_y
        if previous_y is not None and not np.isfinite(previous_y):
            raise ValueError("D435 previous sampling height must be finite")

    def _record(self, samples, values, now):
        samples[:] = [sample for sample in samples
                      if now - sample[0] <= self.window_s]
        values = np.asarray(values, dtype=float)
        if not np.isfinite(values).all():
            raise RuntimeError("D435 confirmation geometry is not finite")
        if samples:
            combined = np.asarray([sample[1] for sample in samples] + [values])
            if np.max(np.ptp(combined, axis=0)) > self.spread_px:
                # Contradictory geometry starts a new window; absence alone
                # never clears valid recent evidence.
                samples.clear()
        samples.append((float(now), values))
        del samples[:-self.required]

    def record_tube(self, center, edges, now, observed_y=None):
        """Hold on outliers; re-identify only after repeated consistent changes.

        Both edges must be directly measured at the same side-band height.
        A changed frame cannot supply alignment evidence. Three consistent
        changed frames clear the old tube prior, then require a new full
        confirmation while the arm remains at its stopped pose.
        """
        if observed_y is not None:
            if (not np.isfinite(observed_y)
                    or (self.observed_y is not None and observed_y != self.observed_y)):
                raise RuntimeError("D435 side-edge sampling height changed")
            self.observed_y = observed_y
        values = list(center)
        if edges is not None:
            values.extend([*edges, edges[1] - edges[0]])
            if not np.isfinite(values).all() or edges[1] <= edges[0]:
                raise RuntimeError("D435 confirmation geometry is not finite or ordered")
            if self.previous_edges is not None:
                side_change = float(np.max(np.abs(np.asarray(edges) - self.previous_edges)))
                width_change = abs(edges[1] - edges[0] - np.diff(self.previous_edges)[0])
                change = max(side_change, width_change)
                if change > self.spread_px:
                    self.tubes.clear()
                    self._record(self.changes, [*edges, edges[1] - edges[0]], now)
                    if len(self.changes) >= self.required:
                        self.previous_edges = None
                        self.changes.clear()
                        self.slots.clear()
                        self.reidentifications += 1
                    return
        self.changes.clear()
        self._record(self.tubes, values, now)

    def record_miss(self):
        """A missed contour cannot prove a persistent edge change."""
        self.changes.clear()

    def record_slot(self, boundaries, now):
        """Record the already numbered, actually observed two slot walls."""
        self._record(self.slots, boundaries, now)

    def evidence(self, now):
        """Return counts only for recent geometry at the current stopped pose."""
        for samples in (self.tubes, self.slots, self.changes):
            samples[:] = [sample for sample in samples
                          if now - sample[0] <= self.window_s]
        return dict(required=self.required, tube_frames=len(self.tubes),
                    slot_frames=len(self.slots),
                    changed_frames=len(self.changes),
                    reidentifications=self.reidentifications,
                    ready=min(len(self.tubes), len(self.slots)) >= self.required)

    def tube_prior(self):
        """Return a robust prior from independently measured tube silhouettes."""
        if not self.tubes:
            return None, None
        values = np.median([sample[1] for sample in self.tubes], axis=0)
        return float(values[0]), tuple(values[2:4]) if len(values) > 2 else None
