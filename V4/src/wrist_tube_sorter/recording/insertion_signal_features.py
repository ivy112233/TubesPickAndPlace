"""Causal signal feature cores shared by live collection and offline replay."""
from collections import deque

import numpy as np

# SDK resolution: current in A, force feedback in N.
QUANTA = np.array([.001, .001, .001])


class CumulativeShift:
    """CUSUM-style accumulation with mean/scale from previous same-run blocks.

    Non-overlapping blocks prevent counting 100 overlapping moving means as
    independent observations. No labels, static baseline, height or other runs
    enter update(). After an alert the replay continues observationally only.
    """

    def __init__(self, block_s=.160, warmup_s=.800, allowance=.5, threshold=5.):
        if not all(np.isfinite(v) and v > 0 for v in
                   (block_s, warmup_s, allowance, threshold)):
            raise ValueError("Cumulative parameters must be positive and finite")
        self.block_s, self.warmup_s = block_s, warmup_s
        self.allowance, self.threshold = allowance, threshold
        self.started = self.last_time = None
        self.block_index = 0
        self.block_values = []
        self.count = 0
        self.mean = np.zeros(3)
        self.m2 = np.zeros(3)
        self.up = np.zeros(3)
        self.down = np.zeros(3)
        self.first_alert = {}

    def update(self, t, values):
        values = np.asarray(values, float)
        if values.shape != (3,) or not np.isfinite(values).all() or not np.isfinite(t):
            raise ValueError("Invalid three-channel sample")
        if self.last_time is not None and t <= self.last_time:
            raise ValueError("Timestamps must strictly increase")
        if self.started is None:
            self.started = t
        self.last_time = t
        index = int(np.floor((t-self.started)/self.block_s+1e-9))
        if index > self.block_index+1:
            raise ValueError("Missing a full block; do not interpolate across gaps")
        row = None
        if index > self.block_index:
            block = np.mean(self.block_values, axis=0)
            row = dict(t_s=float(t), block_end_s=float(self.started+index*self.block_s),
                       completed_blocks=self.count+1, ready=False)
            for i in range(3):
                row[f"mean_{i}"] = float(block[i])
            if self.count*self.block_s >= self.warmup_s-1e-9:
                scale = np.maximum(np.sqrt(self.m2/max(1, self.count-1)), QUANTA)
                deviation = (block-self.mean)/scale
                self.up = np.maximum(0., self.up+deviation-self.allowance)
                self.down = np.maximum(0., self.down-deviation-self.allowance)
                scores = dict(j2_up=self.up[0], j3_up=self.up[1], gripper_down=self.down[2],
                              two_directional=np.median([self.up[0], self.up[1], self.down[2]]),
                              two_bidirectional=np.median(np.maximum(self.up, self.down)))
                for name, score in scores.items():
                    row[name] = float(score)
                    if score > self.threshold and name not in self.first_alert:
                        self.first_alert[name] = float(t)
                    row[name+"_alert"] = name in self.first_alert
                for i in range(3):
                    row.update({f"previous_mean_{i}": float(self.mean[i]),
                                f"scale_{i}": float(scale[i]), f"deviation_{i}": float(deviation[i]),
                                f"up_{i}": float(self.up[i]), f"down_{i}": float(self.down[i])})
                row["ready"] = True
            # Score using past statistics, then incorporate current block.
            self.count += 1
            delta = block-self.mean
            self.mean += delta/self.count
            self.m2 += delta*(block-self.mean)
            self.block_values = []
            self.block_index = index
        self.block_values.append(values.copy())
        return row



class TrendFeatures:
    """160ms trailing mean and 800ms trailing trend, no other trial inputs."""

    def __init__(self, smooth_s=.160, trend_s=.800):
        if not all(np.isfinite(v) and v > 0 for v in (smooth_s, trend_s)):
            raise ValueError("Windows must be positive and finite")
        self.smooth_s, self.trend_s = smooth_s, trend_s
        self.started = self.first_mean_time = self.last_time = None
        self.raw, self.means = deque(), deque()

    def update(self, t, current_a):
        if not np.isfinite(t) or not np.isfinite(current_a):
            raise ValueError("Nonfinite current sample")
        if self.last_time is not None and t <= self.last_time:
            raise ValueError("Timestamps must strictly advance")
        if self.started is None:
            self.started = t
        self.last_time = t
        self.raw.append((t, float(current_a)))
        while self.raw and self.raw[0][0] <= t-self.smooth_s:
            self.raw.popleft()
        row = dict(t_s=float(t), current_a=float(current_a), mean_a=None, ready=False)
        if t-self.started < self.smooth_s-1e-9:
            return row
        raw_values = np.array([v for _, v in self.raw])
        # Preserve exact constant measurements instead of creating 1e-17
        # variation when the number of samples in a time window changes.
        mean = float(raw_values[0] if np.ptp(raw_values) == 0 else np.mean(raw_values))
        row["mean_a"] = mean
        if self.first_mean_time is None:
            self.first_mean_time = t
        self.means.append((t, mean))
        while self.means and self.means[0][0] <= t-self.trend_s:
            self.means.popleft()
        if t-self.first_mean_time < self.trend_s-1e-9:
            return row
        times, values = np.asarray(self.means).T
        centered_t = times-times.mean()
        centered_v = values-values.mean()
        slope = float(centered_t@centered_v/(centered_t@centered_t)) if np.ptp(values) > 0 else 0.
        net = float(values[-1]-values[0])
        variation = float(np.sum(abs(np.diff(values))))
        efficiency = float(np.clip(net/variation, -1., 1.)) if variation > 0 else 0.
        row.update(ready=True, slope_a_s=slope, efficiency=efficiency, net_rise_a=net,
                   total_variation_a=variation, actual_trend_span_s=float(times[-1]-times[0]))
        return row

