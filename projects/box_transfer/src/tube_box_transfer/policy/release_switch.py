"""One trial of relative TCP ACT with independent pre/post-release histories."""
from collections import deque

import numpy as np

from ..motion.relative_tcp import PushYAggregation, decode_chunk, mean_target


class ReleaseSwitchACT:
    horizon = 50
    blend_ticks = 8
    short_window = 8

    def __init__(self):
        self.gate = PushYAggregation()
        self.events = self.gate.events
        self.joint = deque()
        self.base = deque()
        self.open_count = self.streak = self.strength = 0
        self.last_tick = None

    def _average(self, history, tick, plan):
        history.append((tick, plan))
        while tick - history[0][0] >= self.horizon:
            history.popleft()
        poses = np.stack([p[tick - t] for t, p in history])
        return mean_target(poses, np.exp(-.01 * np.arange(len(history))))

    def _withdraw_y(self, tick, target, dy):
        vote = dy[0] < 0 and dy[7] < 0 and dy[49] < -.005
        self.streak = self.streak + 1 if vote else 0
        if self.streak == self.short_window:
            self.events.setdefault("withdraw", tick)
        if "withdraw" in self.events:
            self.strength = self.short_window
        else:
            self.strength = min(self.short_window, max(0, self.strength + (1 if vote else -1)))
        if self.strength:
            positions = [p[tick-t, 1] for t, p in self.base if tick-t < self.short_window]
            short = np.average(positions, weights=np.exp(-.01 * np.arange(len(positions))))
            alpha = self.strength / self.short_window
            target[1] = (1-alpha)*target[1] + alpha*short

    def step(self, tick, state, joint_chunk, base_chunk):
        if self.last_tick != tick-1:
            self.open_count = self.streak = 0
            if "withdraw" not in self.events:
                self.strength = 0
        self.last_tick = tick
        # The first original-policy query follows three fully open feedback ticks.
        if self.open_count >= 3:
            self.events.setdefault("switch", tick)
        cut = self.events.get("switch")
        if cut is None:
            plan = decode_chunk(joint_chunk, state[:6])
            xyz = plan[0, :3] - joint_chunk[0, :3]
            self.gate.update(tick, xyz[1], xyz[2], state[6])
            if tick > self.events.get("release", tick):
                self.open_count = self.open_count + 1 if state[6] >= .088 else 0
            return self._average(self.joint, tick, plan)

        plan = decode_chunk(base_chunk, state[:6])
        xyz = plan[0, :3] - base_chunk[0, :3]
        self.gate.update(tick, xyz[1], xyz[2], state[6])
        target = self._average(self.base, tick, plan)
        alpha = min(1., (tick-cut+1) / self.blend_ticks)
        if alpha < 1:
            prior = self._average(self.joint, tick, decode_chunk(joint_chunk, state[:6]))
            target = mean_target(np.stack([prior, target]), np.array([1-alpha, alpha]))
        elif "base" not in self.events:
            self.events["base"] = tick
            self.joint.clear()
        if "push" in self.events:
            self._withdraw_y(tick, target, base_chunk[:, 1])
        return target
