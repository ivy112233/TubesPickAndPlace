"""Offline ST-GPT-inspired binary handoffs for the three frozen V2 ACTs."""
import numpy as np
import torch
from torch import nn

from tube_box_transfer.policy.multistage import EventFSM

# Ordered subgoals. No prediction may bypass or rewind a policy.
STAGES = ("carry", "reposition", "push")
LAGS = tuple(range(39, -1, -3))


def histories(poses, goal_x):
    """One episode, columns TCP XYZ and jaw in mm. No labels, clock or future frames."""
    p = np.asarray(poses, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != 4 or not len(p) or not np.isfinite(p).all() or not np.isfinite(goal_x):
        raise ValueError("Expected finite measured XYZ, jaw and goal")
    # Preserve fine motion near the transitions even when workspace coordinates are large.
    diff = p - p[np.maximum(0, np.arange(len(p))-3)]
    absolute = (p - [goal_x, 220, 120, 50]) / [100, 100, 50, 40]
    x = np.column_stack((absolute, np.arcsinh(diff))).astype(np.float32)
    return x[np.maximum(0, np.arange(len(p))[:, None] - LAGS)]


class TransitionHead(nn.Module):
    """Subgoal token followed by causal observation tokens. One logit for the current tick."""
    def __init__(self):
        super().__init__()
        self.goal = nn.Embedding(2, 32)
        self.state = nn.Linear(8, 32)
        self.position = nn.Parameter(torch.randn(1, len(LAGS)+1, 32) * .02)
        layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=.05, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
        n = len(LAGS)+1
        self.register_buffer("mask", torch.ones(n, n, dtype=torch.bool).triu(1), persistent=False)

    def forward(self, history, stage):
        tokens = torch.cat([self.goal(stage)[:, None], self.state(history)], dim=1)
        encoded = self.encoder(tokens + self.position, mask=self.mask, is_causal=True)
        return self.out(encoded[:, -1]).squeeze(-1)


@torch.inference_mode()
def scores(model, poses, goal_x):
    """Vectorized replay. Only the active stage's column is consumed at each tick."""
    x = torch.as_tensor(histories(poses, goal_x), device=next(model.parameters()).device)
    return torch.stack([torch.cat([model(b, torch.full((len(b),), s, device=x.device, dtype=torch.long))
                                  for b in x.split(512)]) for s in range(2)], 1).sigmoid().cpu().numpy()


class ReplayFSM(EventFSM):
    """Replace just the two ACT handoffs. Keep V2 timeouts and measured withdrawal."""
    def __init__(self, reference, goal_uv_px, probabilities):
        super().__init__(reference, goal_uv_px)
        self.probabilities = np.asarray(probabilities)
        if self.probabilities.ndim != 2 or self.probabilities.shape[1] != 2:
            raise ValueError("Need two transition scores per tick")

    def step(self, tick, xyz_mm, quat, width_mm, center_px=None):
        if self.stage not in STAGES[:2]:
            return super().step(tick, xyz_mm, quat, width_mm, center_px)
        terminal = self._observe(tick, xyz_mm, quat, width_mm)
        if terminal:
            return terminal
        i = STAGES.index(self.stage)
        p = self.probabilities[tick, i]
        if not 0 <= p <= 1:
            raise ValueError("Invalid transition score")
        if i == 0 and self.opened_tick is None and width_mm >= 87:
            self.opened_tick = tick
        if i == 1:
            self.closed |= width_mm <= 10
        if p >= .5:
            if i == 1:
                self.peak_y = self.start_y = float(xyz_mm[1])
            return self._enter(STAGES[i+1], tick)
        return self.stage
