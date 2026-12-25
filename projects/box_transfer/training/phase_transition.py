"""Causal, episode-local phase transition head for a frozen template policy."""
import torch
from torch import nn


def history_indices(starts, length, window, device):
    """Repeat the first observation at the left edge, never read another trial."""
    if window < 1 or not starts or starts[0] != 0 or starts[-1] >= length or any(
            a >= b for a, b in zip(starts, starts[1:])):
        raise ValueError("Invalid history or episode starts")
    t = torch.arange(length, device=device)
    boundary = torch.zeros_like(t)
    boundary[starts] = t[starts]
    first = boundary.cummax(0).values
    return torch.maximum(first[:, None], t[:, None] - torch.arange(window-1, -1, -1, device=device))


def observation(q, raw, goal, logits):
    """All channels come from this tick, including the policy's own forecasts."""
    steps = [0, (raw.shape[1]-1)//2, -1]
    return torch.cat([q, goal, raw[:, steps].flatten(1),
                      logits[:, steps].softmax(-1).flatten(1)], dim=-1)


class PhaseTransition(nn.Module):
    def __init__(self, features, classes, horizon, hidden=64):
        super().__init__()
        self.classes = classes
        self.horizon = horizon
        self.gru = nn.GRU(features, hidden, batch_first=True)
        self.decode = nn.Sequential(nn.Linear(hidden, 128), nn.SiLU(),
                                    nn.Linear(128, horizon*classes))

    def forward(self, history):
        _, state = self.gru(history)
        return self.decode(state[0]).reshape(len(history), self.horizon, self.classes)


def reroute(model, q, raw, goal, logits):
    """Reuse the exact frozen phase-specific heads, threshold and lookahead."""
    confidence, phase = logits.softmax(-1).max(-1)
    links, mask = model.route(phase, confidence)
    local = model.local_inputs(q, raw)
    params = model.local(local)
    for key, head in model.extra.items():
        params = torch.where((phase[:, :1] == int(key)).unsqueeze(-1), head(local), params)
    params = params.unflatten(-1, (len(model.axes), 1 + len(model.goals)))
    action = model.correct(raw, goal, params[..., 0], params[..., 1:], links, mask)
    return action, phase, mask
