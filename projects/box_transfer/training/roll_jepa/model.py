"""Roll-JEPA equations 1–6 (Yang et al., arXiv:2612.37438), small two-view variant."""
import torch
from torch import nn

from .inputs import HORIZON, INPUT_DIM

WIDTH = 128
BLOCK = 4


class ViewAdapter(nn.Module):
    """One attention layer, computing only the output row of the learned query."""
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, WIDTH))
        self.positions = nn.Parameter(.02 * torch.randn(1, 21, WIDTH))
        self.attend = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH * 2),
                                 nn.GELU(), nn.Linear(WIDTH * 2, WIDTH))
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x):
        patches = self.project(x.flatten(0, 1).float()) + self.positions[:, 1:]
        query = self.positions[:, :1].expand(len(patches), -1, -1)
        tokens = torch.cat((query, patches), dim=1)
        z = query + self.attend(query, tokens, tokens, need_weights=False)[0]
        z = self.norm(z + self.mlp(z))
        return z.reshape(len(x), 2 * WIDTH)


class Policy(nn.Module):
    """Only current visual features and causal context are available at inference."""
    def __init__(self):
        super().__init__()
        self.visual = ViewAdapter()
        self.state = nn.Sequential(nn.Linear(INPUT_DIM, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH),
                                   nn.LayerNorm(WIDTH))
        self.head = nn.Sequential(nn.Linear(3 * WIDTH, 512), nn.SiLU(), nn.Linear(512, 512),
                                  nn.SiLU(), nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, HORIZON * 7))

    def forward(self, x, state):
        z = self.visual(x)
        features = torch.cat((z, self.state(state)), dim=-1)
        return self.head(features).view(-1, HORIZON, 7), z


class Predictor(nn.Module):
    """Training-only shared transition, evaluated four times without detaching z."""
    def __init__(self):
        super().__init__()
        self.block = nn.Linear(BLOCK * 7, WIDTH)
        self.update = nn.Sequential(nn.Linear(3 * WIDTH, 512), nn.SiLU(),
                                    nn.Linear(512, 2 * WIDTH), nn.LayerNorm(2 * WIDTH))

    def forward(self, z, actions):
        blocks = self.block(actions.reshape(len(z), HORIZON // BLOCK, BLOCK * 7))
        for block in blocks.unbind(1):
            z = self.update(torch.cat((z, block), -1))
        return z


def losses(policy, predictor, x, state, actions, valid, weights=None):
    """First half t, second half t+h. Only the second chunk may have a short tail."""
    pred, z = policy(x, state)
    current, future = z.chunk(2)
    error = (pred - actions).abs().mean(-1)
    now, later = error.chunk(2)
    mask = valid.chunk(2)[1]
    future_loss = ((predictor(current, actions.chunk(2)[0]) - future).square().mean()
                   if predictor is not None else error.new_zeros(()))
    if weights is not None:
        # E1 weights refer to command timestamps, not anchor frames. Keep the
        # scale of the two action terms independent of the keyframe density.
        w0, w1 = (weights * valid).chunk(2)
        return ((now * w0).sum() / w0.sum(), (later * w1).sum() / w1.sum(),
                future_loss, z)
    return now.mean(), (later * mask).sum() / mask.sum(), future_loss, z
