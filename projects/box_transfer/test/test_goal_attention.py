from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"training"))
torch = pytest.importorskip("torch")
from torch import nn
from goal_attention import GoalAttentionACT


class Encoder(nn.Module):
    def forward(self, src, *, pos):
        self.src = src
        self.pos = pos
        return src


class DecoderLayer(nn.Module):
    def forward(self, tgt, memory, *, pos, query_pos):
        self.queries = query_pos
        return query_pos + memory.mean(0, keepdim=True)


class ChannelSlice(nn.Module):
    def forward(self, grid):
        return grid[:,:8]


class ZeroPosition(nn.Module):
    def forward(self, grid):
        return grid[:1,:8]*0


def make(site):
    model = nn.Module()
    model.query_embed = nn.Embedding(50,8)
    model.input_proj = ChannelSlice()
    model.additional_pos_embed = nn.Embedding(2,8)
    model.input_proj_robot_state = nn.Linear(7,8)
    model.latent_dim = 32
    model.latent_out_proj = nn.Linear(32,8)
    model.backbones = nn.ModuleList([nn.Sequential(nn.Identity(),ZeroPosition())])
    model.action_head = nn.Linear(8,7)
    model.transformer = nn.Module()
    model.transformer.encoder = Encoder()
    decoder = model.transformer.decoder = nn.Module()
    decoder.layers = nn.ModuleList([DecoderLayer()])
    decoder.norm = nn.Identity()
    decoder.return_intermediate = True
    return GoalAttentionACT(SimpleNamespace(model=model),site)


@pytest.mark.parametrize("site", ["control","encoder","query"])
def test_coordinate_routing_and_batch_independence(site):
    model = make(site)
    q = torch.zeros(2,7)
    uv = torch.tensor([[.1,.2],[-.2,.1]])
    state = q if site=="control" else torch.cat((q,uv),dim=1)
    grids = torch.zeros(2,2,512,4,5)
    result = model.decode(state,grids)
    assert result.shape == (2,50,7)
    tr = model.model.transformer
    src = tr.encoder.src
    query = tr.decoder.layers[0].queries
    assert src.shape == tr.encoder.pos.shape == (43 if site=="encoder" else 42,2,8)
    torch.testing.assert_close(src[:42,0],src[:42,1])
    if site=="encoder":
        torch.testing.assert_close(src[-1],model.goal(uv))
    if site=="query":
        torch.testing.assert_close(query,model.model.query_embed.weight[:,None]+model.goal(uv)[None])
    else:
        torch.testing.assert_close(query[:,0],query[:,1])
    if site!="control":
        result.sum().backward()
        assert model.goal.weight.grad.abs().sum()>0
        with pytest.raises(ValueError, match="goal UV"):
            model.decode(q,grids)
    torch.testing.assert_close(result[:1],model.decode(state[:1],grids[:1]))


def test_rejects_unknown_site():
    with pytest.raises(ValueError,match="injection"):
        make("invalid")
