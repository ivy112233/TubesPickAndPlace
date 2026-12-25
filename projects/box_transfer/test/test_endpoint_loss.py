from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"training"))
torch = pytest.importorskip("torch")
from endpoint_loss import endpoint_loss, endpoint_mask, endpoint_ticks

PHASES = ("carry","open","push","clear")


def test_endpoint_alignment_and_gradient():
    labels = torch.tensor([0,0,0,1,1,2,2,2,3,3,-100,-100])
    phase = labels.unfold(0,3,1)
    assert endpoint_ticks(phase,PHASES) == (3,7)
    mask = endpoint_mask(phase,PHASES)
    assert mask[...,0].nonzero().tolist() == [[1,2],[2,1],[3,0]]
    assert mask[...,1].nonzero().tolist() == [[5,2],[6,1],[7,0]]
    guess = torch.ones(10,3,7,requires_grad=True)
    std = torch.tensor([.001,.002,.001,.01,.01,.01,.01])
    loss = endpoint_loss(guess,torch.zeros_like(guess),std,mask)
    torch.testing.assert_close(loss,torch.tensor([.15,.45]))
    loss.sum().backward()
    assert torch.equal(guess.grad[...,:2]!=0,mask)
    assert not guess.grad[...,2:].any()


def test_empty_batch_and_missing_stage():
    x = torch.randn(2,50,7,requires_grad=True)
    zero = endpoint_loss(x,torch.zeros_like(x),torch.ones(7),torch.zeros(2,50,2,dtype=torch.bool))
    zero.sum().backward()
    assert torch.equal(zero,torch.zeros(2)) and not x.grad.any()
    with pytest.raises(ValueError):
        endpoint_ticks(torch.tensor([[0],[1],[3]]),PHASES)
