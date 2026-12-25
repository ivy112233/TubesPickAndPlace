import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
from phase_goal_act import PhaseGoalACT, apply_residual, phase_mask, CARRY, PUSH
from phase_data import PHASES


def test_prefix_cut_and_inactive_axes_are_exact():
    phase = torch.tensor([[CARRY, CARRY, 1, CARRY], [PUSH, PUSH, 6, PUSH], [4, PUSH, PUSH, 6]])
    confidence = torch.ones_like(phase, dtype=torch.float32)
    confidence[0, 1] = .5
    mask = phase_mask(phase, confidence)
    assert mask.nonzero().tolist() == [[0,0,0], [1,0,1], [1,1,1]]
    raw = torch.randn(3, 4, 7)
    bias = torch.ones(3, 4, 2)
    gain = bias * 2
    goal = torch.tensor([[3., 0., 0., 4.]]).expand(3,-1)
    output = apply_residual(raw, bias, gain, goal, mask)
    assert torch.equal(output[..., 2:], raw[..., 2:])
    assert torch.equal(output[..., :2][~mask], raw[..., :2][~mask])
    torch.testing.assert_close((output-raw)[...,:2][mask], torch.tensor([7.,9.,9.]))
    for release, push in [(False, True), (True, False), (False, False)]:
        active = phase_mask(phase, confidence, release=release, push=push)
        assert torch.equal(active, mask & torch.tensor([release,push]))


def test_each_non_corrected_phase_passes_through():
    phases = torch.arange(len(PHASES)).unsqueeze(1).expand(-1,50)
    mask = phase_mask(phases)
    assert mask[:,0].nonzero().tolist() == [[CARRY,0], [PUSH,1]]
    assert torch.equal(mask[:,0:1].expand_as(mask), mask)


def test_disabled_heads_bypass_and_frozen_act():
    class Stub(torch.nn.Linear):
        def forward(self, state, images):
            return super().forward(state)[:,None].expand(-1,50,-1)

    act = Stub(7,7)
    policy = PhaseGoalACT(act).train()
    assert not act.training and not any(p.requires_grad for p in act.parameters())
    q = torch.randn(2,7)
    assert torch.equal(policy(q,None,release=False,push=False), act(q,None))


def test_contact_and_endpoint_guard():
    model = PhaseGoalACT(torch.nn.Identity())
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.phase_head[-1].bias[PUSH] = 15.
        model.local[-1].bias[1] = 1.
        model.contact_y.fill_(.233)
        model.target_mean[3] = .15
    raw = torch.randn(4,50,7)
    yz = torch.tensor([[.232,.11],[.27,.11],[.38,.11],[.40,.11]])
    action, _, _, info = model.decode(torch.zeros(4,7),raw,torch.zeros(4,2),yz)
    assert info["mask"][:,0].nonzero().tolist() == [[1,1]]
    assert info["mask"][1,:47,1].all() and not info["mask"][1,47:,1].any()
    assert torch.equal(action[[0,2,3]],raw[[0,2,3]])
