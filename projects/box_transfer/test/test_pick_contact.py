"""Checks for the optional second-stage pick head, with no device access."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"training"))
torch = pytest.importorskip("torch")
pytest.importorskip("h5py")
import tcp_y_error
from pick_contact import CONTACT, PickContactACT
from train_pick_contact import calibration
from train_placement import CAMERAS, act_inputs


class Frozen(torch.nn.Module):
    phases = ("back_above", "back_contact", "push_out", "push_clear")
    model = SimpleNamespace(num_queries=50)
    tcp_y_error = True

    def __init__(self):
        super().__init__()
        self.parent_chunk = torch.nn.Parameter(torch.ones(4, 50, 7))

    def outputs(self, q, images):
        assert q.shape == (4, 8)
        phase = torch.ones((4, 50), dtype=torch.long)
        phase[0, 0] = 0  # Contact is predicted later.
        phase[1, 9] = 2  # End on the first push prediction, even if it flickers.
        phase[2, 0] = 3
        return self.parent_chunk, None, None, dict(phase=phase, mask=torch.zeros_like(
            self.parent_chunk, dtype=torch.bool))


def test_only_contact_prefix_can_change_xyz():
    model = PickContactACT(Frozen(), CONTACT)
    assert not model.base.parent_chunk.requires_grad
    output, _, _, info = model.outputs(torch.zeros(4, 11), None)
    valid = info["contact_active"]
    assert valid.sum(dim=1).tolist() == [0, 9, 0, 50]
    assert torch.equal(info["mask"][..., :3], valid[..., None].expand(-1, -1, 3))
    assert torch.equal(output[~valid], info["parent"][~valid])
    assert torch.equal(output[..., 3:], info["parent"][..., 3:])
    assert (output[..., :3][valid] != info["parent"][..., :3][valid]).all()
    output.sum().backward()
    assert model.base.parent_chunk.grad is None
    assert any(p.grad is not None for p in model.head.parameters())
    with pytest.raises(ValueError):
        model(torch.zeros(4, 8), None)


def test_contact_errors_are_distinct_from_push_endpoint(monkeypatch):
    monkeypatch.setattr(tcp_y_error, "tcp_poses", lambda q:(np.array([[.23,.532,.122]]),None))
    batch = dict(qpos=torch.zeros(1, 1, 7), goal_uv=torch.tensor([[.25,.5]]))
    batch.update({name:torch.zeros(1,1,3,2,2) for name in CAMERAS})
    stats = dict(qpos_mean=torch.zeros(7), qpos_std=torch.ones(7),
                 push_end_y_coef_mm=torch.tensor([416.,0.,0.]))
    old, _ = act_inputs(batch, stats)
    stats["contact_xyz_coef_mm"] = torch.tensor([[200.,600.,144.],[100.,0.,0.],[0.,-176.,0.]])
    q, _ = act_inputs(batch, stats)
    assert torch.equal(q[:, :8], old)
    torch.testing.assert_close(q[:, 8:], torch.tensor([[-5., -20., 22.]]))
    stats["contact_xyz_coef_mm"] = torch.zeros(3)
    with pytest.raises(ValueError, match="XYZ"):
        act_inputs(batch, stats)


def test_contact_height_ignores_early_tool_offset_and_uv():
    uv = np.random.default_rng(42).random((45, 2))
    xyz = np.c_[455 - 300*uv[:,1], 650 - 400*uv[:,0], np.full(45, 144.1)]
    xyz[:5, 2] = 147.3
    ref = np.c_[np.ones(len(uv)), uv] @ calibration(uv, xyz)
    np.testing.assert_allclose(ref[:, :2], xyz[:, :2], atol=.001)
    np.testing.assert_allclose(ref[:, 2], 144.1)
