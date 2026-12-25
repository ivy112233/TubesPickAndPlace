from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'training'))
torch = pytest.importorskip("torch")
pytest.importorskip("h5py")
import tcp_y_error
from train_placement import CAMERAS, act_inputs


def test_tcp_y_error_uses_current_unscaled_feedback_and_signed_mm(monkeypatch):
    def feedback(joints):
        np.testing.assert_allclose(joints[:,0], [.1, .2, .3])
        return np.array([[0,.385,0], [0,.390,0], [0,.4,0]]), None

    monkeypatch.setattr(tcp_y_error, 'tcp_poses', feedback)
    states = torch.zeros(3,2,7)
    states[:,1,0] = torch.tensor([.1,.2,.3])
    batch = dict(qpos=states, goal_uv=torch.tensor([[.25,.5]]*3))
    batch.update({cam:torch.zeros(3,1,3,2,2) for cam in CAMERAS})
    stats = dict(qpos_mean=torch.ones(7), qpos_std=torch.full((7,),2.),
                 push_end_y_coef_mm=torch.tensor([630.,-1000.,20.]))
    q, _ = act_inputs(batch,stats)
    torch.testing.assert_close(q[:,:7], (states[:,1]-1)/2)
    torch.testing.assert_close(q[:,7], torch.asinh(torch.tensor([1.,0.,-2.])))
    batch.pop('goal_uv')
    with pytest.raises(ValueError,match="D455"):
        act_inputs(batch,stats)


def test_tcp_y_rejects_missing_centers():
    with pytest.raises(ValueError,match="D455"):
        tcp_y_error.remaining_mm(torch.zeros(2,7),torch.zeros(1,2),torch.zeros(3))
