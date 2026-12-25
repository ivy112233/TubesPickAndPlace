"""Check that the joint head reads only the observed D455 and uses the correct time grid."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"training"))
pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
from check_placement_goal import marked_rgb
from joint_goal_act import marker_features, progress_targets
import joint_goal_act


def test_marker_recovers_both_recorded_goals_from_policy_rgb():
    frame = np.full((480, 640, 3), 127, dtype=np.uint8)
    boxes = [[121,178,219,271], [112,209,210,302]]
    rgb = torch.from_numpy(np.stack([marked_rgb(frame, b) for b in boxes])).permute(0,3,1,2)/255
    centers = (marker_features(rgb).numpy()*12 + [40,48])*4
    np.testing.assert_allclose(centers, [[170,224.5],[161,255.5]], atol=2)


def test_progress_targets_are_masked_to_expert_segments(monkeypatch):
    xyz = np.zeros((130,3))
    xyz[:,0] = np.linspace(.4,.2,130)
    xyz[:,1] = np.linspace(.2,.35,130)
    monkeypatch.setattr(joint_goal_act, "tcp_poses", lambda joints: (xyz,None))
    w = progress_targets({"action":np.zeros((130,7))},dict(open_tick=50,push_tick=65,clear_tick=125))
    assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1
    assert not np.any(w[:,0])
    assert not np.any(w[50:,:,0]) and not np.any(w[:65,:,1]) and not np.any(w[124:,:,1])
    assert w[0,7,0] == pytest.approx(7/50)
    assert w[65,7,1] == pytest.approx(7/59)
