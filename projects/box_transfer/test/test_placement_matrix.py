"""All action encodings must decode to the same commanded TCP on each policy time grid."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"training"))
pytest.importorskip("h5py")
pytest.importorskip("torch")
pytest.importorskip("diffusers")
from placement_matrix import REPRESENTATIONS, prepare
from relative_tcp import tcp_poses
from replay_placement_matrix import decode


@pytest.mark.parametrize("rep", REPRESENTATIONS)
@pytest.mark.parametrize("kind,start", [("act", 0), ("dp", -1)])
def test_representation_roundtrip(rep, kind, start):
    qpos = np.array([[.2,.7,-.2,.6,.4,-.7,.04], [.3,.8,-.3,.5,.6,-.9,.05],
                     [.4,.6,-.1,.2,.4,-.5,.03]], dtype=np.float32)
    action = (qpos + [.01,-.01,.02,.02,-.03,.01,.005]).astype(np.float32)
    ep = {"action": action, "qpos": qpos}
    prepare(ep, rep, kind)
    for t, anchor in enumerate(qpos):
        idx = np.clip(t+start+np.arange(5), 0, len(action)-1)
        labels = ep["relative_chunks"][t,:5] if "relative_chunks" in ep else ep["action"][idx]
        xyz, rot, jaw = decode(rep, labels, anchor)
        expected_xyz, quat = tcp_poses(action[idx,:6])
        np.testing.assert_allclose(xyz, expected_xyz, atol=1e-7)
        np.testing.assert_allclose((rot.inv()*Rotation.from_quat(quat)).magnitude(), 0, atol=2e-7)
        np.testing.assert_allclose(jaw, action[idx,6])
