import numpy as np
import pytest

from tube_box_transfer.joint_replay import ARM, Model, joint_frames


def test_named_feedback_and_missing_width():
    names = ["gripper", *reversed(ARM)]
    rows, width = joint_frames(
        [dict(joint_names=names, positions=[0.06, 6, 5, 4, 3, 2, 1])]
    )
    np.testing.assert_allclose(rows[0], [1, 2, 3, 4, 5, 6, 0.06])
    assert width
    assert not joint_frames([dict(joint_names=ARM, positions=[0] * 6)])[1]
    with pytest.raises(ValueError):
        joint_frames([dict(joint_names=ARM[:-1], positions=[0] * 5)])


def test_meshes_and_gripper_mimic():
    model = Model()
    assert all(path.is_file() for path, _ in model.links.values())
    closed = model.transforms(np.zeros(7))
    opened = model.transforms([0] * 6 + [0.06])
    shifts = [
        opened[k][:3, 3] - closed[k][:3, 3] for k in ("gripper_link1", "gripper_link2")
    ]
    np.testing.assert_allclose(np.linalg.norm(shifts, axis=1), [0.03, 0.03])
    np.testing.assert_allclose(shifts[0], -shifts[1], atol=1e-7)
    turned = model.transforms([0.5] + [0] * 6)
    assert not np.allclose(opened["link6"], turned["link6"])
