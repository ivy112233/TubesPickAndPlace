import json
import pytest

from tube_box_transfer.motion.teaching import Session, interpolate, load_points


def test_confirm_and_replay(tmp_path):
    s = Session(tmp_path)
    with pytest.raises(ValueError):
        s.confirm("idle")
    s.jog(0, 0.01)
    before = s.current.xyz_m
    s.begin()
    assert s.current.xyz_m == before
    s.confirm("grasp")
    s.begin()
    s.jog(2, 0.02)
    s.confirm("lift")
    a, b = load_points(s.path)
    assert interpolate(a, b, 0.5).xyz_m[2] == pytest.approx(0.26)
    assert json.loads(s.path.read_text())["backend"] == "simulation"
    assert Session(tmp_path).path != s.path


@pytest.mark.parametrize("side,sign", [("+y", 1), ("-y", -1)])
def test_level_preserves_position_and_aligns_tool_axes(tmp_path, side, sign):
    from scipy.spatial.transform import Rotation
    from tube_box_transfer.motion.teaching import Point

    s = Session(tmp_path)
    s.current = Point(
        "raw",
        (0.24, -0.05, 0.32),
        tuple(Rotation.from_euler("xyz", [0.4, 0.8, -0.9]).as_quat()),
    )
    s.begin(side)
    target = Rotation.from_quat(s.current.quat_xyzw)
    assert s.current.xyz_m == (0.24, -0.05, 0.32)
    assert target.apply([0, 0, 1]) == pytest.approx([1, 0, 0])
    assert target.apply([0, sign, 0]) == pytest.approx([0, 1, 0])
    assert abs(target.apply([1, 0, 0])[2]) == pytest.approx(1.0)


def test_default_level_is_near_operator_selected_wrist_pose(tmp_path):
    from scipy.spatial.transform import Rotation

    session = Session(tmp_path)
    session.begin()
    selected = Rotation.from_euler("xyz", [78.268, -86.204, 100.228], degrees=True)
    delta = selected.inv() * Rotation.from_quat(session.current.quat_xyzw)
    assert delta.magnitude() == pytest.approx(0.07126, abs=0.00002)
