from types import SimpleNamespace
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import box_cycle as cycle
from tube_box_transfer.motion.back_contact import (
    BACK_STAGES, ClearanceError, check_back_path, check_pickup_setup, lowest_y_below,
    parallel_contact, finger_alignment, collision_model, reverse_samples,
)
from common.diagnostics import TaskError


def test_parallel_contact_reaches_both_fingers_at_original_xy():
    p, record = cycle.point_record(cycle.pick.read_json(cycle.CONFIG), 5)
    q = record["feedback"][0]["positions"]
    width = record["feedback"][0]["gripper_width_mm"] / 1000
    quat, z, rear = parallel_contact(p, q, width, .132)
    rot = Rotation.from_quat(quat)
    np.testing.assert_allclose(rot.apply([1., 0., 0.]), [1., 0., 0.], atol=1e-12)
    assert rot.apply([0., 0., -1.])[2] > 0
    assert z == pytest.approx(.144123, abs=1e-5) and rear < 0
    target = cycle.Point("parallel", (*p.xyz_m[:2], z), quat)
    solver = cycle.pick.fixture_ik(cycle.pick.offline_joint_limits())
    angles = cycle.solve_waypoint(solver, target, q)
    model, hulls = collision_model()
    frames = model.transforms([*angles, width])
    yaw, dy, dz, depth = finger_alignment(frames, hulls, .132)
    assert yaw < .001 and dy < .01 and dz < .01 and 1.5 < depth < 2.5
    with pytest.raises(ClearanceError, match="盒盖下方"):
        finger_alignment(frames, hulls, .12)
    frames["gripper_link1"][1, 3] += .002
    with pytest.raises(ClearanceError, match="未对齐"):
        finger_alignment(frames, hulls, .132)


def test_hull_edge_intersection_at_lid():
    vertices = np.array([[0.,1.,0.], [0.,-1.,2.]])
    assert lowest_y_below(vertices,np.array([[0,1]]),1.) == pytest.approx(0.)


def test_reverse_samples_follow_interpolated_joint_path():
    # A local extremum at the middle knot flattens the PCHIP joint trajectory.
    rows = [["push_out", i / 2, .25, .48 - .003 * i, .144, 1., 0., 0., 0.,
             angle, *[0.] * 5, None] for i, angle in enumerate((0., .01, 0.))]
    joints, ys = zip(*reverse_samples(rows))
    assert np.max(np.abs(np.diff(ys))) <= .030 / 50 + 1e-12
    assert ys[0] == pytest.approx(.48) and ys[-1] == pytest.approx(.474)
    assert joints[np.argmin(np.abs(np.array(ys) - .4785))][0] == pytest.approx(.0075)


def test_reject_palm_below_lid(monkeypatch):
    from tube_box_transfer.motion import back_contact as bc
    mesh = np.array([[0.,.4,.1]])
    model = SimpleNamespace(transforms=lambda q:{"gripper_base":np.eye(4)})
    monkeypatch.setattr(bc,"collision_model",lambda:(model,{"gripper_base":(mesh,None)}))
    pose = cycle.Point("p",(0,.4,.1),(1,0,0,0))
    rows = [["back_above",0,*pose.xyz_m,*pose.quat_xyzw,*[0.]*6,None]]
    with pytest.raises(ClearanceError,match="gripper_base"):
        check_back_path({s:rows for s in BACK_STAGES},{"push_out":pose,"back_contact":pose},
                        .04,.25,0.,.078,.132)
    with pytest.raises(ClearanceError,match="录制前盒盖"):
        check_pickup_setup({"pickup_start":rows},.04,.25,.078,.132)
    with pytest.raises(ClearanceError,match="桌面"):
        check_pickup_setup({"front_above":rows},.04,.45,.099,.153)


def test_no_solution_never_retries_skewed_attitude(monkeypatch):
    p = cycle.Point("back_contact",(.24,.47,.147),(1.,0.,0.,0.))
    poses = {s:p for s in cycle.MOVES}
    monkeypatch.setattr(cycle,"retrieval_points",lambda *_:poses)
    monkeypatch.setattr(cycle,"parallel_contact",lambda *_:(p.quat_xyzw,.144,0.))
    model = SimpleNamespace(transforms=lambda _:None)
    monkeypatch.setattr(cycle,"collision_model",lambda:(model,None))
    monkeypatch.setattr(cycle,"world_vertices",lambda *_:np.array([[0,.25,0]]))
    monkeypatch.setattr(cycle.pick,"fixture_ik",lambda *_:SimpleNamespace(solve=lambda *_:None))
    monkeypatch.setattr(cycle,"solve_waypoint",lambda *_:[0.]*6)
    monkeypatch.setattr(cycle,"check_pickup_setup",lambda *_:None)
    attempts = []
    def plan(start, seed, candidate, moves):
        if moves == cycle.SETUP_MOVES:
            return {"pickup_start": rows}
        attempts.append(candidate)
        raise TaskError("motion","eaik_branch_jump","fixture")
    monkeypatch.setattr(cycle.pick,"plan_moves",plan)
    rows=[["push",1,*p.xyz_m,*p.quat_xyzw,*[0.]*6,40.]]
    with pytest.raises(TaskError):
        cycle.plan_retrieval({5:p},{},p,None,rows,dict(gripper_width_mm=40.,positions=[0.]*6),.078,.054)
    candidate, = attempts
    for stage in ("back_above","back_contact","push_out","push_clear"):
        assert candidate[stage].xyz_m[:2] == p.xyz_m[:2]
        assert candidate[stage].quat_xyzw == candidate["back_contact"].quat_xyzw
    assert candidate["back_contact"].xyz_m[2] == candidate["push_out"].xyz_m[2] == .144
    assert candidate["grasp"] == p
