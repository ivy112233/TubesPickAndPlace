from pathlib import Path
from types import SimpleNamespace

import pytest

from tube_box_transfer.skills import fixture_pick as pick

PROJECT = Path(__file__).resolve().parents[1]
RECORD = next((PROJECT / "data/teaching/piper_x").glob("20261210_130657_*.json"))


class Arm:
    def __init__(self, plan, close_width):
        self.pose = plan.approach
        self.close_width = close_width
        self.width = 90
        self.target = None
        self.events = []
        self.enable_after_open_polls = 0
        self.gripper_status = SimpleNamespace(
            header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0)),
            driver_enable_status=True, driver_error_status=False, driver_overcurrent=False,
            voltage_too_low=False, driver_overheating=False, motor_overheating=False,
        )

    def poll(self):
        self.gripper_status.header.stamp.sec += 1
        if self.events == [90] and self.enable_after_open_polls:
            self.enable_after_open_polls -= 1
            self.gripper_status.driver_enable_status = not self.enable_after_open_polls

    def motion_block(self):
        return ""

    def ensure_can_control(self):
        assert self.events == []

    def ready_for_next(self):
        return True

    def joints_still(self):
        return True

    def follow_linear(self, point, check_feedback):
        check_feedback()
        self.events.append(point.name)
        self.pose = point

    def command_joints(self, point, joints_rad):
        assert point.name == "P0"
        assert len(joints_rad) == 6
        self.events.append(f"{point.name} MoveJ")
        self.pose = point

    def set_gripper_width(self, width):
        self.events.append(width)
        self.width = self.close_width if width == 50 else width

    def observed(self):
        return self.pose

    def gripper_width_mm(self):
        return self.width

    def feedback(self):
        return dict(joint_names=[f"joint{i}" for i in range(1, 7)],
                    positions=[0]*6, pose_stamp_s=1)


@pytest.mark.parametrize("width, enable_delay", [(50, 0), (55, 3), (65, 0)])
def test_fixture_sequence(monkeypatch, capsys, width, enable_delay):
    plan = pick.plan_pick(RECORD)
    assert plan.overhead.xyz_m[:2] == plan.approach.xyz_m[:2]
    assert plan.overhead.xyz_m[2] - plan.approach.xyz_m[2] == pytest.approx(0.050)
    assert plan.approach.xyz_m[0] == pytest.approx(plan.insert.xyz_m[0] - .10)
    assert plan.lift.xyz_m == pytest.approx((.5119397377, -.1141216318, .166856))
    arm = Arm(plan, width)
    arm.enable_after_open_polls = enable_delay
    arm.gripper_status.driver_enable_status = not enable_delay
    skill = pick.FixturePickup(arm, plan)
    start = pick.measured_state(arm, "empty")
    elapsed = 0.0

    close_dwell = 0.0

    def advance(seconds):
        nonlocal elapsed, close_dwell
        assert arm.events in ([90], [90, "P0 MoveJ", "P1", "P2", 50])
        if arm.events[-1] == 50:
            close_dwell += seconds
        elapsed += seconds
        assert elapsed < 0.55

    monkeypatch.setattr(pick, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=advance))
    result = skill.pick_from_fixture(start, "base")
    log = capsys.readouterr().out
    assert "P4 · 直线抬升 · 实测 TCP XYZ(mm)=" in log
    assert "P4 · 确认到位与停稳 · 实测 TCP XYZ(mm)=(511.9, -114.1, 166.9)，距 P4 0.0 mm" in log
    assert log.index("P4 · 已停稳，进入 P5") < log.index("P5 · EAIK")
    assert "P5 · 持盒斜向抬升 · 实测 TCP" in log
    assert "P5 · 交接位已停稳" in log
    assert result.holding == "unknown"
    assert result.gripper_width_m == width / 1000
    assert 0.5 <= close_dwell < 0.52
    assert arm.events == [90, "P0 MoveJ", "P1", "P2", 50, "P4", "P5"]


def test_original_approach_is_outside_joint_limits():
    with pytest.raises(ValueError, match="P1 无法求得"):
        pick.plan_pick(RECORD, approach_offset_mm=150)


@pytest.mark.parametrize("stalled", [False, True])
def test_move_timeout_tracks_progress(monkeypatch, stalled):
    plan = pick.plan_pick(RECORD)
    arm = Arm(plan, 55)
    skill = pick.FixturePickup(arm, plan)
    elapsed = 0

    def advance(_seconds):
        nonlocal elapsed
        elapsed += 1
        assert elapsed < 60
        distance = min(elapsed, 15 if stalled else 50) / 50
        start = plan.approach.xyz_m
        end = plan.insert.xyz_m
        xyz = tuple(a + (b - a) * distance for a, b in zip(start, end))
        arm.pose = pick.Point("TCP", xyz, plan.insert.quat_xyzw)

    def send(point, _check_feedback):
        arm.events.append(point.name)

    arm.follow_linear = send
    arm.arm_status = SimpleNamespace(arm_status=0, motion_status=1)
    monkeypatch.setattr(
        pick, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=advance)
    )
    if stalled:
        with pytest.raises(TimeoutError, match="P2 超时"):
            skill.move(plan.insert)
        assert 40 < elapsed < 47
    else:
        skill.move(plan.insert)
        assert elapsed > 30
    assert arm.events == ["P2"]


def test_lift_waits_for_joint_readiness_after_closing(monkeypatch):
    plan = pick.plan_pick(RECORD)
    arm = Arm(plan, 53.7)
    skill = pick.FixturePickup(arm, plan)
    elapsed = 0.0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds
        assert elapsed < 2
        assert arm.events == [90, "P0 MoveJ", "P1", "P2", 50]

    arm.ready_for_next = lambda: 50 not in arm.events or elapsed >= 0.8
    monkeypatch.setattr(
        pick, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=advance)
    )
    skill.pick_from_fixture(pick.measured_state(arm, "empty"), "base")
    assert elapsed >= 0.8
    assert arm.events == [90, "P0 MoveJ", "P1", "P2", 50, "P4", "P5"]


def test_eaik_stages_solve_the_recorded_descent_insertion_and_lift():
    plan = pick.plan_pick(RECORD)
    descent, insertion, lift, handover = pick.check_fixture_lines(plan)
    assert descent.direction == pytest.approx((0.0, 0.0, -1.0))
    assert descent.distances_m[-1] == pytest.approx(0.050)
    for line, start, goal in (
        (descent, plan.overhead, plan.approach),
        (insertion, plan.approach, plan.insert),
        (lift, plan.insert, plan.lift),
        (handover, plan.lift, plan.handover),
    ):
        assert line.start[:3] == pytest.approx(start.xyz_m)
        assert line.goal[:3] == pytest.approx(goal.xyz_m)
        assert max(line.distances_m[1:] - line.distances_m[:-1]) <= 0.001
        assert len(line.joints_rad) == len(line.times_s) > 2



def test_left_fixture_translates_all_waypoints_in_base_y():
    right = pick.plan_pick(RECORD, side="right", approach_offset_mm=95)
    left = pick.plan_pick(RECORD, side="left")
    assert left.insert.xyz_m[0] - left.approach.xyz_m[0] == pytest.approx(0.095)
    for name in ("overhead", "approach", "insert", "lift"):
        a, b = getattr(right, name), getattr(left, name)
        dx, dy, dz = (v - u for u, v in zip(a.xyz_m, b.xyz_m))
        assert (dx, dy, dz) == pytest.approx((0.0, 0.190, 0.0))
        assert b.quat_xyzw == a.quat_xyzw
    assert left.overhead_joints_rad != right.overhead_joints_rad
    assert left.handover == right.handover
    for plan, dy in ((left, -0.095), (right, 0.095)):
        x, y, z = plan.lift.xyz_m
        assert plan.handover.xyz_m == pytest.approx((x, y + dy, z + 0.050))
        assert plan.handover.quat_xyzw == plan.lift.quat_xyzw
    line = pick.check_fixture_lines(left)[-1]
    assert line.goal[:3] - line.start[:3] == pytest.approx((0, -0.095, 0.050))


def test_left_fixture_rejects_unreachable_original_approach():
    with pytest.raises(ValueError, match="P1 无法求得"):
        pick.plan_pick(RECORD, side="left", approach_offset_mm=100)
