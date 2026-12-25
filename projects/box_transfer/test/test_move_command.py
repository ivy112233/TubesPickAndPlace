from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("rclpy")
pytest.importorskip("agx_arm_msgs.msg")
from tube_box_transfer.hardware.ros_arm import RosArm
from tube_box_transfer.motion.teaching import Session


@pytest.mark.parametrize("action", ["level", "translate", "rotate", "point_to_point"])
def test_single_final_target_per_action(tmp_path, action):
    session = Session(tmp_path)
    start = session.current
    if action == "level":
        session.begin()
    elif action in ("translate", "point_to_point"):
        session.jog(0, 0.03)
    else:
        session.jog(4, 0.5)
    arm = RosArm.__new__(RosArm)
    arm.target = None
    arm.motion_block = lambda: ""
    arm.observed = lambda: start
    arm.arm_status = SimpleNamespace(motion_status=0)
    arm.pub = Mock()
    arm.pub.get_subscription_count.return_value = 1
    arm.point_pub = Mock()
    arm.point_pub.get_subscription_count.return_value = 1
    arm.node = Mock()
    from builtin_interfaces.msg import Time

    arm.node.get_clock.return_value.now.return_value.to_msg.return_value = Time()
    arm.command(
        session.current,
        level_only=action == "level",
        point_to_point=action == "point_to_point",
    )
    arm.execution_seen = True
    with patch("rclpy.spin_once"):
        arm.arm_status.motion_status = 1
        arm.poll()
        assert arm.target is not None
        arm.arm_status.motion_status = 0
        arm.poll()
    assert arm.target is None
    used, unused = (
        (arm.point_pub, arm.pub)
        if action == "point_to_point"
        else (arm.pub, arm.point_pub)
    )
    unused.publish.assert_not_called()
    used.publish.assert_called_once()
    pose = used.publish.call_args.args[0].pose
    assert (pose.position.x, pose.position.y, pose.position.z) == pytest.approx(
        session.current.xyz_m
    )
    q = pose.orientation
    rotation = Rotation.from_quat([q.x, q.y, q.z, q.w])
    assert (
        rotation.inv() * Rotation.from_quat(session.current.quat_xyzw)
    ).magnitude() == pytest.approx(0)


def test_idle_deadband_releases_without_claiming_motion():
    arm = RosArm.__new__(RosArm)
    arm.node = Mock()
    arm.target = object()
    arm.sent = 100
    arm.status_received = 99
    arm.arm_status = SimpleNamespace(motion_status=0)
    arm.execution_seen = False
    arm.motion_block = lambda: ""
    arm.observed = Mock()
    arm.joints_still = Mock(return_value=True)
    with patch("rclpy.spin_once"):
        arm.poll()
        assert arm.target is not None
        arm.status_received = 101
        arm.arm_status.motion_status = 1
        arm.poll()
        assert arm.target is not None
        arm.arm_status.motion_status = 0
        arm.poll()
        assert arm.target is None


def test_accept_feedback_requires_fresh_stationary_measurements():
    arm = RosArm.__new__(RosArm)
    arm.target = object()
    arm.sent, arm.status_received = 100, 101
    arm.motion_block = lambda: ""
    arm.observed = Mock(side_effect=ValueError("stale feedback"))
    arm.joints_still = Mock(return_value=False)
    with pytest.raises(ValueError, match="stale"):
        arm.accept_feedback()
    arm.observed.side_effect = None
    with pytest.raises(ValueError):
        arm.accept_feedback()
    assert arm.target is not None
    arm.joints_still.return_value = True
    assert arm.accept_feedback() and arm.target is None


def test_gripper_command_only_addresses_the_gripper():
    from builtin_interfaces.msg import Time
    from agx_arm_msgs.msg import GripperStatus

    arm = RosArm.__new__(RosArm)
    arm.node = Mock()
    arm.node.get_clock.return_value.now.return_value.to_msg.return_value = Time()
    arm.gripper_pub = Mock()
    arm.gripper_pub.get_subscription_count.return_value = 1
    arm.motion_block = lambda: ""
    arm.sample_age = Mock(return_value=0.0)
    arm.on_gripper(GripperStatus(width=0.042))
    assert arm.gripper_width_mm() == pytest.approx(42)
    arm.set_gripper_width(30.5)
    arm.gripper_pub.publish.assert_called_once()
    msg = arm.gripper_pub.publish.call_args.args[0]
    assert msg.name == ["gripper"]
    assert msg.position[0] == pytest.approx(0.0305)
    for invalid in (-1, 101, float("nan")):
        with pytest.raises(ValueError):
            arm.set_gripper_width(invalid)
    arm.sample_age.side_effect = ValueError("stale")
    with pytest.raises(ValueError, match="stale"):
        arm.set_gripper_width(50)
    arm.gripper_pub.publish.assert_called_once()


def test_standby_takeover_publishes_only_current_arm_joint_angles():
    import time

    from agx_arm_msgs.msg import AgxArmStatus
    from builtin_interfaces.msg import Time

    arm = RosArm.__new__(RosArm)
    arm.arm_status = AgxArmStatus(ctrl_mode=0, teach_status=0)
    arm.status_received = time.monotonic()
    arm.target = None
    arm.joints = Mock()
    arm.joint_angles = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
    arm.joints_still = Mock(return_value=True)
    arm.sample_age = Mock()
    arm.node = Mock()
    arm.node.get_clock.return_value.now.return_value.to_msg.return_value = Time()
    arm.joint_pub = Mock()
    arm.joint_pub.get_subscription_count.return_value = 1
    arm.take_control()
    arm.joint_pub.publish.assert_called_once()
    msg = arm.joint_pub.publish.call_args.args[0]
    assert msg.name == [f"joint{i}" for i in range(1, 7)]
    assert tuple(msg.position) == arm.joint_angles


def test_joint_stillness_accepts_holding_jitter_but_rejects_accumulated_motion():
    import math

    from builtin_interfaces.msg import Time
    from sensor_msgs.msg import JointState

    arm = RosArm.__new__(RosArm)
    arm.joint_stamp = 0
    arm.still_since = None
    msg = JointState()
    msg.name = [f"joint{i}" for i in range(1, 7)]

    def feed(step, angle_deg):
        msg.header.stamp = Time(sec=1, nanosec=step * 5_000_000)
        msg.position = [0.0, math.radians(angle_deg), 0.0, 0.0, 0.0, 0.0]
        arm.on_joints(msg)

    for step in range(31):
        feed(step, 0.177 if step % 2 else 0.0)
    assert arm.joints_still()

    # Each increment is small, but the window must detect their total.
    for step in range(31, 61):
        feed(step, (step - 30) * 0.025)
    assert not arm.joints_still()
