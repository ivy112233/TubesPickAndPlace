"""In-process Piper X SDK transport for fixture pickup."""

from contextlib import contextmanager
import fcntl
import math
import os
from pathlib import Path
import time

from scipy.spatial.transform import Rotation

from common.trajectory import follow_line

from ..diagnostics import get_logger
from ..motion.fixture_kinematics import (
    LINE_LEAD_M, ORIENTATION_TOLERANCE_RAD, POSITION_TOLERANCE_M, TCP_OFFSET,
    fixture_ik, fixture_line, offset_pose,
)
from ..motion.teaching import Point

logger = get_logger(__name__)
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
STANDBY_OR_TEACH_ENDED = {(0, 0), (0, 2), (2, 2)}
STILL_WINDOW_S = 0.15
STILL_ANGLE_RAD = math.radians(0.2)


@contextmanager
def driver_lease():
    """Hold exclusive control across SDK pickup and the subsequent ROS session."""
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp")
    lock_path = runtime / f"box-arm-driver-{os.getuid()}.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("搬运臂已被示教驱动或另一取盒任务占用") from exc

        yield lock.fileno()


def _verify_socketcan(robot, channel):
    """Check the bound transmit socket, independent of the SDK configuration."""
    try:
        address = robot.get_context().get_comm().send_bus.socket.getsockname()
    except (AttributeError, TypeError, OSError) as exc:
        raise RuntimeError("无法核验 SDK 实际绑定的 SocketCAN 接口") from exc
    if (not isinstance(address, tuple) or not address or not isinstance(address[0], str)
            or not address[0].strip() or address[0] != channel):
        raise RuntimeError(f"SDK 的 SocketCAN 绑定与预期接口 {channel} 不符，实际地址 {address!r}")


@contextmanager
def connected_piper(channel: str, *, wait_for_feedback=True, verify_binding=None):
    from pyAgxArm import AgxArmFactory, PiperFW, create_agx_arm_config

    config = create_agx_arm_config(
        robot="piper_x", comm="can", channel=channel, firmeware_version=PiperFW.V189
    )
    robot = AgxArmFactory.create_arm(config)
    try:
        if verify_binding is not None:
            if not isinstance(channel, str) or not channel.strip():
                raise ValueError("请指定非空的 SocketCAN 接口")
            verify_binding()
        robot.connect()
        if verify_binding is not None:
            verify_binding()
            _verify_socketcan(robot, channel)
        gripper = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        arm = PiperCanArm(robot, gripper, config["joint_limits"])
        if wait_for_feedback:
            arm.wait_for_feedback(channel)
        yield arm
    finally:
        # Keep motor enable, gripper target and the Linux CAN interface.
        robot.disconnect()


@contextmanager
def piper_session(channel: str, *, verify_binding=None):
    with driver_lease(), connected_piper(channel, verify_binding=verify_binding) as arm:
        yield arm


def fresh(sample):
    return sample is not None and -0.05 <= time.time() - sample.timestamp <= 0.5


class PiperCanArm:
    def __init__(self, robot, gripper, joint_limits=None):
        self.robot = robot
        self.gripper = gripper
        self.joint_limits = joint_limits
        self.status = self.pose = self.joints = self.grip = None
        self.stop_control = None
        self.before_command = None
        self.on_action = None
        self.target = None
        self.joint_stamp = None
        self.still_since = None
        self.still_reference = None

    @property
    def arm_status(self):
        return self.status.msg

    @property
    def gripper_status(self):
        return self.grip.msg.foc_status

    def check_cancelled(self):
        if self.stop_control is not None:
            self.stop_control.check()

    def write_command(self, method, *args, **kwargs):
        if self.stop_control is not None:
            return self.stop_control.write(method, *args, **kwargs)
        return method(*args, **kwargs)

    def poll(self):
        self.check_cancelled()
        self.status = self.robot.get_arm_status()
        self.pose = self.robot.get_flange_pose()
        self.joints = self.robot.get_joint_angles()
        self.grip = self.gripper.get_gripper_status()
        if not fresh(self.joints) or len(self.joints.msg) != 6 or not all(
            math.isfinite(q) for q in self.joints.msg
        ):
            self.still_since = None
            return
        stamp = self.joints.timestamp
        if stamp == self.joint_stamp:
            return
        angles = tuple(self.joints.msg)
        continuous = (
            self.joint_stamp is not None
            and 0 < stamp - self.joint_stamp <= STILL_WINDOW_S
        )
        if not continuous or self.still_since is None or any(
            abs(q - ref) > STILL_ANGLE_RAD for q, ref in zip(angles, self.still_reference)
        ):
            self.still_since = stamp
            self.still_reference = angles
        self.joint_stamp = stamp

    def wait_for_feedback(self, channel):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            self.poll()
            if all(fresh(sample) for sample in (self.status, self.pose, self.joints, self.grip)):
                if self.joints_still():
                    return
            time.sleep(0.01)
        raise TimeoutError(f"{channel} 未收到完整、新鲜且静止的 Piper X 反馈，请检查 CAN 激活和供电")

    def joints_still(self):
        return (
            fresh(self.joints)
            and self.still_since is not None
            and self.joint_stamp - self.still_since >= STILL_WINDOW_S
        )

    def controller_fault(self):
        if not fresh(self.status):
            return "控制器反馈缺失或过期"
        status = self.arm_status
        if int(status.arm_status) == 4:
            return "控制器报告目标位姿超出允许范围（arm_status=4）"
        if int(status.arm_status) or int(status.err_code):
            return f"控制器报告异常（arm_status={int(status.arm_status)}，err_code={int(status.err_code)}）"
        return ""

    def joints_enabled(self):
        enabled = self.robot.get_joints_enable_status_list()
        return len(enabled) == len(ARM_JOINTS) and all(enabled)

    def motion_block(self):
        fault = self.controller_fault()
        if fault:
            return fault
        status = self.arm_status
        if status.ctrl_mode != 1 or status.teach_status == 1:
            return f"CAN 控制未就绪（ctrl_mode={int(status.ctrl_mode)}，teach_status={int(status.teach_status)}）"
        if not self.joints_enabled():
            return "机械臂关节未全部使能"
        return ""

    def ready_for_next(self):
        return self.arm_status.motion_status == 0 or (
            self.arm_status.motion_status == 1 and self.joints_still()
        )

    def ensure_can_control(self):
        mode = (self.arm_status.ctrl_mode, self.arm_status.teach_status)
        fault = self.controller_fault()
        if fault:
            raise ValueError(fault)
        if mode not in STANDBY_OR_TEACH_ENDED and (mode[0] != 1 or mode[1] == 1):
            raise ValueError(self.motion_block())
        deadline = time.monotonic() + 5
        while not self.joints_enabled():
            if time.monotonic() >= deadline:
                raise TimeoutError("机械臂关节使能超时")
            self.write_command(self.robot.enable)
            time.sleep(0.05)
            self.poll()
            fault = self.controller_fault()
            if fault:
                raise ValueError(fault)
        mode = (self.arm_status.ctrl_mode, self.arm_status.teach_status)
        if mode not in STANDBY_OR_TEACH_ENDED:
            block = self.motion_block()
            if block:
                raise ValueError(block)
            return
        if not self.joints_still():
            raise ValueError("接管 CAN 前请先停稳机械臂")
        self.write_command(self.robot.set_speed_percent, 10)
        self.send_joints(self.joints.msg)
        self.still_since = None
        logger.info("已发送当前六轴关节角作为保持目标，等待 CAN 控制就绪")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            self.poll()
            fault = self.controller_fault()
            if fault:
                raise ValueError(fault)
            mode = (self.arm_status.ctrl_mode, self.arm_status.teach_status)
            block = self.motion_block()
            if not block and self.joints_still():
                return
            if block and mode not in STANDBY_OR_TEACH_ENDED:
                raise ValueError(block)
            time.sleep(0.01)
        raise TimeoutError("原位保持后未确认 CAN 控制就绪")

    def observed(self):
        if not fresh(self.pose) or not fresh(self.joints):
            raise ValueError("TCP 或关节反馈缺失或过期")
        pose = offset_pose(self.pose.msg, TCP_OFFSET[2])
        return Point(
            "TCP", tuple(pose[:3]), tuple(Rotation.from_euler("xyz", pose[3:]).as_quat())
        )

    def feedback(self):
        self.observed()
        return dict(
            joint_names=ARM_JOINTS,
            positions=self.joints.msg,
            pose_stamp_s=self.pose.timestamp,
        )

    def gripper_width_mm(self):
        if not fresh(self.grip) or not math.isfinite(self.grip.msg.value):
            raise ValueError("夹爪开度反馈缺失、过期或无效")
        return self.grip.msg.value * 1000

    def send_joints(self, joints_rad):
        if self.before_command:
            self.before_command()
        target = list(joints_rad)
        stamp = time.time_ns()
        self.write_command(self.robot.move_j, target)
        if self.on_action:
            self.on_action(stamp, target, None)

    def set_gripper_width(self, width_mm):
        if not 0 <= width_mm <= 100:
            raise ValueError("夹爪开度范围为 0 至 100 mm")
        block = self.motion_block()
        if block:
            raise ValueError(block)
        self.gripper_width_mm()
        status = self.gripper_status
        if (status.driver_error_status or status.driver_overcurrent or status.voltage_too_low
                or status.driver_overheating or status.motor_overheating):
            raise ValueError("夹爪驱动报告故障")
        if self.before_command:
            self.before_command()
        if not status.driver_enable_status:
            self.write_command(self.gripper.reset_gripper)
        stamp = time.time_ns()
        self.write_command(self.gripper.move_gripper_m, value=width_mm / 1000, force=1.0)
        if self.on_action:
            self.on_action(stamp, None, width_mm / 1000)

    def check_motion(self):
        block = self.motion_block()
        if block:
            raise ValueError(block)
        self.observed()
        if self.target is not None or not self.ready_for_next():
            raise ValueError("等待六轴反馈确认静止")

    def follow_linear(self, point, check_feedback):
        self.check_motion()
        start = self.observed()
        solver = fixture_ik(self.joint_limits)
        plan = fixture_line(solver, start, point, self.joints.msg)
        self.poll()
        self.check_motion()
        actual = self.observed()
        if math.dist(start.xyz_m, actual.xyz_m) > POSITION_TOLERANCE_M:
            raise ValueError(f"{point.name} · 规划期间末端已离开起点")

        initial = Rotation.from_quat(start.quat_xyzw)
        rotation = (initial.inv() * Rotation.from_quat(point.quat_xyzw)).as_rotvec()

        def read_progress():
            self.poll()
            block = self.motion_block()
            if block:
                raise ValueError(block)
            check_feedback()
            actual = self.observed()
            along, cross_track = plan.line_error(actual.xyz_m)
            fraction = min(1.0, max(0.0, along / plan.distances_m[-1]))
            expected = initial * Rotation.from_rotvec(fraction * rotation)
            attitude_error = (expected.inv() * Rotation.from_quat(actual.quat_xyzw)).magnitude()
            if cross_track > POSITION_TOLERANCE_M or attitude_error > ORIENTATION_TOLERANCE_RAD:
                raise ValueError(f"{point.name} · 实测位姿偏离 EAIK 直线路径")
            return along

        self.write_command(self.robot.set_speed_percent, 30)
        automatic = self.robot.get_auto_set_motion_mode_enabled()
        self.write_command(self.robot.set_motion_mode, "j")
        self.write_command(self.robot.set_auto_set_motion_mode_enabled, False)
        # Loaded moves can settle short of a 1 mm command. Keep their lead
        # within the existing 3 mm TCP tolerance, including during a stall.
        maximum_lead = POSITION_TOLERANCE_M if point.name in ("P4", "P5") else LINE_LEAD_M
        try:
            follow_line(
                plan, read_progress=read_progress,
                send_joints=self.send_joints,
                maximum_lead_m=maximum_lead, stall_timeout_s=30.0,
            )
        finally:
            self.write_command(self.robot.set_auto_set_motion_mode_enabled, automatic)
        self.target = point
        self.still_since = None

    def command_joints(self, point, joints_rad):
        self.check_motion()
        self.write_command(self.robot.set_speed_percent, 10)
        self.send_joints(joints_rad)
        self.target = point
        self.still_since = None

    def accept_feedback(self):
        if not self.joints_still():
            return False
        self.target = None
        return True
