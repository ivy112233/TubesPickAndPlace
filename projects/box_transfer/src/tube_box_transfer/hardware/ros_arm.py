"""Teaching client of the persistent agx_arm_ctrl_single driver."""

import math
import time

import rclpy
from agx_arm_msgs.msg import AgxArmStatus, GripperStatus
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from scipy.spatial.transform import Rotation

from ..motion.teaching import Point


STILL_WINDOW_NS = 150_000_000  # Reuse the teaching settling window, in sensor time.
CAN_TAKEOVER_STATES = {(0, 0), (0, 2), (2, 2)}
STILL_ANGLE_RAD = math.radians(0.2)  # Above the observed 0.177° holding fluctuation.
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
LEVEL_SKIP_ANGLE_RAD = math.radians(0.6)


def angle(a, b):
    return (
        Rotation.from_quat(a.quat_xyzw).inv() * Rotation.from_quat(b.quat_xyzw)
    ).magnitude()


class RosArm:
    def __init__(self, namespace):
        rclpy.init()
        self.node = rclpy.create_node("box_teaching", namespace=namespace)
        self.pose = self.joints = None
        self.gripper_status = None
        self.node.create_subscription(
            GripperStatus, "feedback/gripper_status", self.on_gripper, 1
        )
        self.gripper_pub = self.node.create_publisher(
            JointState, "control/joint_states", 1
        )
        self.arm_status = None
        self.status_received = 0.0
        self.joint_angles = None
        self.joint_stamp = 0
        self.still_since = None
        self.still_reference = None
        self.node.create_subscription(
            AgxArmStatus, "feedback/arm_status", self.on_status, 1
        )
        self.target = None
        self.node.create_subscription(PoseStamped, "feedback/tcp_pose", self.on_pose, 1)
        self.node.create_subscription(
            JointState, "feedback/joint_states", self.on_joints, 1
        )
        self.pub = self.node.create_publisher(PoseStamped, "control/move_l", 1)
        self.joint_pub = self.node.create_publisher(JointState, "control/move_j", 1)
        self.point_pub = self.node.create_publisher(PoseStamped, "control/move_p", 1)

    def on_status(self, msg):
        if self.arm_status is None or msg.ctrl_mode != self.arm_status.ctrl_mode:
            self.still_since = None
        self.arm_status = msg
        self.status_received = time.monotonic()
        if self.target is not None and msg.motion_status == 1:
            self.execution_seen = True

    def motion_block(self):
        status = self.arm_status
        if status is None or time.monotonic() - self.status_received > 0.5:
            return "等待控制模式反馈"
        if status.arm_status == 0x04:
            return f"控制器报告目标位姿超出允许范围（ctrl_mode={status.ctrl_mode}，arm_status=4）"
        if status.ctrl_mode == 2 and status.teach_status == 2:
            return "控制器尚未切换到 CAN 控制（ctrl_mode=2，teach_status=2）"
        if status.ctrl_mode in (2, 6) or status.teach_status == 1:
            return "拖拽示教中，请退出拖拽后再调平"
        if (
            status.ctrl_mode != 1
            or status.arm_status != 0
            or status.err_status
            or any(status.joint_angle_limit)
            or any(status.communication_status_joint)
        ):
            return f"等待 CAN 控制就绪（模式 {status.ctrl_mode}，状态 {status.arm_status}）"
        return ""

    def on_gripper(self, msg):
        self.gripper_status = msg

    def gripper_width_mm(self):
        self.sample_age(self.gripper_status, "夹爪")
        width = self.gripper_status.width
        if not math.isfinite(width):
            raise ValueError("夹爪开度反馈无效")
        return width * 1000

    def set_gripper_width(self, width_mm):
        if not 0 <= width_mm <= 100:
            raise ValueError("夹爪开度范围为 0 至 100 mm")
        block = self.motion_block()
        if block:
            raise ValueError(block)
        self.gripper_width_mm()
        status = self.gripper_status
        if (
            status.driver_error_status
            or status.driver_overcurrent
            or status.voltage_too_low
            or status.motor_overheating
            or status.driver_overheating
        ):
            raise ValueError("夹爪驱动报告故障，请检查夹爪状态")
        if self.gripper_pub.get_subscription_count() != 1:
            raise ValueError("需要唯一的夹爪指令接收端")
        msg = JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = ["gripper"]
        msg.position = [width_mm / 1000]
        self.gripper_pub.publish(msg)

    def on_pose(self, msg):
        self.pose = msg

    def on_joints(self, msg):
        self.joints = msg
        positions = dict(zip(msg.name, msg.position))
        if not all(math.isfinite(positions.get(name, math.nan)) for name in ARM_JOINTS):
            self.joint_angles = None
            self.still_since = None
            return
        angles = tuple(positions[name] for name in ARM_JOINTS)
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if stamp == self.joint_stamp:
            return
        continuous = 0 < stamp - self.joint_stamp <= STILL_WINDOW_NS
        if (
            not continuous
            or self.still_since is None
            or any(
                abs(value - reference) > STILL_ANGLE_RAD
                for value, reference in zip(angles, self.still_reference)
            )
        ):
            self.still_since = stamp
            self.still_reference = angles
        self.joint_angles, self.joint_stamp = angles, stamp

    def joints_still(self):
        return (
            self.still_since is not None
            and self.joint_stamp - self.still_since >= STILL_WINDOW_NS
        )

    def ready_for_next(self):
        return self.arm_status.motion_status == 0 or (
            self.arm_status.motion_status == 1 and self.joints_still()
        )

    def sample_age(self, msg, label):
        if msg is None:
            raise ValueError(f"等待{label}反馈")
        stamp = msg.header.stamp
        age = (
            self.node.get_clock().now().nanoseconds - stamp.sec * 10**9 - stamp.nanosec
        ) / 1e9
        if not -0.05 <= age <= 0.5:
            raise ValueError(f"{label}反馈时间异常（距当前 {age:.2f} 秒）")
        return age

    def tcp_feedback(self):
        age = self.sample_age(self.pose, "TCP")
        if self.pose.header.frame_id != "base_link":
            raise ValueError("TCP 反馈坐标系不符")
        p, q = self.pose.pose.position, self.pose.pose.orientation
        return Point("TCP", (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)), age

    def observed(self):
        point, _ = self.tcp_feedback()
        self.sample_age(self.joints, "关节")
        return point

    def command(self, point, *, level_only=False, point_to_point=False):
        block = self.motion_block()
        if block:
            raise ValueError(block)
        current = self.observed()
        publisher = self.point_pub if point_to_point else self.pub
        if self.target or publisher.get_subscription_count() != 1:
            raise ValueError("需要空闲且唯一的运动指令接收端")
        if (
            level_only
            and self.ready_for_next()
            and point.xyz_m == current.xyz_m
            and angle(current, point) < LEVEL_SKIP_ANGLE_RAD
        ):
            return
        if not self.ready_for_next():
            raise ValueError("等待六轴反馈确认静止")
        self.publish_pose(point, publisher)
        self.target = point
        self.sent = time.monotonic()
        self.execution_seen = False
        self.still_since = None

    def take_control(self):
        status = self.arm_status
        if status is None or time.monotonic() - self.status_received > 0.5:
            raise ValueError("等待新的控制模式反馈")
        if (status.ctrl_mode, status.teach_status) not in CAN_TAKEOVER_STATES:
            raise ValueError(self.motion_block() or "已经处于 CAN 控制模式")
        if (
            status.arm_status
            or status.err_status
            or any(status.joint_angle_limit)
            or any(status.communication_status_joint)
        ):
            raise ValueError("控制器报告故障，请检查机械臂")
        if self.target or self.joint_pub.get_subscription_count() != 1:
            raise ValueError("需要空闲且唯一的 MoveJ 接收端")
        self.sample_age(self.joints, "关节")
        if self.joint_angles is None or not self.joints_still():
            raise ValueError("接管 CAN 前请先停稳机械臂")
        # Keep the observed joint configuration without a Cartesian IK round trip.
        self.publish_joints(self.joint_angles)

    def publish_joints(self, joints_rad):
        msg = JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = list(ARM_JOINTS)
        msg.position = list(joints_rad)
        self.joint_pub.publish(msg)

    def publish_pose(self, point, publisher):
        msg = PoseStamped()
        msg.header.frame_id = "base_link"
        msg.header.stamp = self.node.get_clock().now().to_msg()
        p, q = msg.pose.position, msg.pose.orientation
        p.x, p.y, p.z = point.xyz_m
        q.x, q.y, q.z, q.w = point.quat_xyzw
        publisher.publish(msg)

    def poll(self):
        for _ in range(6):
            rclpy.spin_once(self.node, timeout_sec=0)
        if self.target is None:
            return
        block = self.motion_block()
        if block:
            raise ValueError(block)
        self.observed()
        # A small command may leave the controller idle throughout. Use fresh
        # post-command samples; a pause while the controller is busy is ambiguous.
        if self.arm_status.motion_status == 0 and (
            self.execution_seen
            or (self.joints_still() and self.status_received > self.sent)
        ):
            self.target = None

    def accept_feedback(self):
        """End local tracking on operator request, without claiming target arrival."""
        if self.target is None:
            return False
        block = self.motion_block()
        if block:
            raise ValueError(block)
        self.observed()
        if self.status_received <= self.sent or not self.joints_still():
            raise ValueError("请在关节反馈持续静止后采用实测位置")
        self.target = None
        return True

    def feedback(self):
        self.observed()
        return dict(
            joint_names=list(self.joints.name),
            positions=list(self.joints.position),
            pose_stamp_s=self.pose.header.stamp.sec
            + self.pose.header.stamp.nanosec / 1e9,
        )

    def close(self):
        self.node.destroy_node()
        rclpy.shutdown()
