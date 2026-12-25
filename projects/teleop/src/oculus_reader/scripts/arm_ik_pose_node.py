#!/usr/bin/env python3
import os
from typing import List

import casadi
import numpy as np
import pinocchio as pin
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose, PoseStamped
from pinocchio import casadi as cpin
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

from ik_safety_contract import (
    canonical_joint_positions,
    feedback_freshness_error,
    pose_residual,
)
    

def xyzrpy_to_mat(x: float, y: float, z: float, roll: float, pitch: float, yaw: float) -> np.ndarray:
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()
    mat[:3, 3] = np.array([x, y, z])
    return mat


def pose_to_mat(pose: Pose) -> np.ndarray:
    mat = np.eye(4)
    quat = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
    mat[:3, :3] = Rotation.from_quat(quat).as_matrix()
    mat[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
    return mat


class ArmIK:
    def __init__(
        self,
        urdf_path: str,
        package_dirs: List[str],
        locked_joints: List[str],
        ee_parent_joint: str,
        ee_frame_name: str,
        tool_pre_rot_rpy: List[float],
        tool_translation_xyz: List[float],
        collision_pairs_flat: List[int],
        w_pos: float,
        w_ori: float,
        w_reg: float,
        w_smooth: float,
        ipopt_max_iter: int,
        ipopt_tol: float,
        enable_visualization: bool,
        viewer_open_browser: bool,
        viewer_model_name: str,
        viewer_target_frame_name: str,
        viewer_axis_length: float,
        viewer_axis_width: float,
    ):
        self.robot = pin.RobotWrapper.BuildFromURDF(urdf_path, package_dirs=package_dirs)
        unique_locked_joints = self._deduplicate_locked_joints(locked_joints)
        self.reduced_robot = self.robot.buildReducedRobot(
            list_of_joints_to_lock=unique_locked_joints,
            reference_configuration=np.zeros(self.robot.model.nq),
        )

        first = xyzrpy_to_mat(0.0, 0.0, 0.0, tool_pre_rot_rpy[0], tool_pre_rot_rpy[1], tool_pre_rot_rpy[2])
        second = xyzrpy_to_mat(tool_translation_xyz[0], tool_translation_xyz[1], tool_translation_xyz[2], 0.0, 0.0, 0.0)
        ee_mat = first @ second
        quat = Rotation.from_matrix(ee_mat[:3, :3]).as_quat()  # x y z w

        self.reduced_robot.model.addFrame(
            pin.Frame(
                ee_frame_name,
                self.reduced_robot.model.getJointId(ee_parent_joint),
                pin.SE3(
                    pin.Quaternion(quat[3], quat[0], quat[1], quat[2]),
                    np.array(ee_mat[:3, 3]),
                ),
                pin.FrameType.OP_FRAME,
            )
        )
        # addFrame changes the model frame count; rebuild cached data before FK.
        self.reduced_robot.data = self.reduced_robot.model.createData()

        self.geom_model = self.reduced_robot.collision_model
        for i in range(0, len(collision_pairs_flat), 2):
            a = collision_pairs_flat[i]
            b = collision_pairs_flat[i + 1]
            self.geom_model.addCollisionPair(pin.CollisionPair(a, b))
        self.geometry_data = pin.GeometryData(self.geom_model)

        self.cmodel = cpin.Model(self.reduced_robot.model)
        self.cdata = self.cmodel.createData()
        self.cq = casadi.SX.sym("q", self.reduced_robot.model.nq, 1)
        self.ctf = casadi.SX.sym("tf", 4, 4)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)
        self.ee_id = self.reduced_robot.model.getFrameId(ee_frame_name)

        # Pinocchio's symbolic log6 has an undefined derivative at the exact
        # identity transform. RG rebase deliberately creates that zero-error
        # case, so IPOPT previously received NaN on its first gradient. Use a
        # finite chordal rotation residual instead; teleoperation remains local
        # and the accepted result is separately checked with shortest-angle
        # pose_residual below.
        current_ee = self.cdata.oMf[self.ee_id]
        target_ee = cpin.SE3(self.ctf)
        position_residual = current_ee.translation - target_ee.translation
        rotation_residual = casadi.reshape(
            current_ee.rotation - target_ee.rotation,
            9,
            1,
        )
        self.error = casadi.Function(
            "error",
            [self.cq, self.ctf],
            [casadi.vertcat(position_residual, rotation_residual)],
        )

        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(self.reduced_robot.model.nq)
        self.param_q_prev = self.opti.parameter(self.reduced_robot.model.nq)
        self.param_tf = self.opti.parameter(4, 4)

        error_vec = self.error(self.var_q, self.param_tf)
        pos_error = error_vec[:3]
        ori_error = error_vec[3:]
        total_cost = casadi.sumsqr(w_pos * pos_error) + casadi.sumsqr(w_ori * ori_error)
        regularization = casadi.sumsqr(self.var_q)
        smooth_cost = casadi.sumsqr(self.var_q - self.param_q_prev)
        self.opti.minimize(total_cost + w_reg * regularization + w_smooth * smooth_cost)

        self.opti.subject_to(
            self.opti.bounded(
                self.reduced_robot.model.lowerPositionLimit,
                self.var_q,
                self.reduced_robot.model.upperPositionLimit,
            )
        )

        self.opti.solver(
            "ipopt",
            {"ipopt": {"print_level": 0, "max_iter": ipopt_max_iter, "tol": ipopt_tol}, "print_time": False},
        )

        self.enable_visualization = enable_visualization
        self.vis = None
        self.viewer_target_frame_name = viewer_target_frame_name
        if self.enable_visualization:
            self._init_visualizer(
                open_browser=viewer_open_browser,
                viewer_model_name=viewer_model_name,
                target_frame_name=viewer_target_frame_name,
                axis_length=viewer_axis_length,
                axis_width=viewer_axis_width,
            )

    def _deduplicate_locked_joints(self, locked_joints: List[str]) -> List[str]:
        unique_names: List[str] = []
        seen_joint_ids = set()
        for joint_name in locked_joints:
            try:
                joint_id = self.robot.model.getJointId(joint_name)
            except Exception:
                continue
            if joint_id <= 0:
                continue
            if joint_id in seen_joint_ids:
                continue
            seen_joint_ids.add(joint_id)
            unique_names.append(joint_name)
        return unique_names

    @property
    def nq(self) -> int:
        return self.reduced_robot.model.nq

    def active_joint_names(self) -> List[str]:
        names = [n for n in self.reduced_robot.model.names if n != "universe"]
        return names

    def solve(self, target_pose: np.ndarray, measured_q: np.ndarray) -> np.ndarray:
        # More than one target can arrive between joint feedback callbacks.
        # A previous candidate may never have passed the mux or reached the arm.
        self.opti.set_initial(self.var_q, measured_q)
        self.opti.set_value(self.param_q_prev, measured_q)
        self.opti.set_value(self.param_tf, target_pose)
        self.display_target(target_pose)

        self.opti.solve_limited()
        sol_q = np.array(self.opti.value(self.var_q)).reshape(-1)
        self.display_solution(sol_q)
        return sol_q

    def check_self_collision(self, q: np.ndarray) -> bool:
        pin.forwardKinematics(self.reduced_robot.model, self.reduced_robot.data, q)
        pin.updateGeometryPlacements(self.reduced_robot.model, self.reduced_robot.data, self.geom_model, self.geometry_data)
        return pin.computeCollisions(self.geom_model, self.geometry_data, False)

    def end_effector_pose(self, q: np.ndarray) -> np.ndarray:
        """Return the base-frame pose of the configured IK end effector."""
        q_array = np.asarray(q, dtype=float)
        if q_array.shape != (self.nq,):
            raise ValueError(f"Expected {self.nq} joint values, got shape {q_array.shape}.")
        pin.framesForwardKinematics(self.reduced_robot.model, self.reduced_robot.data, q_array)
        return self.reduced_robot.data.oMf[self.ee_id].homogeneous.copy()

    def _init_visualizer(
        self,
        open_browser: bool,
        viewer_model_name: str,
        target_frame_name: str,
        axis_length: float,
        axis_width: float,
    ) -> None:
        import meshcat.geometry as mg
        from pinocchio.visualize import MeshcatVisualizer

        self.vis = MeshcatVisualizer(self.reduced_robot.model, self.reduced_robot.collision_model, self.reduced_robot.visual_model)
        self.vis.initViewer(open=open_browser)
        self.vis.loadViewerModel(viewer_model_name)
        self.vis.display(pin.neutral(self.reduced_robot.model))

        frame_axis_positions = (
            np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]]).astype(np.float32).T
        )
        frame_axis_colors = (
            np.array([[1, 0, 0], [1, 0.6, 0], [0, 1, 0], [0.6, 1, 0], [0, 0, 1], [0, 0.6, 1]]).astype(np.float32).T
        )
        self.vis.viewer[target_frame_name].set_object(
            mg.LineSegments(
                mg.PointsGeometry(position=axis_length * frame_axis_positions, color=frame_axis_colors),
                mg.LineBasicMaterial(linewidth=axis_width, vertexColors=True),
            )
        )

    def display_target(self, target_pose: np.ndarray) -> None:
        if self.vis is not None:
            self.vis.viewer[self.viewer_target_frame_name].set_transform(target_pose)

    def display_solution(self, q: np.ndarray) -> None:
        if self.vis is not None:
            self.vis.display(q)


class ArmIKPoseNode(Node):
    def __init__(self):
        super().__init__("arm_ik_pose_node")

        self.declare_parameter("robot_description_package", "nero_description")
        self.declare_parameter("urdf_relative_path", "urdf/nero.urdf")
        self.declare_parameter("locked_joints", ["joint8"])
        self.declare_parameter("ee_parent_joint", "joint7")
        self.declare_parameter("ee_frame_name", "ee")
        self.declare_parameter("tool_pre_rot_rpy", [-1.57, 0.0, -1.57])
        self.declare_parameter("tool_translation_xyz", [0.0, 0.023, 0.064])
        self.declare_parameter("collision_pairs_flat", [5, 0, 5, 1, 5, 2, 5, 3])
        self.declare_parameter("enable_collision_check", False)

        self.declare_parameter("w_pos", 20.0)
        self.declare_parameter("w_ori", 2.0)
        self.declare_parameter("w_reg", 0.01)
        self.declare_parameter("w_smooth", 2.0)
        self.declare_parameter("ipopt_max_iter", 50)
        self.declare_parameter("ipopt_tol", 1e-4)
        self.declare_parameter("enable_visualization", False)
        self.declare_parameter("viewer_open_browser", True)
        self.declare_parameter("viewer_model_name", "pinocchio")
        self.declare_parameter("viewer_target_frame_name", "ee_target")
        self.declare_parameter("viewer_axis_length", 0.1)
        self.declare_parameter("viewer_axis_width", 10.0)

        self.declare_parameter("pose_stamped_topic", "")
        self.declare_parameter("feedback_joint_topic", "")
        self.declare_parameter("pin_joint_status_topic", "pin_joint_status")
        self.declare_parameter("ik_valid_topic", "/teleop/ik_valid")
        self.declare_parameter("feedback_timeout_s", 0.15)
        self.declare_parameter("max_ik_joint_delta_rad", 0.15)
        self.declare_parameter("max_position_residual_m", 0.015)
        self.declare_parameter("max_rotation_residual_rad", 0.15)
        self.declare_parameter("simulation_feedback", False)
        self.declare_parameter("simulation_feedback_joint_topic", "")
        self.declare_parameter("simulation_feedback_tcp_pose_topic", "")
        self.declare_parameter("simulation_feedback_rate_hz", 30.0)
        # NOTE: Empty list default is inferred as BYTE_ARRAY in rclpy.
        # Use string array default to keep YAML STRING_ARRAY override compatible.
        self.declare_parameter("output_joint_names", [""])

        package_name = self.get_parameter("robot_description_package").value
        urdf_rel = self.get_parameter("urdf_relative_path").value
        locked_joints = list(self.get_parameter("locked_joints").value)
        ee_parent_joint = self.get_parameter("ee_parent_joint").value
        ee_frame_name = self.get_parameter("ee_frame_name").value
        tool_pre_rot_rpy = list(self.get_parameter("tool_pre_rot_rpy").value)
        tool_translation_xyz = list(self.get_parameter("tool_translation_xyz").value)
        collision_pairs_flat = [int(v) for v in self.get_parameter("collision_pairs_flat").value]
        if len(collision_pairs_flat) % 2 != 0:
            raise ValueError("collision_pairs_flat length must be even, e.g. [5,0,5,1].")
        enable_collision_check = bool(self.get_parameter("enable_collision_check").value)

        w_pos = float(self.get_parameter("w_pos").value)
        w_ori = float(self.get_parameter("w_ori").value)
        w_reg = float(self.get_parameter("w_reg").value)
        w_smooth = float(self.get_parameter("w_smooth").value)
        ipopt_max_iter = int(self.get_parameter("ipopt_max_iter").value)
        ipopt_tol = float(self.get_parameter("ipopt_tol").value)
        enable_visualization = bool(self.get_parameter("enable_visualization").value)
        viewer_open_browser = bool(self.get_parameter("viewer_open_browser").value)
        viewer_model_name = self.get_parameter("viewer_model_name").value
        viewer_target_frame_name = self.get_parameter("viewer_target_frame_name").value
        viewer_axis_length = float(self.get_parameter("viewer_axis_length").value)
        viewer_axis_width = float(self.get_parameter("viewer_axis_width").value)

        pose_stamped_topic = str(self.get_parameter("pose_stamped_topic").value).strip()
        feedback_joint_topic = str(self.get_parameter("feedback_joint_topic").value).strip()
        pin_joint_status_topic = str(self.get_parameter("pin_joint_status_topic").value).strip()
        self.simulation_feedback = bool(self.get_parameter("simulation_feedback").value)
        simulation_feedback_joint_topic = str(
            self.get_parameter("simulation_feedback_joint_topic").value
        ).strip()
        simulation_feedback_tcp_pose_topic = str(
            self.get_parameter("simulation_feedback_tcp_pose_topic").value
        ).strip()
        simulation_feedback_rate_hz = float(
            self.get_parameter("simulation_feedback_rate_hz").value
        )

        package_path = get_package_share_directory(package_name)
        urdf_path = os.path.join(package_path, urdf_rel)
        self.ik = ArmIK(
            urdf_path=urdf_path,
            package_dirs=[package_path],
            locked_joints=locked_joints,
            ee_parent_joint=ee_parent_joint,
            ee_frame_name=ee_frame_name,
            tool_pre_rot_rpy=tool_pre_rot_rpy,
            tool_translation_xyz=tool_translation_xyz,
            collision_pairs_flat=collision_pairs_flat,
            w_pos=w_pos,
            w_ori=w_ori,
            w_reg=w_reg,
            w_smooth=w_smooth,
            ipopt_max_iter=ipopt_max_iter,
            ipopt_tol=ipopt_tol,
            enable_visualization=enable_visualization,
            viewer_open_browser=viewer_open_browser,
            viewer_model_name=viewer_model_name,
            viewer_target_frame_name=viewer_target_frame_name,
            viewer_axis_length=viewer_axis_length,
            viewer_axis_width=viewer_axis_width,
        )
        dedup_locked = self.ik._deduplicate_locked_joints(locked_joints)
        self.get_logger().info(f"locked_joints(raw)={locked_joints}, locked_joints(dedup)={dedup_locked}")

        output_joint_names = list(self.get_parameter("output_joint_names").value)
        #self.output_joint_names = output_joint_names if len(output_joint_names) == self.ik.nq else self.ik.active_joint_names()
        self.output_joint_names = output_joint_names

        self.ik_valid_topic = str(self.get_parameter("ik_valid_topic").value)
        self.feedback_timeout_s = float(
            self.get_parameter("feedback_timeout_s").value
        )
        self.max_ik_joint_delta_rad = float(
            self.get_parameter("max_ik_joint_delta_rad").value
        )
        self.max_position_residual_m = float(
            self.get_parameter("max_position_residual_m").value
        )
        self.max_rotation_residual_rad = float(
            self.get_parameter("max_rotation_residual_rad").value
        )
        safety_values = np.asarray(
            [
                self.feedback_timeout_s,
                self.max_ik_joint_delta_rad,
                self.max_position_residual_m,
                self.max_rotation_residual_rad,
            ],
            dtype=np.float64,
        )
        if not np.isfinite(safety_values).all() or np.any(safety_values <= 0.0):
            raise ValueError("IK safety limits must be finite and positive")

        self.feedback_q = None
        self.feedback_source_timestamp = None
        self.feedback_arrival_timestamp = None
        
        self.pub_joint = self.create_publisher(JointState, pin_joint_status_topic, 10)
        self.pub_collision = self.create_publisher(Bool, f"{pin_joint_status_topic}_collision", 10)
        self.pub_ik_valid = self.create_publisher(Bool, self.ik_valid_topic, 10)
        self.enable_collision_check = enable_collision_check

        if pose_stamped_topic:
            self.create_subscription(PoseStamped, pose_stamped_topic, self.pose_stamped_callback, 10)
        if feedback_joint_topic:
            self.create_subscription(JointState, feedback_joint_topic, self.feedback_joint_callback, 10)
        if not pose_stamped_topic:
            raise ValueError("pose_stamped_topic cannot be empty.")

        self._simulated_q = np.zeros(self.ik.nq)
        self.pub_sim_joint = None
        self.pub_sim_tcp = None
        self.simulation_feedback_timer = None
        if self.simulation_feedback:
            simulation_feedback_joint_topic = simulation_feedback_joint_topic or feedback_joint_topic
            if not simulation_feedback_joint_topic or not simulation_feedback_tcp_pose_topic:
                raise ValueError(
                    "simulation_feedback requires simulation_feedback_joint_topic and "
                    "simulation_feedback_tcp_pose_topic."
                )
            self.pub_sim_joint = self.create_publisher(JointState, simulation_feedback_joint_topic, 10)
            self.pub_sim_tcp = self.create_publisher(PoseStamped, simulation_feedback_tcp_pose_topic, 10)
            self.simulation_feedback_timer = self.create_timer(
                1.0 / max(simulation_feedback_rate_hz, 1.0),
                self._publish_simulation_feedback,
            )
            self._publish_simulation_feedback()

        self.get_logger().info(
            f"IK node ready. URDF={urdf_path}, input=({pose_stamped_topic}), "
            f"output={pin_joint_status_topic}, nq={self.ik.nq}, "
            f"max_joint_delta={self.max_ik_joint_delta_rad:.3f} rad"
        )
        if self.simulation_feedback:
            self.get_logger().info(
                "RViz-only simulation feedback is enabled; no CAN driver is used by this node."
            )

    def feedback_joint_callback(self, msg: JointState) -> None:
        q = canonical_joint_positions(
            msg.name,
            msg.position,
            self.output_joint_names,
        )
        if q is None or q.shape != (self.ik.nq,):
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        source_timestamp = float(msg.header.stamp.sec) + (
            float(msg.header.stamp.nanosec) * 1e-9
        )
        self.feedback_q = q
        self.feedback_source_timestamp = source_timestamp
        self.feedback_arrival_timestamp = now

    def _publish_ik_valid(self, valid: bool) -> None:
        message = Bool()
        message.data = bool(valid)
        self.pub_ik_valid.publish(message)

    def _latch_ik_fault(self, reason: str) -> None:
        self.get_logger().error(f"IK safety check failed: {reason}")
        self._publish_ik_valid(False)

    def _fresh_feedback_error(self, now: float):
        if (
            self.feedback_q is None
            or self.feedback_source_timestamp is None
            or self.feedback_arrival_timestamp is None
        ):
            return "joint feedback is unavailable"
        return feedback_freshness_error(
            self.feedback_source_timestamp,
            self.feedback_arrival_timestamp,
            now,
            self.feedback_timeout_s,
        )

    def pose_stamped_callback(self, msg: PoseStamped) -> None:
        try:
            target_pose = pose_to_mat(msg.pose)
        except Exception as error:
            self._latch_ik_fault(f"invalid target pose: {error}")
            return
        self._solve_and_publish(target_pose, stamp=msg.header.stamp)

    def _publish_simulation_feedback(self, stamp=None) -> None:
        """Publish simulated state so delta teleoperation can rebase without a real arm."""
        if self.pub_sim_joint is None or self.pub_sim_tcp is None:
            return

        if stamp is None:
            stamp = self.get_clock().now().to_msg()

        joint_msg = JointState()
        joint_msg.header.stamp = stamp
        joint_msg.name = self.output_joint_names
        joint_msg.position = self._output_positions(self._simulated_q)
        self.pub_sim_joint.publish(joint_msg)

        tcp_matrix = self.ik.end_effector_pose(self._simulated_q)
        quat = Rotation.from_matrix(tcp_matrix[:3, :3]).as_quat()
        tcp_msg = PoseStamped()
        tcp_msg.header.stamp = stamp
        tcp_msg.header.frame_id = "base_link"
        tcp_msg.pose.position.x = float(tcp_matrix[0, 3])
        tcp_msg.pose.position.y = float(tcp_matrix[1, 3])
        tcp_msg.pose.position.z = float(tcp_matrix[2, 3])
        tcp_msg.pose.orientation.x = float(quat[0])
        tcp_msg.pose.orientation.y = float(quat[1])
        tcp_msg.pose.orientation.z = float(quat[2])
        tcp_msg.pose.orientation.w = float(quat[3])
        self.pub_sim_tcp.publish(tcp_msg)

    def _output_positions(self, q: np.ndarray) -> List[float]:
        if len(self.output_joint_names) > len(q):
            raise ValueError(
                f"output_joint_names has {len(self.output_joint_names)} entries, "
                f"but IK produced only {len(q)} joint values."
            )
        return q[: len(self.output_joint_names)].tolist()

    def _solve_and_publish(self, target_pose: np.ndarray, stamp) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        feedback_error = self._fresh_feedback_error(now)
        if feedback_error is not None:
            self._latch_ik_fault(feedback_error)
            return

        try:
            # This validates finiteness and rigid-transform structure before CasADi.
            pose_residual(target_pose, target_pose)
            sol_q = self.ik.solve(target_pose, self.feedback_q)
            if sol_q.shape != (self.ik.nq,) or not np.isfinite(sol_q).all():
                raise ValueError("solver returned a non-finite or malformed result")

            lower = np.asarray(
                self.ik.reduced_robot.model.lowerPositionLimit,
                dtype=np.float64,
            )
            upper = np.asarray(
                self.ik.reduced_robot.model.upperPositionLimit,
                dtype=np.float64,
            )
            if np.any(sol_q < lower - 1e-6) or np.any(sol_q > upper + 1e-6):
                raise ValueError("solver result exceeds URDF joint limits")

            joint_delta = np.abs(sol_q - self.feedback_q)
            if np.any(joint_delta > self.max_ik_joint_delta_rad):
                self.get_logger().warning(
                    f"IK admission snapshot: target_stamp={stamp.sec}.{stamp.nanosec:09d}, "
                    f"feedback_stamp={self.feedback_source_timestamp}, "
                    f"xyz_m={target_pose[:3, 3].tolist()}, "
                    f"quat_xyzw={Rotation.from_matrix(target_pose[:3, :3]).as_quat().tolist()}, "
                    f"measured_rad={self.feedback_q.tolist()}, solved_rad={sol_q.tolist()}",
                    throttle_duration_sec=2.0,
                )
                raise ValueError(
                    "solver branch jump exceeds admission limit: "
                    f"delta={joint_delta.tolist()}, "
                    f"limit={self.max_ik_joint_delta_rad:.3f} rad"
                )

            achieved_pose = self.ik.end_effector_pose(sol_q)
            position_error, rotation_error = pose_residual(
                target_pose,
                achieved_pose,
            )
            if (
                position_error > self.max_position_residual_m
                or rotation_error > self.max_rotation_residual_rad
            ):
                raise ValueError(
                    "solver pose residual exceeds limit: "
                    f"position={position_error:.6f} m, "
                    f"rotation={rotation_error:.6f} rad"
                )

            collision = False
            if self.enable_collision_check:
                collision = self.ik.check_self_collision(sol_q)
                if collision:
                    raise ValueError("solver path endpoint is in self-collision")

            # Publish readiness before the correlated command. The mux remains
            # closed until this success belongs to the current RG hold.
            self._publish_ik_valid(True)
            joint_msg = JointState()
            joint_msg.header.stamp = stamp
            joint_msg.name = self.output_joint_names
            joint_msg.position = self._output_positions(sol_q)
            self.pub_joint.publish(joint_msg)

            if self.simulation_feedback:
                self._simulated_q = sol_q
                self._publish_simulation_feedback(stamp)

            if self.enable_collision_check:
                col_msg = Bool()
                col_msg.data = collision
                self.pub_collision.publish(col_msg)
        except Exception as e:
            self.get_logger().warning(f"IK solve failed: {e}")
            self._latch_ik_fault(str(e))


def main(args=None):
    rclpy.init(args=args)
    node = ArmIKPoseNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
