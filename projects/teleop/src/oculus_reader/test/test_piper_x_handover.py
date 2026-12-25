"""Replay the measured right-side P5 handover without a robot or ROS graph."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

try:
    from arm_ik_pose_node import ArmIK, ArmIKPoseNode, pose_residual
except ModuleNotFoundError as exc:
    if exc.name not in ("pinocchio", "casadi", "pinocchio.casadi"):
        raise
    ArmIK = None

from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Time


@unittest.skipIf(ArmIK is None, "Run this solver regression in the Quest vt environment")
class PiperXHandoverTest(unittest.TestCase):
    def test_scaled_wrist_steps_remain_continuous_across_half_turn(self):
        from pub_delta_pose import scaled_relative_rotation

        start = Rotation.from_euler("xyz", [0.3, 0.4, -0.8]).as_matrix()
        for gain in (0.75, 1.0):
            previous = start
            accumulated = np.eye(3)
            for angle in range(0, 201, 5):
                current = start @ Rotation.from_euler("y", angle, degrees=True).as_matrix()
                accumulated = scaled_relative_rotation(start, previous, current, accumulated, gain)
                expected = Rotation.from_euler("y", gain * angle, degrees=True).as_matrix()
                np.testing.assert_allclose(accumulated, expected, atol=1e-12)
                previous = current

    def test_stationary_p5_and_small_motion_before_a_rejected_target(self):
        package = Path(get_package_share_directory("oculus_reader"))
        description = Path(get_package_share_directory("agx_arm_description"))
        config = yaml.safe_load((package / "config/arm_ik_pose_node.piper_x.yaml").read_text())
        params = config["arm_ik_pose_node"]["ros__parameters"]
        names = ("locked_joints", "ee_parent_joint", "ee_frame_name", "tool_pre_rot_rpy",
                 "tool_translation_xyz", "collision_pairs_flat", "w_pos", "w_ori", "w_reg",
                 "w_smooth", "ipopt_max_iter", "ipopt_tol", "enable_visualization",
                 "viewer_open_browser", "viewer_model_name", "viewer_target_frame_name",
                 "viewer_axis_length", "viewer_axis_width")
        ik = ArmIK(str(description / params["urdf_relative_path"]), [str(description.parent)],
                   **{k: params[k] for k in names})
        q = np.array([-0.055518924, 1.672409396, -0.769253868, -0.814824415,
                      -0.053616515, -1.571250112])
        target = np.eye(4)
        target[:3, 3] = [0.511837756, -0.019448382, 0.216313]
        target[:3, :3] = Rotation.from_quat(
            [0.7071064554, -0.0006787737, 0.7071064554, 0.0006787737]).as_matrix()

        node = Mock(spec=ArmIKPoseNode)
        node.ik = ik
        node.feedback_source_timestamp = 1.0
        node.feedback_q = q
        node.get_clock.return_value.now.return_value.nanoseconds = 1_000_000_000
        node._fresh_feedback_error.return_value = None
        node.output_joint_names = params["output_joint_names"]
        node._output_positions.side_effect = lambda angles: angles.tolist()
        node.max_position_residual_m, node.max_rotation_residual_rad = 0.015, 0.15
        node.max_ik_joint_delta_rad = 0.15
        node.simulation_feedback = node.enable_collision_check = False
        node.pub_joint = Mock()
        stamp = Time(sec=1)
        # Two targets may be dequeued before the next joint feedback sample.
        for dy in (0.0, 0.0, 0.002, -0.002):
            requested = target.copy()
            requested[1, 3] += dy
            node.pub_joint.publish.reset_mock()
            ArmIKPoseNode._solve_and_publish(node, requested, stamp)
            node.pub_joint.publish.assert_called_once()
            node._latch_ik_fault.assert_not_called()
            actual_q = node.pub_joint.publish.call_args.args[0].position
            pos, angle = pose_residual(requested, ik.end_effector_pose(actual_q))
            self.assertLess(pos, 0.001)
            self.assertLess(angle, 0.005)
            self.assertLess(np.max(np.abs(np.array(actual_q) - q)), 0.02)

        target[0, 3] += 0.5
        node.pub_joint.publish.reset_mock()
        ArmIKPoseNode._solve_and_publish(node, target, stamp)
        node._latch_ik_fault.assert_called_once()
        node.pub_joint.publish.assert_not_called()


if __name__ == "__main__":
    unittest.main()
