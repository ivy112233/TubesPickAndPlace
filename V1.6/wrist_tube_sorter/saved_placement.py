"""Approach a saved placement point in small steps without visual correction."""

import numpy as np

from .execution_hooks import current_execution_hooks, emit_stage
from .kinematics import rotation_error_rad
from .placement_feedback import guard_placement_feedback


XY_STEP_M = 0.002
JOINT_STEP_RAD = 0.01


def _six_values(values, label):
    result = np.asarray(values, dtype=float)
    if result.shape != (6,) or not np.isfinite(result).all():
        raise ValueError(f"{label} requires six finite values")
    return result.copy()


@guard_placement_feedback
def move_saved_placement(hardware, joints, saved_pose, arm_config, timeout_s, label):
    """Interpolate absolute targets, preserving live Z/RPY for the XY path.

    Vision is not consulted. XY waypoints require stationarity, while only the
    endpoint uses the normal coarse arrival tolerance. Fresh feedback, faults
    and cancellation remain monitored throughout the placement.
    """
    snapshot = hardware.snapshot()
    origin = _six_values(snapshot.tcp_pose, "current TCP")
    if saved_pose is not None:
        saved_pose = _six_values(saved_pose, "saved TCP")
        delta = saved_pose[:2] - origin[:2]
        goal = origin.copy()
        goal[:2] = saved_pose[:2]
        steps = int(np.ceil(np.linalg.norm(delta) / XY_STEP_M))
        emit_stage(f"保存点位 XY 分步靠近 {label}")
        for index in range(1, steps + 1):
            hooks = current_execution_hooks()
            if hooks is not None:
                hooks.check_cancelled()
            current = _six_values(hardware.snapshot().tcp_pose, "current TCP")
            target = origin.copy()
            target[:2] += delta * (index / steps)
            print(
                "【信息】保存点位 XY %d/%d：当前 [%.3f, %.3f] mm → "
                "目标 [%.3f, %.3f] mm。"
                % (index, steps, *current[:2] * 1000, *target[:2] * 1000),
                flush=True,
            )
            hardware.command_tcp_target_nowait(target, linear=True)
            hardware.wait_for_tcp_still(
                stable_duration_s=0.6,
                translation_span_m=float(arm_config["motion_stable_delta_m"]),
                orientation_span_rad=0.002,
                minimum_wait_s=0.3,
                timeout_s=float(arm_config["motion_timeout_s"]),
            )
    else:
        origin_joints = _six_values(snapshot.joint_rad, "current joints")
        joints = _six_values(joints, "saved joints")
        limits = np.asarray(arm_config["joint_limits_rad"], dtype=float)
        if (
            limits.shape != (6, 2)
            or not np.isfinite(limits).all()
            or np.any(limits[:, 0] > limits[:, 1])
            or np.any(np.minimum(origin_joints, joints) < limits[:, 0])
            or np.any(np.maximum(origin_joints, joints) > limits[:, 1])
        ):
            raise ValueError("saved placement joint path exceeds joint limits")
        delta = joints - origin_joints
        steps = int(np.ceil(np.max(np.abs(delta)) / JOINT_STEP_RAD))
        emit_stage(f"保存点位关节角分步靠近 {label}")
        for index in range(1, steps + 1):
            hooks = current_execution_hooks()
            if hooks is not None:
                hooks.check_cancelled()
            _six_values(hardware.snapshot().joint_rad, "current joints")
            print(f"【信息】保存点位关节角 {index}/{steps}。", flush=True)
            hardware.move_to_joint_target(
                origin_joints + delta * (index / steps),
                min(float(arm_config["joint_tolerance_rad"]), 0.002),
                float(timeout_s),
                label=f"saved placement joints {label} {index}/{steps}",
            )
    actual = _six_values(hardware.snapshot().tcp_pose, "final TCP")
    if saved_pose is not None:
        error_m = float(np.linalg.norm(actual[:3] - goal[:3]))
        angle_error = rotation_error_rad(actual[3:], goal[3:])
        if error_m > float(
            arm_config["motion_position_tolerance_m"]
        ) or angle_error > float(arm_config["motion_orientation_tolerance_rad"]):
            raise RuntimeError(
                "saved placement endpoint outside coarse arrival tolerance: "
                f"position_error_m={error_m:.6f}, orientation_error_rad={angle_error:.6f}"
            )
        print("【信息】保存点位最终位置残差 %.3f mm。" % (error_m * 1000), flush=True)
    print(f"【完成】保存点位 {label} 分步靠近完成，共 {steps} 步。", flush=True)
    return actual
