"""Read-only recovery proof before allowing a new complete pre-grasp attempt."""

import time

import numpy as np

from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.kinematics.kinematics import rotation_error_rad
from tube_sorting.common.kinematics.model import PiperModel


def verify_retry_checkpoint(config, devices, report, output):
    result = {"succeeded": False, "retry_eligible": False, "motion_commands_sent": False}
    try:
        if (report.get("failure", {}).get("category") != "recognition"
                or not report.get("failure_hold", {}).get("requested")
                or any(report.get(k) for k in ("grasp_command_started", "grasp_executed", "release_command_started"))):
            result["reason"] = "Not a held, pre-grasp recognition failure"
            return result
        devices.arm.driver.wait_for_tcp_still(timeout_s=2., stable_duration_s=.2)
        actual = devices.snapshot()
        now = time.time()
        if any(not -.02 <= now - actual.source_stamps.get(k, float("-inf")) <= .25
               for k in ("joint", "tcp", "gripper")):
            raise ValueError("Recovery feedback is not fresh")
        limits = np.asarray(config["arm"]["joint_limits_rad"])
        q = np.asarray(actual.joint_rad)
        if not np.isfinite(q).all() or np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            raise ValueError("Recovery joints are outside configured limits")
        predicted = PiperModel(config).fk(q)
        if (np.linalg.norm(predicted[:3] - actual.tcp_pose[:3]) > .005
                or rotation_error_rad(predicted[3:], actual.tcp_pose[3:]) > .03):
            raise ValueError("Recovery joint FK disagrees with actual TCP")
        result.update(succeeded=True, retry_eligible=True, actual_feedback=actual,
                      reason="Held, fresh, stationary and joint/TCP-consistent; no grasp started")
    except Exception as error:
        result["reason"] = str(error)
    finally:
        atomic_json(output / "retry_checkpoint.json", result)
    return result
