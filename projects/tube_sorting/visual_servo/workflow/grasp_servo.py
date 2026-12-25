"""Stationary rim measurements and bounded nonblocking grasp XY commands."""

import time

import numpy as np

from tube_sorting.common.kinematics.kinematics import rotation_error_rad
from tube_sorting.common.kinematics.eaik_servo import EaikServoIK
from tube_sorting.common.workflow.errors import TaskError
from tube_sorting.common.workflow.types import finite_vector

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)

# Use the existing post-planning stillness tolerances for the two startup snapshots.
STILL_POSITION_M = .00015
STILL_ROTATION_RAD = .002


def central_near_step(delta: np.ndarray, first: dict, row: dict, options: dict) -> np.ndarray:
    """Use observed flange travel per pixel within one jaw stage, retaining PD direction."""
    if (not row.get("near_target") or not row.get("response", {}).get("responded")
            or row.get("step_boost_reset") == "crossed_target" or row["response_scale"] != 1.):
        return delta
    # Only estimate from a resolved approach, not successive subpixel changes.
    change = first["error_px"] - row["error_px"]
    if np.linalg.norm(change) < options["near_target_px"] or first["error_px"] @ row["error_px"] <= 0:
        return delta
    travel = row["actual_flange_pose"][:2] - first["actual_flange_pose"][:2]
    mapped = np.asarray(options["pixel_to_base_axes"]) @ change
    metres_per_pixel = float(travel @ mapped / (mapped @ mapped))
    if not options["kp_m_per_px"] < metres_per_pixel <= options["kp_m_per_px"] * options["near_target_max_scale"]:
        return delta
    length = float(np.linalg.norm(delta))
    size = min(row["norm_px"] * metres_per_pixel, options["near_target_max_step_m"],
               length * options["near_target_max_scale"])
    if size > length > 0:
        row.update(measured_m_per_px=metres_per_pixel, nominal_step_m=length)
        return delta * (size / length)
    return delta


class GraspServoMotion:
    """Keep the existing camera/TAPIR owner and pair fresh rims to actual feedback."""

    def __init__(self, config, settings, devices, stream, transport, anchor):
        self.config, self.settings, self.devices = config, settings, devices
        self.stream, self.transport = stream, transport
        self.anchor = np.array(anchor, copy=True)
        self.xy_ik = None
        self.prior_feedback_enabled = devices.tracking_feedback_enabled
        devices.tracking_feedback_enabled = True

    def measure(self, *, after, captured_after, timeout_s):
        deadline = time.monotonic() + timeout_s
        driver = self.devices.arm.driver
        # Do not wait for the commanded XY target: partial following is valid.
        driver.wait_for_tcp_still(
            timeout_s=timeout_s,
            stable_duration_s=self.settings["grasp"].get("capture_window_s", .8))
        frame, center = self.stream.get(
            after=after, captured_after=max(captured_after, time.monotonic()),
            wait_s=max(.001, deadline - time.monotonic()))
        paired = self.devices.tracking_pair(frame)
        pose = finite_vector(paired["tcp_pose"], 6, "paired grasp flange")
        # The completed stationary window gates acquisition. Pair the new
        # image to its actual pose without another cross-time pose comparison.
        if time.monotonic() > deadline:
            raise TaskError("servo", "grasp_capture_timeout", "Stationary rim capture budget expired")
        return {"frame": frame, "center": center, "pose": pose, "paired_feedback": paired}

    def send(self, goal, *, maximum_step_m, width):
        goal = finite_vector(goal, 6, "grasp XY target")
        g = self.settings["grasp"]
        before = self.devices.snapshot()
        # The anchor and align()'s fixed Z/RPY may come from adjacent feedback frames.
        bounds = {
            "height_m": (abs(goal[2] - self.anchor[2]), STILL_POSITION_M),
            "rotation_rad": (rotation_error_rad(goal[3:], self.anchor[3:]), STILL_ROTATION_RAD),
            "travel_m": (np.linalg.norm(goal[:2] - self.anchor[:2]), g["maximum_travel_m"]),
            "step_m": (np.linalg.norm(goal[:2] - before.tcp_pose[:2]), maximum_step_m + .00015),
        }
        for name, (actual, limit) in bounds.items():
            if not actual <= limit:
                raise TaskError("servo", "grasp_command_bounds",
                                f"Grasp XY target outside bounds: {name}={actual:.7g}, limit={limit:.7g}",
                                bound=name, actual=float(actual), limit=float(limit),
                                anchor=self.anchor.tolist(), goal=goal.tolist(), before=before.tcp_pose.tolist())
        expected = before.tcp_pose.copy()
        expected[2:] = self.anchor[2:]
        self.devices.verify_pose(expected, width)
        if self.xy_ik is None:
            self.xy_ik = EaikServoIK(self.config, self.devices.arm.fk)
        prepared = self.xy_ik.prepare(before, goal)
        self.devices.check()
        after = self.devices.verify_pose(expected, width)
        if (np.linalg.norm(after.tcp_pose[:3] - before.tcp_pose[:3]) > STILL_POSITION_M
                or rotation_error_rad(after.tcp_pose[3:], before.tcp_pose[3:]) > STILL_ROTATION_RAD):
            raise TaskError("servo", "grasp_moved_after_plan", "Arm moved during grasp XY path checking")
        self.devices.arm.driver.robot.set_speed_percent(g["speed_percent"])
        self.devices.arm.driver.command_joint_target_nowait(prepared["joint_target_rad"])
        logger.debug(f"[grasp-xy] EAIK+MoveJ; ik={prepared['ik_elapsed_s']*1000:.2f}ms")
        return prepared

    def close(self):
        self.devices.tracking_feedback_enabled = self.prior_feedback_enabled
