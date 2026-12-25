"""Owned D435/CAN IO with a vision watchdog active during grasp approach."""

import time

import numpy as np

from .live_camera import LiveCamera
from .placement_feedback import PlacementFeedbackGuard
from .slot_approach import SlotApproachDevices
from .tracking_feedback import TrackingFeedback
from tube_sorting.common.kinematics.kinematics import rotation_error_rad
from tube_sorting.common.motion.service import Transport
from ..workflow.types import Frame

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


class GraspFeedbackGuard(PlacementFeedbackGuard):
    def __init__(self, devices):
        self.devices = devices
        super().__init__(devices.arm.driver, timeout_s=devices.settings["run_timeout_s"])

    def poll(self):
        ready = super().poll()
        if getattr(self.devices, "tracking_feedback_enabled", False):
            self.devices.tracking_feedback.record(self.hardware)
        check = self.devices.vision_check
        if check is not None:
            check()
        return ready


class GraspDevices(SlotApproachDevices):
    """Share survey behavior; continuously drain RGB even without a GUI."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vision_check = None
        self.frame_number = 0
        self.jaw_switch = None
        self.tracking_feedback = TrackingFeedback()
        self.tracking_feedback_enabled = False

    def tracking_pair(self, frame):
        return self.tracking_feedback.pair(frame.captured_at)

    def return_to_tracking_anchor(self, anchor, options):
        """Return once to saved actual joints, then verify the held flange pose."""
        from ..workflow.errors import TaskError
        self.arm.driver._check_cancelled()
        measured = self.snapshot()
        target = np.asarray(anchor["joint_rad"], dtype=float)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise TaskError("motion", "tracking_return_invalid", "Saved return joints are invalid")
        distance = float(np.max(np.abs(target-measured.joint_rad)))
        if distance > options["return_maximum_travel_rad"]:
            raise TaskError("motion", "tracking_return_travel", "Direct return exceeds joint travel budget")
        limits = np.asarray(self.config["arm"]["joint_limits_rad"])
        if np.any(target < limits[:, 0]) or np.any(target > limits[:, 1]):
            raise TaskError("motion", "tracking_return_joint_limit", "Return target exceeds joint limits")
        deadline = time.monotonic()+options["return_timeout_s"]
        self.arm.driver.robot.set_speed_percent(options["return_speed_percent"])
        logger.debug("[tracking-jaws] direct MoveJ to saved clear-frame joints; "
                     "speed=%s%%; max_delta=%.4frad", options["return_speed_percent"], distance)
        self.arm.driver.move_to_joint_target(
            target, min(.002, self.config["arm"]["joint_tolerance_rad"]),
            options["return_timeout_s"], label="tracking return")
        self.arm.driver.wait_for_tcp_still(timeout_s=min(2., max(.01, deadline-time.monotonic())),
                                           stable_duration_s=.3)
        actual = self.verify_pose(anchor["tcp_pose"], self.jaw_switch.width)
        if np.max(np.abs(actual.joint_rad-anchor["joint_rad"])) > .003:
            raise TaskError("motion", "tracking_return_joint_error", "Clear-frame joint pose was not reached")
        return {"return_method": "single_movej_saved_actual_joints",
                "waypoints": 1, "joint_targets_rad": [target], "maximum_joint_delta_rad": distance,
                "actual_joint_rad": actual.joint_rad,
                "actual_tcp_pose": actual.tcp_pose, "anchor_feedback": anchor}

    def _resume_joint(self, target, speed):
        logger.debug("[tracking-motion] resume high target; MoveJ speed=%s%%", speed)
        self.arm.driver.robot.set_speed_percent(speed)
        self.arm.driver.robot.move_j(list(target))

    def _resume_tcp(self, target, speed):
        logger.debug("[tracking-motion] resume coarse target; MoveJ speed=%s%%; flange_z=%.3fm",
                     speed, target[2])
        self.arm.driver.robot.set_speed_percent(speed)
        self.arm.driver.command_tcp_target_nowait(target, linear=False)

    def open(self, calibration):
        super().open(calibration)
        if not isinstance(self.camera, LiveCamera):
            self.camera = LiveCamera(self.camera, lambda frame: None)

    def monitor(self):
        self.guard = GraspFeedbackGuard(self)
        return self.guard

    def next_frame(self):
        self.arm.driver._check_cancelled()
        sample = self.camera.capture()
        self.frame_number += 1
        if not -.02 <= time.monotonic() - sample.timestamp <= .25:
            raise RuntimeError("Stale wrist frame")
        return Frame("wrist", str(self.config["camera"]["serial"]), self.frame_number,
                     sample.timestamp, sample.color,
                     getattr(sample, "source_timestamp_ms", None))

    def approach(self, plan):
        """MoveJ high, open jaws, then send one MoveJ to the servo height."""
        if plan.get("kind") != "grasp_eaik_movej_high_then_movej_down":
            raise ValueError("Expected an analytical MoveJ grasp approach plan")
        self.check()
        current = self.snapshot()
        if np.max(np.abs(current.joint_rad - np.asarray(plan["start_joint_rad"]))) > self.config["arm"]["joint_tolerance_rad"]:
            raise RuntimeError("Arm moved after grasp approach planning")
        travel_width = self.settings.get("tracking_preopen_width_m", self.settings["observation_gripper_width_m"])
        control = getattr(self, "jaw_switch", None)
        if control is not None:
            travel_width = control.width
        self.verify_pose(current.tcp_pose, travel_width)
        self._approach_stage("tracked_movej_to_grasp_high")
        logger.debug("[tracking-motion] high approach; MoveJ speed=%s%%; flange_z=%.3fm",
                     self.settings["grasp"]["high_speed_percent"], plan["high_flange_pose_m_rad"][2])
        high = plan["high_joint_target_rad"]
        progress = {} if control is None else {"progress_callback": lambda: control.service(
            resume=lambda: self._resume_joint(high, self.settings["grasp"]["high_speed_percent"]))}
        self.arm.move_joint(high, self.settings["grasp"]["high_speed_percent"], **progress)
        self.verify_pose(plan["high_flange_pose_m_rad"], travel_width if control is None else control.width)
        self.check()
        if "tracking_preopen_width_m" not in self.settings:
            self._approach_stage("open_gripper_at_grasp_high")
            self.arm.move_gripper(self.settings["gripper_width_m"], self.settings["gripper_force_n"],
                                  tolerance_m=self.settings["gripper_tolerance_m"])
        else:
            self._approach_stage("keep_preopened_gripper_width")
        self.verify_pose(plan["high_flange_pose_m_rad"], self.settings["gripper_width_m"] if control is None else control.width)
        self._approach_stage("tracked_movej_to_servo_height")
        transport = Transport(self.arm, self.config) if control is None else None
        for segment in plan["segments"]:
            self.check()
            logger.debug("[tracking-motion] final coarse approach; MoveJ speed=%s%%; flange_z=%.3fm",
                         self.settings["grasp"]["approach_speed_percent"], segment["tcp_path"][-1][2])
            if control is None:
                transport.execute_prepared(segment, self.settings["grasp"]["approach_speed_percent"],
                                           timeout_s=self.config["arm"]["joint_timeout_s"])
            else:
                target = segment["tcp_path"][-1]
                self.arm.move_tcp(target, self.settings["grasp"]["approach_speed_percent"], linear=False,
                                  timeout_s=self.config["arm"]["joint_timeout_s"],
                                  progress_callback=lambda: control.service(resume=lambda:
                                      self._resume_tcp(target, self.settings["grasp"]["approach_speed_percent"])))

    def _approach_stage(self, name):
        logger.debug(f"[grasp-approach] {name}")
        if self.on_status is not None:
            self.on_status(phase=name)

    def capture_projection_pair(self, output):
        """Read actual settled flange/RGB after arrival; no marker detection."""
        from .handeye_capture import acquire_settled_pair
        from tube_sorting.common.vision.observation.capture import color_intrinsics
        from tube_sorting.common.vision.observation.target_projection import save_current_pair
        image, feedback, transform, quality = acquire_settled_pair(
            self.arm.driver.robot, self.camera,
            timeout_s=self.settings["servo"]["capture_timeout_s"], check=self.check)
        camera = color_intrinsics(self.camera, image, self.config["camera"])
        return save_current_pair(self.config, output, image, feedback, transform, quality, camera)

    def check(self):
        self.arm.driver._check_cancelled()
        if getattr(self, "jaw_switch", None) is not None:
            self.jaw_switch.service()

    def check_tracking_cancelled(self):
        """Vision/waits must never service CAN operations under the stream lock."""
        self.arm.driver._check_cancelled()

    def pick_feedback(self) -> dict:
        """Read cached CAN messages once, without waiting inside a MoveL callback."""
        from .piper_driver import _feedback_stamp, _message_values

        driver = self.arm.driver
        tcp = driver.robot.get_tcp_pose()
        grip = driver.gripper.get_gripper_status()
        wall = time.time()
        stamps = [_feedback_stamp(msg) for msg in (tcp, grip)]
        if any(t is None or not -.02 <= wall - t <= .25 for t in stamps):
            raise RuntimeError("Stale or missing pick feedback")
        if "grip_min_width_m" in self.settings:
            from .piper import check_gripper_status
            check_gripper_status(grip.msg)
        width = float(grip.msg.value)
        if not grip.msg.foc_status.driver_enable_status or not np.isfinite(width):
            raise RuntimeError("Invalid or disabled gripper during pick")
        force = getattr(grip.msg, "force", None)
        return {"captured_at": time.monotonic(), "tcp_source_s": stamps[0], "gripper_source_s": stamps[1],
                "flange_pose": _message_values(tcp, "TCP").tolist(), "width_m": width,
                "force_n": float(force) if force is not None and np.isfinite(force) else None}

    def verify_pose(self, expected, width=None):
        """Verify actual flange Z/XY/RPY and fresh gripper feedback, no extra RGB owner."""
        self.check()
        measured = self.snapshot()
        a = self.config["arm"]
        if (np.linalg.norm(measured.tcp_pose[:3] - np.asarray(expected)[:3])
                > a["motion_position_tolerance_m"]
                or rotation_error_rad(measured.tcp_pose[3:], np.asarray(expected)[3:])
                > a["motion_orientation_tolerance_rad"]):
            raise RuntimeError("Grasp flange pose verification failed")
        grip = self.arm.driver.gripper.get_gripper_status()
        if (grip is None or not -.02 <= time.time() - float(grip.timestamp) <= .25
                or not grip.msg.foc_status.driver_enable_status
                or not np.isfinite(float(grip.msg.value))):
            raise RuntimeError("Gripper feedback is stale or disabled")
        if width is not None and abs(float(grip.msg.value) - width) > self.settings["gripper_tolerance_m"]:
            raise RuntimeError("Grasp jaw width verification failed")
        return measured

    def verify(self, goal, width):
        """Adapter for the shared insertion and XY correction executors."""
        return self.verify_pose(goal, width)
