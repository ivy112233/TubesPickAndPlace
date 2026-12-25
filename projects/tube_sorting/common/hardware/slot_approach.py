"""Physical IO for slot approach; exits never request emergency stop or disable."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
import time

import numpy as np

from tube_sorting.common.calibration.camera.handeye import validate_calibration
from tube_sorting.common.calibration.camera.marker import detect_marker, rack_marker
from tube_sorting.common.calibration.camera.transforms import from_pose, pose_distance, transform_points
from tube_sorting.common.vision.observation.capture import color_intrinsics
from tube_sorting.common.motion.service import Transport
from ..workflow.slot_approach_common import camera_contract
from ..workflow.types import finite_vector
from .handeye_capture import acquire_pair, acquire_settled_pair, write_sample


_session_wrist = ContextVar("session_wrist", default=None)


@contextmanager
def shared_wrist(config, camera, lease, check):
    """Borrow one live, leased D435 across the stages of a recorded cycle."""
    if lease.stream.closed or camera.serial != config["camera"]["serial"]:
        raise ValueError("Invalid wrist camera session")
    token = _session_wrist.set((config["camera"], camera, lease, check))
    try:
        yield
    finally:
        _session_wrist.reset(token)


def hold_current_joints(robot, *, timeout_s=.25):
    """Replace a pending target only with fresh healthy feedback; keep torque on."""
    first = robot.get_joint_angles()
    if first is None:
        return {"requested": False, "reason": "joint feedback unavailable"}
    first_stamp = float(first.timestamp)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        joint = robot.get_joint_angles()
        status = robot.get_arm_status()
        enabled = robot.get_joints_enable_status_list()
        if (status is None or status.msg.arm_status != 0 or status.msg.err_code != 0
                or not enabled or len(enabled) != 6 or not all(enabled)):
            return {"requested": False, "reason": "arm fault or joints not enabled"}
        now = time.time()
        if joint is not None:
            stamp = float(joint.timestamp)
            if stamp < first_stamp:
                return {"requested": False, "reason": "joint timestamps regressed"}
            if (stamp > first_stamp and -.02 <= now - stamp <= .25
                    and -.02 <= now - float(status.timestamp) <= .25):
                q = finite_vector(joint.msg, 6, "hold joints")
                robot.move_j(q.tolist())
                return {"requested": True, "joint_rad": q.tolist(),
                        "meaning": "current-joint hold command sent; no disable/reset"}
        time.sleep(.01)
    return {"requested": False, "reason": "no fresh advancing feedback for hold"}


class SlotApproachDevices:
    """One CAN connection and one serial-bound D435 owner for the complete run."""

    def __init__(self, config, settings, *, on_frame=None, on_status=None, cancel_event=None,
                 confirmation_event=None, camera_factory=None):
        self.config, self.settings = config, settings
        self.arm = self.camera = self.lease = None
        self.guard = None
        self.on_frame, self.on_status = on_frame, on_status
        self.cancel_event = cancel_event
        self.confirmation_event = confirmation_event
        self.camera_factory = camera_factory
        self.borrowed_wrist = False

    def wait_for_enter(self, *, check):
        """Wait at observation with feedback/cancellation checks still active."""
        from tube_sorting.visual_servo.interface.operator_confirmation import wait_for_enter
        return wait_for_enter(check, event=self.confirmation_event, notify=self.on_status)

    def open(self, calibration):
        from .ownership import DeviceLease
        from .piper import PiperAdapter
        from .realsense_driver import WristCamera

        config, settings = self.config, self.settings
        if (config["arm"]["model"], config["arm"]["firmware"]) != ("piper_x", "v189"):
            raise ValueError("Slot approach requires Piper X / v189")
        session = _session_wrist.get()
        if session is None:
            self.lease = DeviceLease(config)
            keys = ("serial", "width", "height", "fps", "warmup_frames", "start_attempts",
                    "frame_timeout_ms", "start_retry_delay_s", "auto_exposure", "exposure", "gain")
            factory = self.camera_factory or WristCamera
            self.camera = factory(**{k: config["camera"][k] for k in keys if k in config["camera"]},
                                  expected_model="D435", role="wrist", with_depth=False)
            self.camera.start()
        else:
            profile, camera, lease, check = session
            if lease.stream.closed or profile != config["camera"] or self.camera_factory is not None:
                raise ValueError("Recorded wrist camera does not match this stage")
            self.camera = camera
            self.borrowed_wrist = True
            check()
        if self.camera_factory is not None and self.on_frame is not None:
            # Experimental continuous sinks must also cover calibration/startup,
            # before any arm connection, rather than pause between capture calls.
            from .live_camera import LiveCamera
            self.camera = LiveCamera(self.camera, self.on_frame)
        # Check physical camera identity/intrinsics before enabling or moving the arm.
        frame = self.camera.capture()
        camera = color_intrinsics(self.camera, frame, config["camera"])
        validate_calibration(calibration, camera_contract(config, camera), require_same_target=False)
        if self.on_frame is not None:
            from .live_camera import LiveCamera
            if not isinstance(self.camera, LiveCamera):
                self.camera = LiveCamera(self.camera, self.on_frame)
        if self.cancel_event is not None and self.cancel_event.is_set():
            from ..workflow.errors import ExecutionCancelled
            raise ExecutionCancelled("Operator stopped before arm startup")
        self.arm = PiperAdapter(config) if self.cancel_event is None else PiperAdapter(config, cancel=self.cancel_event)
        if getattr(self.arm.driver, "can_transport", None):
            settings["can_transport"] = self.arm.driver.can_transport
        self.arm.driver.connect()
        if session is not None:
            self.arm.driver._recording_check = check
        self.arm.driver.prepare_gripper(speed_percent=settings["speed_percent"],
                                        payload_level=config["arm"]["payload"],
                                        reset_controller=False)
        # prepare_gripper leaves SDK TCP offset at zero. All SDK targets and
        # kinematic plans therefore remain flange poses; the 113 mm physical
        # TCP is computed separately and never applied a second time by SDK.

    def monitor(self):
        from .placement_feedback import PlacementFeedbackGuard
        self.guard = PlacementFeedbackGuard(self.arm.driver, timeout_s=self.settings["run_timeout_s"])
        return self.guard

    def move_to_observation(self):
        if "observation_gripper_width_m" in self.settings:
            width = self.settings["observation_gripper_width_m"]
            if self.on_status is not None:
                self.on_status(phase="close gripper before observation", gripper_width_mm=width * 1000)
            self.arm.move_gripper(width, self.settings["gripper_force_n"],
                                  tolerance_m=self.settings["gripper_tolerance_m"])
        self.arm.move_joint(self.config["survey_seed"]["joint_rad"], self.settings["speed_percent"])

    def capture(self, output):
        image, feedback, transform, quality = acquire_pair(self.arm.driver.robot, self.camera)
        camera = color_intrinsics(self.camera, image, self.config["camera"])
        if "center_marker_roi" in self.settings:
            from tube_sorting.common.vision.observation.target_projection import save_current_pair
            return save_current_pair(self.config, output, image, feedback, transform, quality, camera)
        geometry = json.loads(self.config.path(self.config["observation"]["rack_geometry_path"]).read_text())
        if self.settings.get("rack_pose") is not None:
            from tube_sorting.common.calibration.camera.rack_pose import detect_rack_pose
            criteria = self.settings["rack_pose"]
            try:
                observation = detect_rack_pose(image.color, camera, geometry, criteria["required_ids"],
                                               max_reprojection_px=criteria["max_reprojection_px"])
            except ValueError:
                from tube_sorting.common.vision.observation.target_projection import save_current_pair
                save_current_pair(self.config, output, image, feedback, transform, quality, camera)
                raise
        else:
            target, _ = rack_marker(geometry["racks"]["1"])
            observation = detect_marker(image.color, camera, target)
        return write_sample(self.config, output, image, feedback, transform, quality, camera, observation)

    def snapshot(self):
        return self.arm.snapshot()

    def approach(self, plan):
        settings = self.settings
        delayed_open = "observation_gripper_width_m" in settings
        if not delayed_open:
            # Preserve the independent manual teaching profile's old behavior.
            self.arm.move_gripper(settings["gripper_width_m"], settings["gripper_force_n"],
                                  tolerance_m=settings["gripper_tolerance_m"])
        transport = Transport(self.arm, self.config)
        for segment in plan["segments"]:
            # The entire path has already passed IK/limit/continuity checks.
            transport.execute_prepared(segment, settings.get("coarse_speed_percent", settings["speed_percent"]),
                                       timeout_s=self.config["arm"]["joint_timeout_s"])
        if delayed_open:
            if self.on_status is not None:
                self.on_status(phase="open gripper before close-view detection",
                               gripper_width_mm=settings["gripper_width_m"] * 1000)
            self.arm.move_gripper(settings["gripper_width_m"], settings["gripper_force_n"],
                                  tolerance_m=settings["gripper_tolerance_m"])

    def _capture_settled_pair(self):
        return acquire_settled_pair(
            self.arm.driver.robot, self.camera,
            timeout_s=self.settings.get("servo", {}).get("capture_timeout_s", 10.),
            check=self.arm.driver._check_cancelled)

    def verify_arrival(self, target):
        """Wait for a stationary window, then verify flange/TCP pose and jaw width."""
        _, _, measured, quality = self._capture_settled_pair()
        expected = from_pose(target["target_flange_pose_m_rad"])
        tcp = transform_points(measured, self.settings["tcp_offset_flange_m"])
        xy_error = float(np.linalg.norm(tcp[:2] - np.asarray(target["target_tcp_pose_m_rad"])[:2]))
        z_error = float(abs(measured[2, 3] - expected[2, 3]))
        _, angle_error = pose_distance(measured, expected)
        gripper = self.arm.driver.gripper.get_gripper_status()
        if (gripper is None or not -.02 <= time.time() - float(gripper.timestamp) <= .25
                or not gripper.msg.foc_status.driver_enable_status):
            raise ValueError("No fresh enabled gripper feedback at final arrival")
        width = float(gripper.msg.value)
        width_error = abs(width - self.settings["gripper_width_m"])
        arm_settings = self.config["arm"]
        if (not np.isfinite([xy_error, z_error, angle_error, width]).all()
                or xy_error > arm_settings["motion_position_tolerance_m"]
                or z_error > arm_settings["motion_position_tolerance_m"]
                or angle_error > arm_settings["motion_orientation_tolerance_rad"]
                or width_error > self.settings["gripper_tolerance_m"]):
            raise ValueError(f"Arrival mismatch: TCP XY={xy_error:.6f} m, flange Z={z_error:.6f} m, "
                             f"orientation={angle_error:.6f} rad, width={width:.6f} m")
        return {"T_base_flange": measured.tolist(), "tcp_base_xyz_m": tcp.tolist(),
                "gripper_width_m": width, "tcp_xy_error_m": xy_error,
                "flange_z_error_m": z_error, "orientation_error_rad": angle_error,
                "stationary_pair": quality}

    def hold(self):
        if self.arm is None or not self.arm.driver.connected:
            return {"requested": False, "reason": "no connected arm"}
        return hold_current_joints(self.arm.driver.robot)

    def mark_target(self, prior, output):
        """Reuse the owned camera/CAN for a stationary target overlay, without motion."""
        from tube_sorting.common.vision.observation.target_projection import project_target, save_current_pair

        image, feedback, measured, quality = self._capture_settled_pair()
        camera = color_intrinsics(self.camera, image, self.config["camera"])
        frame = save_current_pair(self.config, output / "current", image, feedback,
                                  measured, quality, camera)
        return project_target(prior, frame, output / "projection")

    def close(self):
        """Attempt every resource release even when another release fails."""
        def close_monitor():
            # Also handles Ctrl+C during the guard's __enter__, before Python
            # can arrange its normal context-manager __exit__.
            self.guard.stop_event.set()
            if self.guard.thread is not None:
                self.guard.thread.join(timeout=1.)
                if self.guard.thread.is_alive():
                    raise RuntimeError("Feedback monitor did not finish")
            self.arm.driver._placement_guard = None

        def disconnect_arm():
            # SDK disconnect is idempotent and releases communication only.
            # Call it even when connect failed before driver.connected became True.
            self.arm.driver.robot.disconnect()
            self.arm.driver.connected = False

        errors = []
        for name, resource, release in (
            ("feedback_monitor", self.guard, close_monitor),
            ("camera", None if self.borrowed_wrist else self.camera, lambda: self.camera.stop()),
            ("arm_connection", self.arm, disconnect_arm),
            ("device_lease", self.lease, lambda: self.lease.close()),
        ):
            if resource is not None:
                try:
                    release()
                except (Exception, KeyboardInterrupt) as error:
                    errors.append({"resource": name, "error": str(error)})
        return errors
