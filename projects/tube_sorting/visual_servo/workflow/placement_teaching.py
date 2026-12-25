"""Independent target approach and bounded XY teaching; no automatic visual servo."""

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from tube_sorting.common.calibration.camera.handeye import validate_calibration
from tube_sorting.common.calibration.camera.rack_pose import rack_model
from tube_sorting.common.calibration.camera.records import camera_signature, file_reference
from tube_sorting.common.calibration.camera.transforms import from_pose, pose_distance
from tube_sorting.common.recording.paths import output_directory
from tube_sorting.common.recording.storage import atomic_json, json_value
from tube_sorting.common.motion.service import Transport
from tube_sorting.common.workflow.slot_approach_common import camera_contract, perception, plan_approach
from tube_sorting.common.workflow.types import slot_indices
from tube_sorting.common.workflow.errors import ExecutionCancelled

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


def check_center_conditions(center, settings):
    """Reject a center recorded at a different fixed pose or opening before motion."""
    context = center["context"]
    sequence = settings.get("manual_assembly", {})
    enabled = sequence.get("enabled", False)
    z = sequence["capture_flange_z_m"] if enabled else settings["target_flange_z_m"]
    width = sequence["capture_gripper_width_m"] if enabled else settings["gripper_width_m"]
    if enabled:
        values = [z, width, sequence["loading_gripper_width_m"], sequence["capture_timeout_s"]]
        if (not np.isfinite(values).all()
                or not 0 < settings["target_flange_z_m"] - z <= .03
                or not settings["gripper_width_m"] < width <= .07
                or not settings["gripper_width_m"] < sequence["loading_gripper_width_m"] <= .07
                or sequence["capture_timeout_s"] <= 0
                or type(sequence["descent_speed_percent"]) is not int
                or not 1 <= sequence["descent_speed_percent"] <= 10):
            raise ValueError("Invalid manual assembly/capture teaching settings")
    if (abs(context["flange_z_m"] - z) > 1e-6
            or (abs(context["gripper_width_m"] - width) > 1e-6
                and not (enabled and sequence.get("reuse_center_at_changed_width", False)))
            or pose_distance(from_pose([0, 0, 0, *context["flange_rpy_rad"]]),
                             from_pose([0, 0, 0, *settings["target_flange_rpy_rad"]]))[1] > 1e-6):
        raise ValueError("夹爪中心的高度/姿态/开度与最终点选条件不一致，请重新标定或选择匹配版本")


class XYTeaching:
    """Discrete guarded moves at fixed flange Z/RPY; no key queue or Z controls."""

    def __init__(self, config, settings, devices, target, output, *, step_m=.0005,
                 max_offset_m=.030, speed_percent=3):
        if not .0001 <= step_m <= .005 or not step_m <= max_offset_m <= .05:
            raise ValueError("Teaching step must be 0.1..5 mm; offset must be step..50 mm")
        if type(speed_percent) is not int or not 1 <= speed_percent <= 10:
            raise ValueError("Teaching speed must be within 1..10 percent")
        self.config, self.settings, self.devices = config, settings, devices
        self.target, self.output = target, Path(output)
        self.anchor = np.array(target["target_flange_pose_m_rad"], float)
        self.step_m, self.max_offset_m, self.speed_percent = step_m, max_offset_m, speed_percent
        self.events = []

    def set_step_mm(self, value):
        """Change the next discrete step only; never send a motion command."""
        value = float(value)
        if not np.isfinite(value) or not .1 <= value <= 5.:
            raise ValueError("步长必须在 0.1..5 mm 之间")
        step = value / 1000.
        if step > self.max_offset_m:
            raise ValueError("步长不能超过总 XY 范围")
        self.step_m = step

    def checked_snapshot(self):
        self.devices.guard.raise_if_failed()
        self.devices.arm.driver._check_cancelled()
        snapshot = self.devices.snapshot()
        now = time.time()
        if any(not np.isfinite(snapshot.source_stamps.get(k, np.nan))
               or not -.02 <= now - snapshot.source_stamps[k] <= .25
               for k in ("joint", "tcp", "gripper")):
            raise ValueError("Teaching requires fresh joint/TCP/gripper feedback")
        _, angle = pose_distance(from_pose(snapshot.tcp_pose), from_pose(self.anchor))
        errors = {
            "flange_z_m": abs(float(snapshot.tcp_pose[2] - self.anchor[2])),
            "orientation_rad": float(angle),
            "gripper_width_m": abs(float(snapshot.gripper_m - self.settings["gripper_width_m"])),
        }
        # Arrival and manual teaching must use the same acceptance contract.
        # Keep commanding nominal Z/RPY; do not rebase to an inaccurate arrival.
        limits = {
            "flange_z_m": self.config["arm"]["motion_position_tolerance_m"],
            "orientation_rad": self.config["arm"]["motion_orientation_tolerance_rad"],
            "gripper_width_m": self.settings["gripper_tolerance_m"],
        }
        violations = [key for key in errors if errors[key] > limits[key]]
        if violations:
            diagnostic = json_value({
                "actual_flange_pose_m_rad": snapshot.tcp_pose,
                "locked_flange_pose_m_rad": self.anchor,
                "actual_gripper_width_m": snapshot.gripper_m,
                "target_gripper_width_m": self.settings["gripper_width_m"],
                "errors": errors, "limits": limits, "violations": violations,
                "at_utc": datetime.now(timezone.utc).isoformat(),
            })
            atomic_json(self.output / "lock_violation.json", diagnostic)
            details = "; ".join(f"{key}: error={errors[key]:.6f}, limit={limits[key]:.6f}"
                                for key in violations)
            raise ValueError("示教已停止：实际 Z/姿态/夹爪开度偏离锁定值；" + details)
        if np.linalg.norm(snapshot.tcp_pose[:2] - self.anchor[:2]) > self.max_offset_m + .001:
            raise ValueError("Actual XY position exceeds the teaching envelope")
        return snapshot

    def move(self, axis, sign):
        return self._send_step(self.checked_snapshot(), axis, sign, self.step_m)

    def _send_step(self, before, axis, sign, distance_m):
        if axis not in (0, 1) or sign not in (-1, 1):
            raise ValueError("Only single-axis XY steps are allowed")
        goal = self.anchor.copy()
        goal[:2] = before.tcp_pose[:2]
        goal[axis] += sign * distance_m
        if np.linalg.norm(goal[:2] - self.anchor[:2]) > self.max_offset_m + 1e-9:
            return {"moved": False, "reason": "已达到粗接近点周围的 XY 示教范围，不发送运动"}
        transport = Transport(self.devices.arm, self.config)
        # Preflight the entire requested displacement, including any residual.
        transport.ik.path(before.tcp_pose, goal, before.joint_rad,
                          step_m=min(self.step_m, .0005))
        latest = self.checked_snapshot()
        # A late response during IK invalidates a larger, residual-based step.
        # Use the same XY drift allowance as the grasp servo before sending.
        if distance_m > self.step_m and np.linalg.norm(latest.tcp_pose[:2] - before.tcp_pose[:2]) > .00015:
            return {"moved": False, "reason": "预检期间检测到位移，已取消补偿。请停稳后重新微调"}
        self.devices.arm.driver.robot.set_speed_percent(self.speed_percent)
        self.devices.arm.driver.command_tcp_target_nowait(goal, linear=False)
        event = json_value({"axis": axis, "sign": sign, "step_m": self.step_m,
                            "command_distance_m": distance_m,
                            "target_flange_pose": goal,
                            "actual_flange_pose_before_command": before.tcp_pose,
                            "command_sent": True, "arrival_verified": False,
                            "at_utc": datetime.now(timezone.utc).isoformat()})
        self.events.append(event)
        atomic_json(self.output / "xy_steps.json", self.events)
        return {"moved": True, **event}

    def freeze_pair(self):
        """Acquire a stationary paired frame before the operator selects a pixel."""
        from tube_sorting.common.hardware.handeye_capture import acquire_pair
        from tube_sorting.common.vision.observation.capture import color_intrinsics
        from tube_sorting.common.vision.observation.target_projection import save_current_pair
        self.checked_snapshot()
        sample, feedback, measured, quality = acquire_pair(self.devices.arm.driver.robot, self.devices.camera)
        self.checked_snapshot()
        camera = color_intrinsics(self.devices.camera, sample, self.config["camera"])
        path = self.output / "aligned_frames" / f"{time.time_ns()}"
        frame = save_current_pair(self.config, path, sample, feedback, measured, quality, camera)
        return sample, camera, frame


class FeedbackXYTeaching(XYTeaching):
    """Confirm actual motion before accepting another manual XY request."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._stalled_step = None

    def set_step_mm(self, value):
        super().set_step_mm(value)
        self._stalled_step = None

    def move(self, axis: int, sign: int) -> dict:
        """One operator request, one bounded command, then measure actual XY."""
        if axis not in (0, 1) or sign not in (-1, 1):
            raise ValueError("Only single-axis XY steps are allowed")
        before = self.checked_snapshot()
        options = self.jog_options
        # A larger explicitly selected manual step is never increased further.
        limit = max(self.step_m, min(options[self.jog_limit_key], options["maximum_step_m"]))
        distance = self.step_m
        previous, self._stalled_step = self._stalled_step, None
        if previous and (axis, sign) == (previous["axis"], previous["sign"]):
            origin = np.asarray(previous["actual_flange_pose_before_command"])[:2]
            # Discard the residual if feedback caught up after the settling window.
            if np.linalg.norm(before.tcp_pose[:2] - origin) < previous["response_threshold_m"]:
                if previous["command_distance_m"] >= limit - 1e-12:
                    self._stalled_step = previous
                    return {"moved": False, "reason": "同向补偿已达上限，未检测到位移。停止重复发送，请检查机械臂反馈"}
                remaining = sign * (previous["target_flange_pose"][axis] - before.tcp_pose[axis])
                distance = min(limit, self.step_m + max(0., remaining))

        sent = self._send_step(before, axis, sign, distance)
        if not sent["moved"]:
            return sent
        event = self.events[-1]
        threshold = min(self.step_m / 2, max(options["minimum_response_m"],
                                             distance * options["minimum_response_fraction"]))
        # Do not mistake a delayed start for a stall. This waits on new feedback
        # only and never retries a command or runs a queued button press.
        self.devices.arm.driver.wait_for_tcp_still(
            stable_duration_s=options["capture_window_s"], timeout_s=options["capture_timeout_s"],
            response_before_tcp=before.tcp_pose, response_minimum_m=threshold,
            response_timeout_s=options["rollback_response_wait_s"])
        after = self.checked_snapshot()
        delta = after.tcp_pose[:2] - before.tcp_pose[:2]
        progress = float(sign * delta[axis])
        event.update(actual_flange_pose_after_command=after.tcp_pose.tolist(),
                     actual_xy_delta_m=delta.tolist(), response_threshold_m=threshold,
                     responded=progress >= threshold)
        if np.linalg.norm(delta) < threshold:
            self._stalled_step = event
            event["next_same_direction_m"] = (min(limit, self.step_m + distance - progress)
                                               if distance < limit - 1e-12 else None)
        atomic_json(self.output / "xy_steps.json", self.events)
        return {"moved": bool(event["responded"]), **event}


class AssemblyTeaching(XYTeaching):
    """Jog at coarse height, open on O, then descend/freeze on Z for clicking."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings = dict(self.settings)
        self.sequence = self.settings["manual_assembly"]
        self.stage = "xy"
        self.stage_events = []

    def capture_context(self, center):
        return {**center["context"], "flange_z_m": self.sequence["capture_flange_z_m"],
                "flange_rpy_rad": self.settings["target_flange_rpy_rad"],
                "gripper_width_m": self.sequence["capture_gripper_width_m"]}

    def record_stage(self, action, actual):
        self.stage_events.append(json_value({
            "action": action, "stage": self.stage,
            "actual_flange_pose_m_rad": actual.tcp_pose,
            "actual_joint_rad": actual.joint_rad, "gripper_width_m": actual.gripper_m,
            "at_utc": datetime.now(timezone.utc).isoformat()}))
        atomic_json(self.output / "teaching_stages.json", self.stage_events)

    def move(self, axis, sign):
        if self.stage != "xy":
            raise ValueError("XY adjustment is locked after opening; restart teaching to realign")
        return super().move(axis, sign)

    def settled_snapshot(self):
        from tube_sorting.common.hardware.handeye_capture import acquire_settled_pair
        self.checked_snapshot()
        _, _, measured, _ = acquire_settled_pair(
            self.devices.arm.driver.robot, self.devices.camera,
            timeout_s=self.sequence["capture_timeout_s"],
            check=self.devices.arm.driver._check_cancelled)
        actual = self.checked_snapshot()
        shift, angle = pose_distance(measured, from_pose(actual.tcp_pose))
        if shift > .0005 or angle > .01:
            raise ValueError("Arm moved after stationary teaching feedback")
        return actual

    def open_for_capture(self):
        if self.stage != "xy":
            raise ValueError("Open-for-capture is only allowed after XY adjustment")
        before = self.settled_snapshot()
        width = self.sequence["capture_gripper_width_m"]
        self.devices.arm.move_gripper(width, self.settings["gripper_force_n"],
                                     tolerance_m=self.settings["gripper_tolerance_m"])
        self.settings["gripper_width_m"] = width
        actual = self.checked_snapshot()
        shift, angle = pose_distance(from_pose(before.tcp_pose), from_pose(actual.tcp_pose))
        if shift > .0005 or angle > .01:
            raise ValueError("Arm moved while opening; do not descend")
        self.stage = "opened"
        self.record_stage("open_to_capture_width", actual)
        return {"moved": True}

    def descend_and_freeze(self):
        if self.stage != "opened":
            raise ValueError("Press O to open before requesting the capture descent")
        before = self.settled_snapshot()
        goal = self.anchor.copy()
        goal[:2] = before.tcp_pose[:2]
        goal[2] = self.sequence["capture_flange_z_m"]
        if not 0 < before.tcp_pose[2] - goal[2] <= .03:
            raise ValueError("Teaching descent must be downward and at most 30 mm")
        transport = Transport(self.devices.arm, self.config)
        transport.move_linear(goal, self.sequence["descent_speed_percent"], step_m=.0005)
        self.anchor = goal
        self.settings["target_flange_z_m"] = goal[2]
        actual = self.checked_snapshot()
        shift, angle = pose_distance(from_pose(actual.tcp_pose), from_pose(goal))
        if (shift > self.config["arm"]["motion_position_tolerance_m"]
                or angle > self.config["arm"]["motion_orientation_tolerance_rad"]):
            raise ValueError("Teaching descent arrival mismatch")
        self.stage = "capture"
        self.record_stage("descend_to_capture_height", actual)
        return self.freeze_pair()

    def freeze_pair(self):
        from tube_sorting.common.hardware.handeye_capture import acquire_settled_pair
        from tube_sorting.common.vision.observation.capture import color_intrinsics
        from tube_sorting.common.vision.observation.target_projection import save_current_pair
        if self.stage != "capture":
            raise ValueError("Open then descend before clicking a teaching feature")
        self.checked_snapshot()
        sample, feedback, measured, quality = acquire_settled_pair(
            self.devices.arm.driver.robot, self.devices.camera,
            timeout_s=self.sequence["capture_timeout_s"],
            check=self.devices.arm.driver._check_cancelled)
        actual = self.checked_snapshot()
        shift, angle = pose_distance(measured, from_pose(actual.tcp_pose))
        if shift > .0005 or angle > .01:
            raise ValueError("Arm moved after the capture image")
        camera = color_intrinsics(self.devices.camera, sample, self.config["camera"])
        path = self.output / "aligned_frames" / f"{time.time_ns()}"
        frame = save_current_pair(self.config, path, sample, feedback, measured, quality, camera)
        return sample, camera, frame


def run_teaching(config, settings, slot, center, center_path, *, output=None,
                 devices_factory=None, window_factory=None, step_m=.0005, max_offset_m=.030):
    """Own a separate workflow with its own report and manual-teaching lifecycle."""
    slot = slot.upper()
    slot_indices(slot)
    check_center_conditions(center, settings)
    if set(settings.get("rack_pose", {}).get("required_ids", [])) != {4, 3}:
        raise ValueError("Placement teaching strictly requires ArUco IDs 4 and 3")
    # Validate interactive limits before any camera or arm startup.
    if not .0001 <= step_m <= .005 or not step_m <= max_offset_m <= .05:
        raise ValueError("Invalid XY teaching step or envelope")
    output = Path(output or output_directory("runs", "calibration", root=config.root,
                                            label=f"box2_{slot}_placement_teaching")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"kind": "placement_parallax_teaching_run", "slot": slot, "box_id": 2,
              "status": "running", "phase": "preflight", "output": str(output),
              "center_profile": file_reference(center_path), "settings": settings,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "cleanup": []}
    sequence = settings.get("manual_assembly", {})
    if sequence.get("enabled", False):
        transferred = abs(center["context"]["gripper_width_m"] - sequence["capture_gripper_width_m"]) > 1e-6
        report["center_width_transfer_unverified"] = transferred
        if transferred:
            logger.debug(f"[center] 沿用{center['context']['gripper_width_m'] * 1000:g}mm中心到"
                  f"{sequence['capture_gripper_width_m'] * 1000:g}mm点选开度；原中心记录保留，"
                  "对称开合中心不变尚未实物验证")
    devices = window = None
    try:
        atomic_json(output / "run_report.json", report)
        calibration_path = config.path(settings["handeye_path"])
        calibration = json.loads(calibration_path.read_text())
        if calibration.get("accepted") is not True:
            raise ValueError("Hand-eye calibration has not been accepted")
        geometry = json.loads(config.path(config["observation"]["rack_geometry_path"]).read_text())
        rack_model(geometry, [4, 3])
        if devices_factory is None:
            from tube_sorting.common.hardware.slot_approach import SlotApproachDevices
            devices_factory = SlotApproachDevices
        devices = devices_factory(config, settings)
        devices.open(calibration)
        # Verify the manual center against the actual stream before moving.
        from tube_sorting.common.vision.observation.capture import color_intrinsics
        frame = devices.camera.capture()
        camera = color_intrinsics(devices.camera, frame, config["camera"])
        if camera_signature(camera) != center["camera_signature"]:
            raise ValueError("实际 D435 内参与夹爪中心标定不一致")
        validate_calibration(calibration, camera_contract(config, camera), require_same_target=False)
        with devices.monitor():
            report["phase"] = "observation"
            logger.debug("[1/4] 移动到观察位，双码静止配对采图")
            devices.move_to_observation()
            devices.capture(output / "observation")
            report["phase"] = "localize_and_plan"
            logger.debug(f"[2/4] 双码定位、占用检查，规划盒 2 {slot} 粗接近")
            processed = perception(config, settings, output / "observation", output, slot)
            target = processed["target"]
            report.update(target=target, rack_pose=processed["rack_pose"])
            if settings.get("manual_assembly", {}).get("enabled", False):
                sequence = settings["manual_assembly"]
                report["phase"] = "manual_loading"
                atomic_json(output / "run_report.json", report)
                devices.arm.move_gripper(sequence["loading_gripper_width_m"], settings["gripper_force_n"],
                                         tolerance_m=settings["gripper_tolerance_m"])
                loading_settings = {**settings, "gripper_width_m": sequence["loading_gripper_width_m"]}
                observation_target = {"target_flange_pose_m_rad": config["survey_seed"]["tcp_pose"]}
                loading_lock = XYTeaching(config, loading_settings, devices, observation_target, output)

                def check_loading():
                    actual = loading_lock.checked_snapshot()
                    shift, angle = pose_distance(from_pose(actual.tcp_pose),
                                                 from_pose(observation_target["target_flange_pose_m_rad"]))
                    if (shift > config["arm"]["motion_position_tolerance_m"]
                            or angle > config["arm"]["motion_orientation_tolerance_rad"]):
                        raise ValueError("Arm left observation during manual loading")

                logger.debug("[装配] 观察位开爪15mm，等待人工放置；准备好后在终端按Enter，闭爪7mm并粗接近")
                devices.wait_for_enter(check=check_loading)
                check_loading()
                devices.arm.move_gripper(settings["gripper_width_m"], settings["gripper_force_n"],
                                         tolerance_m=settings["gripper_tolerance_m"])
                loading_lock.settings = {**settings}
                check_loading()
                report["manual_loading_confirmed_at_utc"] = datetime.now(timezone.utc).isoformat()
                report["phase"] = "plan_approach"
            plan = plan_approach(config, settings, devices.snapshot(), target)
            atomic_json(output / "approach_plan.json", plan)
            report["phase"] = "approach"
            logger.debug("[3/4] 按预检路径粗接近并验证到位")
            devices.approach(plan)
            report["arrival"] = devices.verify_arrival(target)
            teaching_type = (AssemblyTeaching if settings.get("manual_assembly", {}).get("enabled", False)
                             else XYTeaching)
            teaching = teaching_type(config, settings, devices, target, output,
                                      step_m=step_m, max_offset_m=max_offset_m)
            teaching.checked_snapshot()
            if window_factory is None:
                from ..interface.placement_teaching import PlacementTeachingWindow
                window_factory = PlacementTeachingWindow
            report["phase"] = "manual_xy_teaching"
            logger.debug("[4/4] D/A=±X，W/S=±Y；对准后O开30mm，Z降到193mm并冻结，点击/确认后Enter保存"
                  if isinstance(teaching, AssemblyTeaching) else
                  "[4/4] 键盘 XY 示教：D/A=±X，W/S=±Y；空格静止配对冻结，点击、确认后 Enter 保存")
            atomic_json(output / "run_report.json", report)
            window = window_factory(config, devices, teaching, center, center_path, slot)
            try:
                window.run()
            finally:
                window.shutdown()
            report["profiles"] = [str(path) for path in window.saved_profiles]
            report["status"] = "completed" if window.saved_profiles else "cancelled"
            report["phase"] = "finished"
    except (Exception, KeyboardInterrupt) as error:
        logger.error("%s: %s", type(error).__name__, error)
        report["status"] = ("interrupted" if isinstance(error, KeyboardInterrupt)
                            else "cancelled" if isinstance(error, ExecutionCancelled) else "failed")
        report["error"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        if window is not None:
            try:
                window.shutdown()
            except (Exception, KeyboardInterrupt) as error:
                logger.error("%s: %s", type(error).__name__, error)
                report["window_cleanup_error"] = str(error)
        if devices is not None:
            try:
                report["final_hold"] = devices.hold()
            except (Exception, KeyboardInterrupt) as error:
                logger.error("%s: %s", type(error).__name__, error)
                report["final_hold"] = {"requested": False, "error": str(error)}
            try:
                report["cleanup"] = devices.close()
            except (Exception, KeyboardInterrupt) as error:
                logger.error("%s: %s", type(error).__name__, error)
                report["cleanup"] = [{"error": str(error)}]
            if report["cleanup"] and report["status"] == "completed":
                report["status"] = "cleanup_failed"
        report["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(output / "run_report.json", report)
    return report
