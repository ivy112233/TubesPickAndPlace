"""Stop-and-look PD alignment with fixed axis mapping and bounded no-response recovery."""

import json
from pathlib import Path
import time

import cv2
import numpy as np

from ..calibration.records import camera_signature, checked_reference, file_reference
from ..calibration.transforms import from_pose, pose_distance
from ..observation.target_boundary import detect_target_boundary
from ..recording.storage import atomic_json, json_value
from ..transport.eaik_servo import EaikServoIK
from .placement_teaching import XYTeaching
from .servo_control import PDController, ResponseManager, validate_control_options

from wrist_tube_sorter.terminal_logging import get_logger

logger = get_logger(__name__)


def validate_options(options):
    """Reject nonfinite gains and unbounded recovery before enabling hardware."""
    validate_control_options(options)
    for key in ("maximum_travel_m", "timeout_s", "capture_timeout_s", "tolerance_px", "maximum_tracking_jump_px"):
        if not np.isfinite(options[key]) or options[key] <= 0:
            raise ValueError(f"Invalid servo {key}")
    window = options.get("capture_window_s", .8)
    if not np.isfinite(window) or not .2 <= window <= 2.:
        raise ValueError("Invalid servo capture window")
    if type(options["maximum_steps"]) is not int or options["maximum_steps"] < 1:
        raise ValueError("Invalid servo maximum_steps")
    if not .005 <= options["maximum_travel_m"] <= .03:
        raise ValueError("Servo displacement bounds are invalid")
    if type(options["speed_percent"]) is not int or not 1 <= options["speed_percent"] <= 100:
        raise ValueError("Invalid servo speed")
    stability = options.get("alignment_stability_px", 1.)
    if not np.isfinite(stability) or stability <= 0:
        raise ValueError("Invalid alignment stability limit")


def alignment_confirmation(rows, options, desired):
    """Recompute final accuracy/stability from distinct motion-free observations."""
    count = options["consecutive_aligned"]
    if len(rows) < count:
        raise ValueError("Placement alignment requires three new confirmation frames")
    rows = rows[-count:]
    points, stamps, numbers = [], [], []
    for row in rows:
        observation = row["observation"]
        detected = observation["detection"]
        if (row.get("command_sent", False)
                or row.get("action") not in {"confirm_alignment", "aligned"}
                or detected["status"] != "candidate"):
            raise ValueError("Placement confirmation must use accepted motion-free measurements")
        points.append(observation["detection"]["midpoint_uv"])
        stamps.append(observation["captured_at"])
        numbers.append(observation.get("frame_number"))
    points = np.asarray(points, float)
    stamps = np.asarray(stamps, float)
    if (points.shape != (count, 2) or not np.isfinite(points).all()
            or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0)
            or (all(n is not None for n in numbers) and np.any(np.diff(numbers) <= 0))):
        raise ValueError("Placement confirmation requires distinct advancing image frames")
    errors = np.linalg.norm(points - np.asarray(desired), axis=1)
    span = float(np.max(np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)))
    stability = options.get("alignment_stability_px", 1.)
    return {"passed": bool(np.all(errors <= options["tolerance_px"]) and span <= stability),
            "frame_count": count, "step_indices": [row["index"] for row in rows],
            "error_norms_px": errors.tolist(), "maximum_pairwise_distance_px": span,
            "tolerance_px": options["tolerance_px"], "stability_limit_px": stability,
            "motion_commands_during_confirmation": 0}


def load_reference(config, settings):
    """Pin the taught desired feature, original center and evidence hashes."""
    options = settings["servo"]
    validate_options(options)
    path = config.path(options["reference_path"])
    record = json.loads(path.read_text())
    if record.get("kind") == "image_servo_latest":
        path = checked_reference(record["profile"], path.parent)
        record = json.loads(path.read_text())
    if (record.get("kind") != "placement_parallax"
            or record.get("target_feature") != "lower_boundary_midpoint"
            or record.get("operator_confirmed_physically_aligned") is not True):
        raise ValueError("Servo requires a confirmed lower-boundary parallax teaching")
    for key in ("image", "camera", "center_profile"):
        checked_reference(record[key], path.parent)
    center_path = checked_reference(record["center_profile"], path.parent)
    from ..interface.pixel_calibration import load_center, pixel
    center, _ = load_center(center_path)
    camera = json.loads(checked_reference(record["camera"], path.parent).read_text())
    if camera_signature(camera) != record["camera_signature"] or center["camera_signature"] != record["camera_signature"]:
        raise ValueError("Taught camera signature mismatch")
    desired = pixel(record["desired_target_feature_uv"], camera)
    grip = pixel(center["gripper_center_uv"], camera)
    if (not np.allclose(grip, record["gripper_center_uv"], atol=1e-9)
            or not np.allclose(desired, grip + np.asarray(record["target_minus_gripper_offset_uv"]), atol=1e-9)):
        raise ValueError("Inconsistent taught offset/center/desired pixel")
    context = record["context"]
    if (abs(context["flange_z_m"] - settings["target_flange_z_m"]) > 1e-6
            or pose_distance(from_pose([0, 0, 0, *context["flange_rpy_rad"]]),
                             from_pose([0, 0, 0, *settings["target_flange_rpy_rad"]]))[1] > 1e-6):
        raise ValueError("Servo height/orientation differs from the taught reference")
    width_changed = abs(context["gripper_width_m"] - settings["gripper_width_m"]) > 1e-6
    if width_changed and not options.get("reuse_reference_at_changed_width", False):
        raise ValueError("Servo opening differs from teaching; repeat teaching or explicitly configure reference transfer")
    # Validate the original teaching provenance without deriving search geometry.
    from ..observation.target_projection import target_prior
    from ..calibration.records import stationary_pair
    from ..calibration.transforms import rigid
    teaching = record["teaching"]
    frame_path = checked_reference(teaching["aligned_frame"], path.parent)
    frame = json.loads(frame_path.read_text())
    checked_reference(frame["image"], frame_path.parent)
    if frame["image"]["sha256"] != record["image"]["sha256"]:
        raise ValueError("Taught image and aligned feedback refer to different frames")
    measured, _ = stationary_pair(frame["feedback"], frame["image_host_monotonic_s"])
    if not np.allclose(measured, rigid(frame["T_base_flange"]), atol=1e-8):
        raise ValueError("Taught pose differs from paired feedback")
    target_path = checked_reference(teaching["approach_target"], path.parent)
    taught_target = json.loads(target_path.read_text())
    localization = checked_reference(taught_target["localization"], target_path.parent)
    prior = target_prior(localization)
    if prior["slot"] != teaching["slot"]:
        raise ValueError("Taught slot identity differs from its paired prior")
    # Teaching evidence is validated above, but its desired pixel is used
    # only for the PD error. Never derive a detector search offset from it.
    return {"profile": file_reference(path), "center_profile": file_reference(center_path),
            "desired_uv": desired.tolist(), "gripper_center_uv": grip.tolist(),
            "offset_uv": record["target_minus_gripper_offset_uv"],
            "camera_signature": record["camera_signature"],
            "taught_gripper_width_m": context["gripper_width_m"],
            "operating_gripper_width_m": settings["gripper_width_m"],
            "width_transfer_unverified": width_changed,
            "width_transfer_assumption": "Symmetric opening preserves the gripping axis and its fixed image reference.",
            "teaching_slot": record.get("teaching", {}).get("slot")}


class ServoMotion:
    """Reuse locked-pose checks and send EAIK MoveJ without arrival wait."""

    def __init__(self, config, settings, devices, target, output, reference):
        options = settings["servo"]
        self.reference = reference
        self.lock = XYTeaching(config, settings, devices, target, output,
                               max_offset_m=options["maximum_travel_m"])
        self.config, self.settings, self.devices = config, settings, devices
        self.anchor = np.array(target["target_flange_pose_m_rad"], float)
        self.xy_ik = None
        self.prior = json.loads((Path(output) / "target_prior.json").read_text())

    def measure(self, directory):
        from ..hardware.handeye_capture import acquire_settled_pair
        from ..observation.capture import color_intrinsics
        from ..observation.target_projection import project_target, save_current_pair
        self.lock.checked_snapshot()
        frame, feedback, measured, quality = acquire_settled_pair(
            self.devices.arm.driver.robot, self.devices.camera,
            timeout_s=self.settings["servo"]["capture_timeout_s"],
            window_s=self.settings["servo"].get("capture_window_s", .8),
            check=self.devices.arm.driver._check_cancelled)
        actual = self.lock.checked_snapshot()
        distance, angle = pose_distance(measured, from_pose(actual.tcp_pose))
        if distance > .0005 or angle > .01:
            raise ValueError("Arm moved after the stationary image pair")
        camera = color_intrinsics(self.devices.camera, frame, self.config["camera"])
        frame_path = save_current_pair(self.config, directory / "current", frame, feedback, measured, quality, camera)
        projection = project_target(self.prior, frame_path, directory / "projection")
        if projection["status"] != "in_frame":
            raise ValueError("Servo target left the image")
        # Restore the established detector input: the current coarse slot
        # projection and configured row hint (default zero), without H2 transfer.
        hint = np.asarray(projection["pixel_uv"], float)
        result = detect_target_boundary(
            directory, directory / "boundary",
            row_offset=self.settings.get("boundary", {}).get("lower_anchor_row_offset", 0.))
        return {"detection": result, "pose": np.r_[measured[:3, 3], actual.tcp_pose[3:]].tolist(),
                "camera_signature": camera_signature(camera), "captured_at": frame.timestamp,
                "frame_number": frame.source_frame_number,
                "frame": file_reference(frame_path), "search_hint_uv": hint.tolist()}

    def send(self, goal):
        before = self.lock.checked_snapshot()
        goal = np.asarray(goal, float)
        if (goal.shape != (6,) or not np.isfinite(goal).all()
                or not np.allclose(goal[2:], self.anchor[2:], atol=1e-9)
                or np.linalg.norm(goal[:2] - self.anchor[:2]) > self.settings["servo"]["maximum_travel_m"]):
            raise ValueError("Servo target violates fixed pose or XY envelope")
        displacement = np.linalg.norm(goal[:2] - before.tcp_pose[:2])
        if displacement > self.settings["servo"]["maximum_step_m"] + .0005:
            raise ValueError("Servo command exceeds the bounded step")
        if self.xy_ik is None:
            self.xy_ik = EaikServoIK(self.config, self.devices.arm.fk)
        prepared = self.xy_ik.prepare(before, goal)
        self.lock.checked_snapshot()
        self.devices.arm.driver.robot.set_speed_percent(self.settings["servo"]["speed_percent"])
        self.devices.arm.driver.command_joint_target_nowait(prepared["joint_target_rad"])
        logger.debug(f"[placement-xy] EAIK+MoveJ; ik={prepared['ik_elapsed_s']*1000:.2f}ms")
        return prepared


def run_servo(config, settings, devices, target, output, reference, *, motion=None):
    """Use stationary feedback for response, bounded boosts, and measured rollback."""
    options = settings["servo"]
    directory = Path(output) / "servo"
    directory.mkdir(parents=True, exist_ok=False)
    motion = motion or ServoMotion(config, settings, devices, target, output, reference)
    controller = PDController(options)
    desired = np.array(reference["desired_uv"])
    anchor = np.array(target["target_flange_pose_m_rad"])
    report = {"kind": "placement_pd_servo", "status": "running", "reference": reference,
              "options": options, "steps": [], "arrival_required_per_step": False,
              "physical_outcome": "unverified", "started_monotonic_s": time.monotonic()}
    notify = getattr(devices, "on_status", None) or (lambda **values: None)
    notify(phase="servo: settle and capture", gripper_center_uv=reference["gripper_center_uv"],
           desired_uv=reference["desired_uv"], speed_percent=options["speed_percent"],
           gripper_width_mm=settings["gripper_width_m"] * 1000)
    last_innovation = None
    response = ResponseManager(options, controller)
    confirmation_rows = []
    last_capture = None
    last_frame_number = None
    best_error, best_pose = float("inf"), None
    try:
        for index in range(options["maximum_steps"]):
            if time.monotonic() - report["started_monotonic_s"] > options["timeout_s"]:
                raise ValueError("Servo time budget exceeded")
            step_dir = directory / f"step_{index:03d}"
            notify(phase="servo: settle and capture", index=index)
            observation = motion.measure(step_dir)
            captured = float(observation["captured_at"])
            number = observation.get("frame_number")
            if (not np.isfinite(captured)
                    or (last_capture is not None and captured <= last_capture)
                    or (number is not None and last_frame_number is not None and number <= last_frame_number)):
                raise ValueError("Placement servo requires a new image for every observation")
            last_capture, last_frame_number = captured, number
            detected = observation["detection"]
            row = {"index": index, "observation": observation}
            report["steps"].append(row)
            if observation["camera_signature"] != reference["camera_signature"]:
                raise ValueError("Servo camera differs from teaching")
            if detected["status"] != "candidate" or detected["midpoint_uv"] is None:
                raise ValueError("Servo boundary rejected: " + ", ".join(detected["rejection_reasons"]))
            uv = np.asarray(detected["midpoint_uv"], float)
            pose = np.asarray(observation["pose"], float)
            if uv.shape != (2,) or not np.isfinite(uv).all() or pose.shape != (6,) or not np.isfinite(pose).all():
                raise ValueError("Invalid servo observation")
            hint = np.asarray(observation["search_hint_uv"], float)
            if hint.shape != (2,) or not np.isfinite(hint).all():
                raise ValueError("Invalid geometric boundary search hint")
            innovation = uv - hint
            if last_innovation is not None and np.linalg.norm(innovation - last_innovation) > options["maximum_tracking_jump_px"]:
                raise ValueError("Boundary tracking jumped relative to geometric motion; possible neighbouring slot")
            overlay_path = step_dir / "boundary/overlay.png"
            if overlay_path.exists():
                overlay = cv2.imread(str(overlay_path))
                if overlay is None:
                    raise ValueError("Cannot read servo overlay")
                for point, color in ((reference["gripper_center_uv"], (0, 255, 255)),
                                     (desired, (0, 0, 255))):
                    cv2.drawMarker(overlay, tuple(np.rint(point).astype(int)), color,
                                   cv2.MARKER_TILTED_CROSS, 18, 2)
                cv2.line(overlay, tuple(np.rint(uv).astype(int)), tuple(np.rint(desired).astype(int)),
                         (0, 0, 255), 1)
                if not cv2.imwrite(str(step_dir / "servo_overlay.png"), overlay):
                    raise OSError("Could not write servo overlay")
            error = uv - desired
            error_size = float(np.linalg.norm(error))
            row.update(error_uv=error.tolist(), error_norm_px=error_size)
            notify(phase="servo: measured", midpoint_uv=uv.tolist(), error_uv=np.round(error, 2).tolist(),
                   measured_at=time.monotonic(), detection=detected["status"],
                   endpoints_uv=detected.get("endpoints_uv"), flange_xyz_mm=np.round(pose[:3] * 1000, 2).tolist())
            rollback = response.observe(pose, error_size, row)
            if response.waiting:
                confirmation_rows = []
                last_innovation = innovation
                row.update(action="wait_rollback_response", command_sent=False)
                notify(phase="servo: waiting rollback response", index=index,
                       response=row["response"])
                logger.debug(f"[servo {index}] waiting rollback response; "
                      f"sample={row['response']['wait_samples']} "
                      f"elapsed={row['response']['elapsed_s']:.2f}s; no new command")
                atomic_json(directory / "servo_report.json", report)
                continue
            if response.remeasure:
                confirmation_rows = []
                last_innovation = innovation
                row.update(action="remeasure_after_small_rollback", command_sent=False)
                logger.debug(f"[servo {index}] skip small rollback "
                      f"({row['rollback_skipped']['distance_m']*1000:.3f}mm); remeasure")
                atomic_json(directory / "servo_report.json", report)
                continue
            response.prepare_step(error, row)
            if error_size < best_error:
                best_error, best_pose = error_size, pose.copy()
            logger.debug(f"[servo {index}] uv={uv.round(2).tolist()} error={error.round(2).tolist()} "
                  f"scale={response.scale:.2f} no_response={response.no_response}")
            if error_size <= options["tolerance_px"]:
                last_innovation = innovation
                row.update(action="confirm_alignment", command_sent=False)
                confirmation_rows.append(row)
                confirmation_rows = confirmation_rows[-options["consecutive_aligned"]:]
                row["confirmation_count"] = len(confirmation_rows)
                if len(confirmation_rows) >= options["consecutive_aligned"]:
                    confirmation = alignment_confirmation(confirmation_rows, options, desired)
                    row["confirmation"] = confirmation
                    if confirmation["passed"]:
                        notify(phase="servo aligned", delta_mm=[0., 0.])
                        row["action"] = "aligned"
                        report.update(status="aligned", final_error_uv=error.tolist(),
                                      final_midpoint_uv=uv.tolist(), confirmation=confirmation)
                        return report
                atomic_json(directory / "servo_report.json", report)
                continue
            confirmation_rows = []
            goal = anchor.copy()
            action = "pd"
            if rollback is not None:
                delta = rollback[:2] - pose[:2]
                length = np.linalg.norm(delta)
                maximum = options["maximum_step_m"]
                if np.max(np.abs(error)) <= options.get("near_target_px", -1):
                    maximum = min(maximum, options["near_target_max_step_m"])
                if length > maximum:
                    delta *= maximum / length
                goal[:2] = pose[:2] + delta
                action = "rollback"
            else:
                delta = controller.step(error, observation["captured_at"], scale=response.scale)
                goal[:2] = pose[:2] + delta
            if np.linalg.norm(goal[:2] - anchor[:2]) > options["maximum_travel_m"]:
                raise ValueError("Servo correction exceeded the allowed XY envelope")
            row.update(action=action, command_flange_pose=goal.tolist(),
                       command_xy_delta_m=(goal[:2] - pose[:2]).tolist(), command_sent=False,
                       arrival_verified=False)
            if time.monotonic() - report["started_monotonic_s"] > options["timeout_s"]:
                raise ValueError("Servo time budget exceeded before command")
            notify(phase=f"servo: {action}", delta_mm=np.round((goal[:2] - pose[:2]) * 1000, 3).tolist(),
                   no_response=response.no_response)
            row["ik_motion"] = motion.send(goal)
            row["command_sent"] = True
            response.sent(pose, goal, error_size, action)
            last_innovation = innovation
            atomic_json(directory / "servo_report.json", report)
        raise ValueError("Servo maximum observations reached without alignment")
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        report.update(ended_monotonic_s=time.monotonic(), recoveries=response.recoveries,
                      consecutive_no_response=response.no_response, best_error_px=None if best_pose is None else best_error)
        atomic_json(directory / "servo_report.json", report)
