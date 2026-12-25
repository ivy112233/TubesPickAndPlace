"""Stop-and-look PD alignment with fixed axis mapping and bounded no-response recovery."""

import json
from pathlib import Path
import time

import cv2
import numpy as np

from tube_sorting.common.calibration.camera.records import camera_signature, checked_reference, file_reference
from tube_sorting.common.calibration.camera.transforms import from_pose, pose_distance, rigid
from tube_sorting.common.vision.observation.target_boundary import detect_target_boundary
from tube_sorting.common.recording.storage import atomic_json, json_value
from tube_sorting.common.kinematics.eaik_servo import EaikServoIK
from .placement_teaching import XYTeaching
from .servo_control import PDController, ResponseManager
from tube_sorting.common.workflow.servo_settings import validate_options

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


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
    from tube_sorting.common.vision.observation.target_projection import target_prior
    from tube_sorting.common.calibration.camera.records import stationary_pair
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


def _grid_displacement(plane: dict, uv: np.ndarray, desired: np.ndarray) -> np.ndarray:
    """Intersect two undistorted wrist rays with the same refined divider plane."""
    matrix = np.asarray(plane["matrix"], float)
    point = np.asarray(plane["camera_xyz_m"], float)
    normal = rigid(plane["T_camera_rack"])[:3, 2]
    rotation = rigid(plane["T_base_camera"])[:3, :3]
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or point.shape != (3,) or not np.isfinite(point).all() or point[2] <= 0):
        raise ValueError("Invalid grid-plane camera geometry")
    pixels = np.array([[*uv, 1.], [*desired, 1.]])
    rays = np.linalg.solve(matrix, pixels.T).T
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        depths = (normal @ point) / (rays @ normal)
        if not np.isfinite(depths).all() or np.any(depths <= 0):
            raise ValueError("Grid-plane intersection behind camera")
        observed, taught = rays * depths[:, None]
        return (rotation @ (observed - taught))[:2]


def _coarse_step(row: dict, desired: np.ndarray, pd: np.ndarray, options: dict) -> np.ndarray | None:
    """Use the first full-window measurement only. Leave the near band to PD."""
    obs = row["observation"]
    plane = obs.get("grid_plane")
    if plane is None:
        row["geometry_skipped"] = "missing_plane"
        return None
    uv = np.asarray(obs["detection"]["midpoint_uv"], float)
    try:
        shift = _grid_displacement(plane, uv, desired)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        row["geometry_skipped"] = "invalid_intersection"
        return None
    row["geometric_xy_m"] = shift.tolist()
    length = np.linalg.norm(shift)
    if length > options["maximum_travel_m"] or not np.isfinite(length):
        row["geometry_skipped"] = "outside_envelope"
        return None
    reserve = options.get("geometric_reserve_px", options["near_target_px"])
    fraction = 1. - reserve / np.max(np.abs(uv - desired))
    step = min(length * fraction, options["maximum_step_m"])
    # Require more progress along the original PD direction, with no reversal.
    if length == 0 or step * (shift @ pd) <= length * (pd @ pd):
        row["geometry_skipped"] = "no_gain_along_pd"
        return None
    return shift * (step / length)


def _rolling_pair(history, fresh, options):
    """Attach only a continuous stopped prefix to the newly acquired image pair."""
    from tube_sorting.common.calibration.camera.records import stationary_pair

    image, samples, _, _ = fresh
    window = options["capture_window_s"]
    end = samples[-1]["host_monotonic_s"]
    if (not history or end - history[0]["host_monotonic_s"] < window
            or time.monotonic() - history[-1]["host_monotonic_s"] > .15):
        raise ValueError("Incomplete stopped feedback history")
    first = max(i for i, sample in enumerate(history) if end - sample["host_monotonic_s"] >= window)
    prefix = [row for row in history[first:] if row["host_monotonic_s"] < samples[0]["host_monotonic_s"]]
    rows = prefix + samples
    policy = dict(minimum_duration_s=window, minimum_samples=8,
                  max_joint_span_rad=options["capture_joint_span_rad"])
    transform, quality = stationary_pair(rows, image.timestamp, **policy)
    quality.update(stationary_policy=policy, reused_feedback_samples=len(prefix))
    return image, rows, transform, quality


class ServoMotion:
    """Reuse locked-pose checks and send EAIK MoveJ without arrival wait."""
    history_guard = None

    def __init__(self, config, settings, devices, target, output, reference):
        options = settings["servo"]
        self.reference = reference
        self.lock = XYTeaching(config, settings, devices, target, output,
                               max_offset_m=options["maximum_travel_m"])
        self.config, self.settings, self.devices = config, settings, devices
        self.anchor = np.array(target["target_flange_pose_m_rad"], float)
        self.xy_ik = None
        self.recheck = False
        if settings.get("central_placement") and options.get("rolling_stationary"):
            guard = getattr(devices, "guard", None)
            if hasattr(guard, "track_stationary"):
                self.history_guard = guard
        self.prior = json.loads((Path(output) / "target_prior.json").read_text())

    def measure(self, directory, *, window_s=None):
        # The independently verified coarse-arrival image is already a settled
        # pair. Consume it once, synchronously, before any servo command.
        if (self.settings.get("central_placement") and self.settings["servo"].get("reuse_arrival_view")
                and directory.name == "step_000" and window_s is None):
            first = self._arrival_view(directory)
            if first is not None:
                if self.history_guard is not None:
                    self.history_guard.track_stationary(self.settings["servo"]["capture_window_s"])
                return first
        return self.capture_view(directory, window_s=window_s)[0]

    def _arrival_view(self, directory: Path) -> dict | None:
        import shutil
        view = directory.parent.parent / "target_view"
        path = view / "current/frame.json"
        if not path.is_file():
            return None
        record = json.loads(path.read_text())
        quality = record["quality"]
        opts = self.settings["servo"]
        if (not quality["stationary"] or quality["duration_s"] < opts["capture_window_s"]
                or quality["joint_span_rad"] > opts["capture_joint_span_rad"]
                or not 0 <= time.monotonic() - record["image_host_monotonic_s"] <= opts["capture_timeout_s"]):
            return None
        projection = json.loads((view / "refined/projection/projection.json").read_text())
        if (projection["slot"] != self.prior["slot"] or projection["status"] != "in_frame"
                or checked_reference(projection["frame"], view) != path.resolve()):
            raise ValueError("首帧目标或采集记录不一致")
        camera = json.loads(checked_reference(record["camera"], path.parent).read_text())
        measured = rigid(record["T_base_flange"])
        actual = self.lock.checked_snapshot()
        distance, angle = pose_distance(measured, from_pose(actual.tcp_pose))
        if distance > .0005 or angle > .01:
            return None
        detection = json.loads((view / "boundary/boundary.json").read_text())
        shutil.copytree(view, directory)
        return dict(detection=detection, pose=np.r_[measured[:3, 3], actual.tcp_pose[3:]].tolist(),
                    camera_signature=camera_signature(camera), captured_at=record["image_host_monotonic_s"],
                    frame_number=record["image_frame_number"], frame=file_reference(path),
                    search_hint_uv=projection["pixel_uv"], reused_arrival=True,
                    grid_plane=dict(matrix=camera["matrix"], camera_xyz_m=projection["camera_xyz_m"],
                                    T_camera_rack=projection["T_camera_rack"],
                                    T_base_camera=(measured @ rigid(self.prior["T_flange_camera"])).tolist()))

    def _capture_pair(self, window_s):
        from tube_sorting.common.hardware.handeye_capture import acquire_settled_pair

        opts = self.settings["servo"]
        driver = self.devices.arm.driver
        full = opts.get("capture_window_s", .8)
        deadline = time.monotonic() + opts["capture_timeout_s"]

        def acquire(duration):
            return acquire_settled_pair(driver.robot, self.devices.camera,
                                        timeout_s=deadline - time.monotonic(), window_s=duration,
                                        max_joint_span_rad=opts.get("capture_joint_span_rad", .002),
                                        check=driver._check_cancelled)

        guard = self.history_guard
        if guard is not None and self.recheck and window_s is None:
            short = opts["confirmation_window_s"]
            history = guard.stationary_history()
            if history and time.monotonic() - history[0]["host_monotonic_s"] >= full - short:
                fresh = acquire(short)
                history = guard.stationary_history()
                try:
                    return _rolling_pair(history, fresh, opts)
                except ValueError as error:
                    # Never use the short measurement to drive a correction.
                    reason = str(error)
            else:
                reason = "Not enough continuous stopped feedback"
            pair = acquire(full)
            guard.track_stationary(full)
            pair[3]["rolling_fallback"] = reason
            return pair
        pair = acquire(full if window_s is None else window_s)
        if guard is not None and window_s is None:
            # Start sampling only after a fresh post-command window has settled.
            guard.track_stationary(full)
        return pair

    def capture_view(self, directory, *, window_s=None):
        """Pair one stationary frame with feedback for teaching or feedback control."""
        from tube_sorting.common.vision.observation.capture import color_intrinsics
        from tube_sorting.common.vision.observation.target_projection import project_target, save_current_pair
        self.lock.checked_snapshot()
        frame, feedback, measured, quality = self._capture_pair(window_s)
        actual = self.lock.checked_snapshot()
        distance, angle = pose_distance(measured, from_pose(actual.tcp_pose))
        if distance > .0005 or angle > .01:
            raise ValueError("Arm moved after the stationary image pair")
        camera = color_intrinsics(self.devices.camera, frame, self.config["camera"])
        frame_path = save_current_pair(self.config, directory / "current", frame, feedback, measured, quality, camera)
        projection = project_target(self.prior, frame_path, directory / "projection")
        if projection["status"] != "in_frame":
            raise ValueError("Servo target left the image")
        row_offset = self.settings.get("boundary", {}).get("lower_anchor_row_offset", 0.)
        if self.settings.get("central_placement"):
            from tube_sorting.common.vision.observation.close_rack import refine_target_view
            projection, _ = refine_target_view(directory)
            result = detect_target_boundary(directory / "refined", directory / "boundary",
                                            row_offset=row_offset)
        else:
            result = detect_target_boundary(directory, directory / "boundary",
                                            row_offset=row_offset, expand_side_search=True)
        hint = np.asarray(projection["pixel_uv"], float)
        observation = {
            "detection": result, "pose": np.r_[measured[:3, 3], actual.tcp_pose[3:]].tolist(),
            "camera_signature": camera_signature(camera), "captured_at": frame.timestamp,
            "frame_number": frame.source_frame_number,
            "frame": file_reference(frame_path), "search_hint_uv": hint.tolist(),
        }
        for key in ("reused_feedback_samples", "rolling_fallback"):
            if key in quality:
                observation[key] = quality[key]
                observation["feedback_duration_s"] = quality["duration_s"]
        if (self.settings.get("central_placement") and self.reference is not None
                and self.settings["servo"].get("central_geometric_first_step")):
            # The boundary detector already requires zero-distortion intrinsics.
            # Keep the actual paired pose and the refined (not survey) plane.
            observation["grid_plane"] = {
                "matrix": camera["matrix"], "camera_xyz_m": projection["camera_xyz_m"],
                "T_camera_rack": projection["T_camera_rack"],
                "T_base_camera": (measured @ rigid(self.prior["T_flange_camera"])).tolist(),
            }
        return observation, frame, camera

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


class _NearOscillation:
    """Count crossings on commanded PD moves only, never on idle camera jitter."""

    def __init__(self, options):
        self.options = options
        self.first_error = None
        self.recheck = None

    def pause(self, row, error):
        o = self.options
        stability = o.get("alignment_stability_px", 1.)
        size = np.linalg.norm(error)
        if self.recheck is not None:
            # No commands while the image is settling. An in-band frame starts
            # normal alignment confirmation, never immediate acceptance.
            if size <= o["tolerance_px"]:
                self.recheck = None
                row["oscillation"] = "back_in_band"
                return False
            if np.linalg.norm(error - self.recheck) <= stability:
                row.update(oscillation="confirmed", command_sent=False, action="abort_oscillation")
                raise ValueError("放置伺服反复跨越目标，停稳复测仍超差，停止反向微调")
            self.recheck = error.copy()
            row["oscillation"] = "settling"
            return True

        observed = row.get("response")
        if observed is None:
            # A fresh in-band sample interrupts the reversal sequence even if
            # the full alignment confirmation later needs to start over.
            if size <= o["tolerance_px"] or np.max(np.abs(error)) > o["near_target_px"]:
                self.first_error = None
            return False
        before = np.asarray(observed["before_error_uv"])
        if (observed["command_action"] != "pd" or not observed["crossed_target"]
                or max(np.max(np.abs(before)), np.max(np.abs(error))) > o["near_target_px"]
                or size <= o["tolerance_px"]):
            self.first_error = None
            return False
        first = self.first_error
        self.first_error = before
        row["oscillation"] = "crossing"
        # Two opposing corrections have taken us back across the target.
        if (first is not None and first @ before < 0 and first @ error > 0
                and np.linalg.norm(first) - size <= stability):
            self.first_error = None
            self.recheck = error.copy()
            row["oscillation"] = "suspected"
            return True
        return False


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
    notify(phase="servo: settle and capture", gripper_center_uv=reference.get("gripper_center_uv"),
           desired_uv=reference["desired_uv"], speed_percent=options["speed_percent"],
           gripper_width_mm=settings["gripper_width_m"] * 1000)
    response = ResponseManager(options, controller)
    confirmation_rows = []
    central = settings.get("central_placement", False)
    stability_px = options.get("alignment_stability_px", 1.)
    oscillation = _NearOscillation(options) if central and "near_target_px" in options else None
    direction_check_error = None
    outside_errors = []
    last_capture = None
    last_frame_number = None
    best_error, best_pose = float("inf"), None
    guard = getattr(motion, "history_guard", None)
    try:
        for index in range(options["maximum_steps"]):
            if time.monotonic() - report["started_monotonic_s"] > options["timeout_s"]:
                raise ValueError("Servo time budget exceeded")
            step_dir = directory / f"step_{index:03d}"
            notify(phase="servo: settle and capture", index=index)
            # A short window may only confirm an already stable, in-tolerance
            # measurement. Any new correction must use a full settled window.
            confirming = bool(confirmation_rows) and "confirmation_window_s" in options
            if guard is not None:
                motion.recheck = bool(report["steps"]) and report["steps"][-1]["action"] in (
                    "recheck_full_window", "confirm_near_target_direction", "confirm_outside")
            if confirming:
                observation = motion.measure(step_dir, window_s=options["confirmation_window_s"])
            else:
                observation = motion.measure(step_dir)
            captured = float(observation["captured_at"])
            number = observation.get("frame_number")
            if (not np.isfinite(captured)
                    or (last_capture is not None and captured <= last_capture)
                    or (number is not None and last_frame_number is not None and number <= last_frame_number)):
                raise ValueError("Placement servo requires a new image for every observation")
            last_capture, last_frame_number = captured, number
            detected = observation["detection"]
            row = {"index": index, "observation": observation,
                   "capture_window_s": options["confirmation_window_s"] if confirming
                   else options.get("capture_window_s", .8)}
            report["steps"].append(row)
            if observation["camera_signature"] != reference["camera_signature"]:
                raise ValueError("Servo camera differs from teaching")
            candidate = detected["status"] == "candidate" and detected["midpoint_uv"] is not None
            uv = np.asarray(detected["midpoint_uv"], float) if candidate else None
            pose = np.asarray(observation["pose"], float)
            if (pose.shape != (6,) or not np.isfinite(pose).all()
                    or (candidate and (uv.shape != (2,) or not np.isfinite(uv).all()))):
                raise ValueError("Invalid servo observation")
            hint = np.asarray(observation["search_hint_uv"], float)
            if hint.shape != (2,) or not np.isfinite(hint).all():
                raise ValueError("Invalid geometric boundary search hint")
            if not candidate:
                row.update(command_sent=False, action="abort_boundary_detection")
                raise ValueError("Servo boundary rejected: " + ", ".join(detected["rejection_reasons"]))
            overlay_path = step_dir / "boundary/overlay.png"
            if overlay_path.exists():
                overlay = cv2.imread(str(overlay_path))
                if overlay is None:
                    raise ValueError("Cannot read servo overlay")
                for point, color in ((reference.get("gripper_center_uv"), (0, 255, 255)),
                                     (desired, (0, 0, 255))):
                    if point is None:
                        continue
                    cv2.drawMarker(overlay, tuple(np.rint(point).astype(int)), color,
                                   cv2.MARKER_TILTED_CROSS, 18, 2)
                cv2.line(overlay, tuple(np.rint(uv).astype(int)), tuple(np.rint(desired).astype(int)),
                         (0, 0, 255), 1)
                if not cv2.imwrite(str(step_dir / "servo_overlay.png"), overlay):
                    raise OSError("Could not write servo overlay")
            error = uv - desired
            error_size = float(np.linalg.norm(error))
            row.update(error_uv=error.tolist(), error_norm_px=error_size)
            if confirming and error_size > options["tolerance_px"]:
                confirmation_rows.clear()
                # The short frame can veto a conflicting correction, never drive one.
                if central and options.get("consistent_recheck"):
                    # A crossing invalidates all previous in-band votes. A short
                    # frame can start a consistency check, never steer the arm.
                    outside_errors = [error]
                    row["outside_count"] = 1
                    direction_check_error = None
                elif central:
                    direction_check_error = error
                row.update(action="recheck_full_window", command_sent=False)
                atomic_json(directory / "servo_report.json", report)
                continue
            if outside_errors:
                if error_size <= options["tolerance_px"]:
                    outside_errors.clear()  # Begin a new three-frame alignment below.
                else:
                    # Keep the longest mutually consistent suffix, not just
                    # adjacent pairs. Never average away an out-of-band image.
                    span = max(float(np.linalg.norm(error - old)) for old in outside_errors)
                    row["visual_change_px"] = span
                    while any(error @ old <= 0 or np.linalg.norm(error - old) > stability_px
                              for old in outside_errors):
                        outside_errors.pop(0)
                    outside_errors.append(error)
                    row["outside_count"] = len(outside_errors)
                    if len(outside_errors) < options["consecutive_aligned"]:
                        row.update(action="confirm_outside", command_sent=False)
                        atomic_json(directory / "servo_report.json", report)
                        continue
                    outside_errors.clear()
            notify(phase="servo: measured", midpoint_uv=uv.tolist(), error_uv=np.round(error, 2).tolist(),
                   measured_at=time.monotonic(), detection=detected["status"],
                   endpoints_uv=detected.get("endpoints_uv"), flange_xyz_mm=np.round(pose[:3] * 1000, 2).tolist())
            rollback = response.observe(pose, error_size, row)
            if oscillation is not None and oscillation.pause(row, error):
                confirmation_rows.clear()
                direction_check_error = None
                response.scale = 1.
                controller.reset()
                row.update(action="recheck_oscillation", command_sent=False)
                atomic_json(directory / "servo_report.json", report)
                continue
            if response.waiting:
                confirmation_rows = []
                direction_check_error = None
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
                direction_check_error = None
                row.update(action="remeasure_after_small_rollback", command_sent=False)
                logger.debug(f"[servo {index}] skip small rollback "
                      f"({row['rollback_skipped']['distance_m']*1000:.3f}mm); remeasure")
                atomic_json(directory / "servo_report.json", report)
                continue
            previous_error = response.last_visual_error
            near = np.max(np.abs(error)) <= options.get("near_target_px", -1)
            # After an unmeasured move, compare the image with the one that
            # drove it. After a recheck, compare consecutive motion-free images.
            check = direction_check_error
            if check is None and near and response.no_response > 0:
                check = previous_error
            if (rollback is None and check is not None and error_size > options["tolerance_px"]
                    and (near or (central and direction_check_error is not None))):
                span = float(np.linalg.norm(error - check))
                dot = float(error @ check)
                reversed_direction = dot < 0 or (direction_check_error is not None and dot == 0)
                if central:
                    row["visual_change_px"] = span
                if reversed_direction or (central and span > stability_px):
                    direction_check_error = error
                    confirmation_rows.clear()
                    if central:
                        # Suppress the boost without crediting an arm response.
                        response.scale = 1.
                        controller.reset()
                        row.update(response_scale=1., step_boost_reset="visual_disagreement")
                    row.update(action="confirm_near_target_direction", command_sent=False)
                    notify(phase="servo: confirm near-target direction", index=index)
                    atomic_json(directory / "servo_report.json", report)
                    continue
            direction_check_error = None
            # Use the same radial tolerance as alignment_confirmation. A single
            # in-band image does not establish a mechanical response.
            response.prepare_step(error, row, norm_tolerance=options["tolerance_px"])
            minimum_step = controller.minimum_step(error)
            use_minimum_step = (rollback is None and near and error_size > options["tolerance_px"]
                                and options["kp_m_per_px"] * error_size <= minimum_step
                                and response.scale == 1.)
            # Start small at this error. A measured short response in the
            # same direction can then use the existing bounded boost.
            if use_minimum_step:
                row["smallest_correction_only"] = True
            if error_size < best_error:
                best_error, best_pose = error_size, pose.copy()
            logger.debug(f"[servo {index}] uv={uv.round(2).tolist()} error={error.round(2).tolist()} "
                  f"scale={response.scale:.2f} no_response={response.no_response}")
            if error_size <= options["tolerance_px"]:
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
                if (index == 0 and not near and settings.get("central_placement")
                        and options.get("central_geometric_first_step")):
                    coarse = _coarse_step(row, desired, delta, options)
                    if coarse is not None:
                        action, delta = "geometry", coarse
                        controller.reset()
                if use_minimum_step:
                    length = np.linalg.norm(delta)
                    if length > minimum_step:
                        delta *= minimum_step / length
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
            if guard is not None:
                guard.track_stationary()
            row["ik_motion"] = motion.send(goal)
            row["command_sent"] = True
            if action == "pd":
                row["minimum_step_m"] = minimum_step
            response.sent(pose, goal, error_size, action, visual_error=error if central else None)
            atomic_json(directory / "servo_report.json", report)
        raise ValueError("Servo maximum observations reached without alignment")
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        if guard is not None:
            guard.track_stationary()
        report.update(ended_monotonic_s=time.monotonic(), recoveries=response.recoveries,
                      consecutive_no_response=response.no_response, best_error_px=None if best_pose is None else best_error)
        atomic_json(directory / "servo_report.json", report)
