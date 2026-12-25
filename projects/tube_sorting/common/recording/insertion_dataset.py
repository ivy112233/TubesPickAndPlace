"""Causal insertion observations and final-goal XY regression labels, offline only."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .storage import atomic_json, dumps
from .insertion_labels import DETECTOR_SEATING, OPERATOR_SEATING, detector_accepts_endpoint
from .insertion_slot_images import SlotReference

# Reuse the acquisition freshness contract, rather than inventing a quality score.
MAX_AGE_S = .25


def read_json(path):
    return json.loads(Path(path).read_text())


def lines(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def vector(value, size):
    array = np.asarray(value, float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"Expected {size} finite values")
    return array.tolist()


def image_before(recording, stamp, *, not_before=None):
    """Choose a saved frame at/before the observation, never a post-retreat frame."""
    chosen = None
    for frame in lines(recording / "images.jsonl"):
        captured = float(frame["host_monotonic_s"])
        if captured <= stamp and (chosen is None or captured > chosen["host_monotonic_s"]):
            chosen = frame
        if captured > stamp:
            break
    if chosen is None or (not_before is not None and chosen["host_monotonic_s"] < not_before):
        raise ValueError("No causal RGB frame")
    age = stamp-float(chosen["host_monotonic_s"])
    if not 0 <= age <= MAX_AGE_S:
        raise ValueError("Causal RGB frame is stale")
    path = (recording / chosen["path"]).resolve()
    if not path.is_relative_to(recording.resolve()) or not path.is_file():
        raise ValueError("Missing or out-of-recording RGB path")
    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("Invalid RGB image")
    return path, {**chosen, "age_s": age, "shape": list(pixels.shape)}


def clock_mapping(recording, stamp, clock="host_unix_s"):
    """Use a nearby recorder clock pair, independently of other sensor validity."""
    if not np.isfinite(stamp):
        raise ValueError("Invalid host clock mapping")
    nearest = None
    for row in lines(recording / "telemetry.jsonl"):
        if not np.isfinite([row[clock], row["host_clock_offset_s"]]).all():
            continue
        if nearest is None or abs(row[clock]-stamp) < abs(nearest[clock]-stamp):
            nearest = row
        if row[clock] >= stamp:
            break
    if nearest is None or abs(nearest[clock]-stamp) > MAX_AGE_S:
        raise ValueError("No nearby host clock mapping")
    offset = float(nearest["host_clock_offset_s"])
    if not np.isfinite([stamp, offset]).all():
        raise ValueError("Invalid host clock mapping")
    return offset


def pose_observation(recording, row):
    """Validate only the actual pose/gripper sources needed by this observation."""
    stamp, elapsed = float(row["host_unix_s"]), float(row["elapsed_s"])
    pose = vector([float(row[f"flange_{axis}"]) for axis in
                   ("x_m", "y_m", "z_m", "roll_rad", "pitch_rad", "yaw_rad")], 6)
    joints = vector([float(row[f"joint{i}_position_rad"]) for i in range(1, 7)], 6)
    sources = {field: float(row[field]) for field in
               ("tcp_source_unix_s", "joint_source_unix_s", "gripper_source_unix_s")}
    width = float(row["gripper_width_m"])
    if not np.isfinite([stamp, elapsed, width, *sources.values()]).all():
        raise ValueError("Invalid observation timestamp or gripper width")
    issues = [f"stale_{field}" for field, source in sources.items()
              if not -.02 <= stamp-source <= MAX_AGE_S]
    monotonic = stamp-clock_mapping(recording, stamp)
    return {"host_unix_s": stamp, "host_monotonic_s": monotonic, "elapsed_s": elapsed,
            "flange_pose_m_rad": pose, "joint_rad": joints, "gripper_width_m": width,
            "source_unix_s": sources, "issues": issues}


def snapshot_observation(recording, feedback):
    """Validate a saved actual snapshot using its own capture and source times."""
    captured = float(feedback["captured_at"])
    stamp = captured+clock_mapping(recording, captured, "host_monotonic_s")
    sources = {field: float(feedback["source_stamps"][key]) for field, key in
               (("joint_source_unix_s", "joint"), ("tcp_source_unix_s", "tcp"),
                ("gripper_source_unix_s", "gripper"))}
    width = float(feedback["gripper_m"])
    if not np.isfinite([captured, stamp, width, *sources.values()]).all():
        raise ValueError("Invalid saved pose timestamps or gripper width")
    return {"host_unix_s": stamp, "host_monotonic_s": captured,
            "flange_pose_m_rad": vector(feedback["tcp_pose"], 6),
            "joint_rad": vector(feedback["joint_rad"], 6), "gripper_width_m": width,
            "source_unix_s": sources,
            "issues": [f"stale_{field}" for field, source in sources.items()
                       if not -.02 <= stamp-source <= MAX_AGE_S]}


def adjustment_plane_issues(view, options):
    if not view:
        return ["missing_adjustment_plane_feedback"]
    pose = view.get("flange_pose_m_rad")
    issues = list(view["issues"])
    if pose is None or abs(pose[2] - options["xy_adjust_flange_z_m"]) > options["training_plane_tolerance_m"]:
        issues.append("outside_adjustment_plane")
    width = view.get("gripper_width_m")
    if width is None or abs(width - options["grip_width_m"]) > .001:
        issues.append("adjustment_plane_grip_width_changed")
    return issues


def retry_plane_observation(recording, feedback, options, directory, output):
    """Pair the stopped retreat feedback to a causal frame before the next XY move."""
    view = {"issues": [], "image": None}
    try:
        view.update(snapshot_observation(recording, feedback))
        view["issues"] = adjustment_plane_issues(view, options)
        path, frame = image_before(recording, view["host_monotonic_s"])
        if frame.get("phase") != "vertical_retry_retreat":
            raise ValueError("RGB frame was not captured during the retry retreat")
        image_path = directory / "retry_plane.png"
        shutil.copy2(path, image_path)
        view["image"] = {**frame, "path": image_path.relative_to(output).as_posix()}
    except (OSError, ValueError, KeyError, TypeError) as error:
        view["issues"].append(str(error))
    return dict(view, valid=not view["issues"])


def attempt_recording(attempt):
    """Resolve shared acquisition for new runs and per-attempt data for old runs."""
    session = attempt.parent.parent
    report = read_json(session / "session.json") if (session / "session.json").is_file() else {}
    shared = report.get("raw_recording")
    return (session / shared).resolve() if shared else attempt / "recording"


def precontact_observation(attempt, recording, rows, index):
    """Prefer the accepted manual-plane view; retain the old baseline fallback."""
    result = {"valid": False, "image": None, "issues": [],
              "selection_basis": "last_baseline_before_descent"}
    try:
        accepted_path = attempt / "accepted_xy.json"
        accepted = read_json(accepted_path) if accepted_path.exists() else {}
        automatic_bases = ("automatic_noisy_initial_xy", "automatic_batch_noisy_xy", "automatic_reference_xy")
        if accepted.get("basis") in ("operator_accepted_actual_xy", *automatic_bases):
            result["selection_basis"] = ("operator_accepted_actual_xy_before_lift"
                if accepted["basis"] == "operator_accepted_actual_xy" else accepted["basis"]+"_before_trial")
            result.update(snapshot_observation(recording, accepted["actual_feedback"]))
            if result["host_unix_s"] > float(rows[0]["host_unix_s"]):
                raise ValueError("Accepted manual pose is not before the recorded trial")
            result["elapsed_s"] = result["host_unix_s"]-float(rows[0]["host_unix_s"])+float(rows[0]["elapsed_s"])
            path, frame = image_before(recording, result["host_monotonic_s"])
            if frame.get("phase") not in ("manual_xy", "initial_noisy_xy", "automatic_batch_noisy_xy", "automatic_reference_xy"):
                raise ValueError("Accepted manual view is not a manual XY frame")
        else:
            descent = next(i for i, row in enumerate(rows[:index+1]) if row["phase"] == "descending")
            baseline = [row for row in rows[:descent] if row["phase"] == "baseline"]
            if not baseline:
                raise ValueError("No pre-descent baseline")
            result.update(pose_observation(recording, baseline[-1]))
            first_stamp = float(baseline[0]["host_unix_s"])
            first = first_stamp-clock_mapping(recording, first_stamp)
            path, frame = image_before(recording, result["host_monotonic_s"], not_before=first)
        result.update(_image_source=path, image=frame)
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as error:
        result["issues"].append(str(error) or "No pre-descent baseline")
    result["valid"] = not result["issues"]
    return result


def observation(attempt, metadata, window_s):
    """Extract the alert row or terminal row and past-only torque observations."""
    result = {"valid": False, "issues": [], "image": None, "precontact": None,
              "validation_scope": "precontact_pose_image_and_contact_torque_window"}
    try:
        recording = attempt_recording(attempt)
        # Whole-recording diagnostics remain visible, but unrelated waiting or
        # return samples cannot invalidate a complete training input window.
        try:
            manifest = read_json(recording / "manifest.json")
            result["raw_recording_diagnostics"] = {key: manifest.get(key) for key in
                ("status", "data_complete", "invalid_samples", "dropped_images", "recording_error", "workflow_error")}
        except (OSError, ValueError) as error:
            result["raw_recording_diagnostics"] = {"manifest_error": str(error)}
        with (attempt / "samples.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError("No descent samples")
        detector = metadata.get("obstruction_detection", {})
        alert = detector.get("first_alert")
        signal_alerts = metadata.get("insertion_signal_test", {}).get("first_alerts", {})
        if signal_alerts:
            first = min(signal_alerts.values(), key=lambda item: item["host_unix_s"])
            index = min(range(len(rows)), key=lambda i: abs(float(rows[i]["host_unix_s"])-first["host_unix_s"]))
            basis = "first_signal_test_alert_before_retreat"
        elif alert is not None and metadata.get("record_end_reason") == "obstruction_detected":
            index = min(range(len(rows)), key=lambda i: abs(float(rows[i]["elapsed_s"])-float(alert["elapsed_s"])))
            basis = "first_alert_before_retreat"
        else:
            index, basis = len(rows)-1, "terminal_sample_before_retreat"
        row = rows[index]
        # Snapshot while still descending/holding at the end, not high-position
        # telemetry recorded later in the same attempt.
        if row["phase"] not in ("descending", "endpoint_hold", "obstruction_detected_hold",
                                "monitor_unavailable_hold", "operator_stop_hold", "signal_test_detected_hold"):
            raise ValueError("Observation is not an insertion/contact sample")
        result.update(pose_observation(recording, row), selection_basis=basis)
        elapsed, monotonic = result["elapsed_s"], result["host_monotonic_s"]
        precontact = precontact_observation(attempt, recording, rows, index)
        result["precontact"] = precontact
        result["issues"].extend(f"precontact: {issue}" for issue in precontact["issues"])
        try:
            path, frame = image_before(recording, monotonic)
            result["_image_source"] = path
            result["image"] = frame
        except (OSError, ValueError, KeyError) as error:
            result["issues"].append(str(error))
        # Include the predecessor of the left window boundary for resampling;
        # all observations still precede the selected contact time.
        starts = [i for i in range(index+1) if float(rows[i]["elapsed_s"]) <= elapsed-window_s]
        history = rows[(starts[-1] if starts else 0):index+1]
        if not history or elapsed-float(history[0]["elapsed_s"]) < window_s-1e-6:
            result["issues"].append("insufficient_torque_history")
        times = np.array([float(r["elapsed_s"])-elapsed for r in history])
        values = np.array([[float(r[f"joint{i}_torque_nm"]) for i in range(1, 7)] for r in history])
        stamps = np.array([[float(r[f"joint{i}_source_unix_s"]) for i in range(1, 7)] for r in history])
        hosts = np.array([float(r["host_unix_s"]) for r in history])[:, None]
        if not np.isfinite(np.r_[times.ravel(), hosts.ravel(), values.ravel(), stamps.ravel()]).all():
            raise ValueError("Nonfinite torque history")
        if (np.any(np.diff(times) <= 0) or np.any(np.diff(hosts[:, 0]) <= 0)
                or np.any(np.diff(times) > MAX_AGE_S)):
            result["issues"].append("torque_poll_time_gap_or_regression")
        if np.any(hosts-stamps > MAX_AGE_S) or np.any(stamps-hosts > .02):
            result["issues"].append("stale_torque_history")
        if len(stamps) > 1 and (np.any(np.diff(stamps, axis=0) < 0)
                              or np.any(np.diff(stamps, axis=0) > MAX_AGE_S)):
            result["issues"].append("torque_time_gap_or_regression")
        result["torque_history"] = {"window_s": window_s, "relative_time_s": times.tolist(),
            "values_nm": values.tolist(), "source_unix_s": stamps.tolist(),
            "new_feedback_mask": [[int(r.get(f"joint{i}_new_feedback", 1)) for i in range(1, 7)] for r in history],
            "joint_order": [f"joint{i}" for i in range(1, 7)]}
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        result["issues"].append(str(error))
    result["valid"] = not result["issues"]
    return result


def confirmed_goal(session, report, reference_path="successful_pose.json"):
    """Load a pre-release reference with independently validated seating provenance."""
    try:
        path = (session / reference_path).resolve()
        if not path.is_relative_to(session.resolve()):
            raise ValueError("Reference pose is outside its loading session")
        goal = read_json(path)
        basis = goal.get("basis")
        if basis not in (OPERATOR_SEATING, DETECTOR_SEATING):
            raise ValueError("Goal lacks pre-release seating confirmation")
        index = int(goal["attempt_index"])
        if index < 1:
            raise ValueError("Invalid successful attempt index")
        folder = session / "attempts" / f"attempt_{index:03d}"
        metadata = read_json(folder / "metadata.json")
        if basis == DETECTOR_SEATING:
            if (report.get("options", {}).get("auto_seat") is not True
                    or metadata.get("seating_basis") != basis or metadata.get("trial_role") == "noise"
                    or not detector_accepts_endpoint(metadata)):
                raise ValueError("Goal lacks a verified detector-inferred endpoint")
        elif metadata.get("operator_result") != "success" or metadata.get("physical_success") is not True:
            raise ValueError("Goal attempt lacks human success label")
        feedback = goal["actual_feedback"]
        snapshot = snapshot_observation(attempt_recording(folder), feedback)
        pose, joints, width = snapshot["flange_pose_m_rad"], snapshot["joint_rad"], snapshot["gripper_width_m"]
        expected = float(report.get("options", {}).get("grip_width_m", .007))
        if not np.isfinite(width) or abs(width-expected) > .001:
            raise ValueError("Successful pose jaw width differs from the loading contract")
        # The label depends on this pre-release snapshot, not on the later
        # release/return recording. Validate its own feedback timestamps.
        if snapshot["issues"]:
            raise ValueError("Successful pose feedback is stale or invalid")
        result = {"valid": True, "attempt_index": index, "flange_pose_m_rad": pose,
                "joint_rad": joints, "gripper_width_m": width,
                "basis": basis, "actual_feedback": feedback,
                "validation_scope": ("detector_inferred_pre_release_snapshot" if basis == DETECTOR_SEATING
                                     else "human_confirmed_pre_release_snapshot"), "issues": []}
        options = report.get("options", {})
        if options.get("training_adjustment_plane"):
            start = snapshot_observation(attempt_recording(folder), metadata["accepted_xy_feedback"])
            issues = adjustment_plane_issues(start, options)
            if issues:
                raise ValueError("Invalid successful trial start: " + ", ".join(issues))
            result["adjustment_plane_xy_m"] = start["flange_pose_m_rad"][:2]
        return result
    except (OSError, ValueError, TypeError, KeyError) as error:
        return {"valid": False, "issues": [str(error)], "flange_pose_m_rad": None}


def batch_reference_contexts(source, report):
    """Keep each round paired to its own confirmed recovery, including manual fixes."""
    batch = report.get("batch", {})
    scopes = [{"round_index": None, "attempt_indices": batch.get("baseline_attempt_indices", []),
               "reference_pose_path": batch.get("baseline_reference_pose_path")}]+batch.get("rounds", [])
    contexts = {}
    for scope in scopes:
        path = scope.get("reference_pose_path")
        goal = (confirmed_goal(source, report, path) if isinstance(path, str) else
                {"valid": False, "issues": ["batch_reference_not_confirmed"], "flange_pose_m_rad": None})
        if goal["valid"] and scope.get("reference_attempt_index", goal["attempt_index"]) != goal["attempt_index"]:
            goal = {"valid": False, "issues": ["batch_reference_attempt_mismatch"], "flange_pose_m_rad": None}
        for index in scope.get("attempt_indices", []):
            if type(index) is not int or index < 1 or index in contexts:
                raise ValueError("Invalid or duplicate attempt in insertion batch scopes")
            contexts[index] = {"round_index": scope.get("round_index"), "goal": goal}
    return contexts


def write_indices(output, records, *, compact=False):
    indices = [("samples", records)]
    if not compact:
        indices.extend((("regression", [r for r in records if r["regression_valid"]]),
                        ("success", [r for r in records if r["success_valid"]]),
                        ("unlabeled", [r for r in records if not (r["regression_valid"] or r["success_valid"])])))
    for name, selected in indices:
        with (output / f"{name}.jsonl").open("x") as stream:
            for record in selected:
                stream.write(dumps(record)+"\n")


def write_slot_images(snapshot, recording, directory, output, reference, reference_error):
    """Export geometry-conditioned model inputs without changing the raw observation."""
    views = [("contact", snapshot), ("precontact", snapshot.get("precontact"))]
    selected = {view["image"].get("nearest_available_telemetry_sequence") for _, view in views
                if view and view.get("image")}
    paired, pairing_error = {}, None
    if reference is not None and selected - {None}:
        try:
            manifest = read_json(recording / "manifest.json")
            if str(manifest["camera_serial"]) != str(reference.camera["serial"]):
                raise ValueError("Recording camera serial differs from the empty-gripper reference")
            paired = {row["sequence"]: row for row in lines(recording / "telemetry.jsonl")
                      if row["sequence"] in selected}
        except (OSError, ValueError, KeyError, TypeError) as error:
            pairing_error = str(error)
    for name, view in views:
        if view is None:
            continue
        try:
            if reference_error or pairing_error:
                raise ValueError(reference_error or pairing_error)
            if not view.get("image"):
                raise ValueError("No RGB frame for this observation")
            frame = view["image"]
            feedback = paired.get(frame.get("nearest_available_telemetry_sequence"))
            if not feedback or not feedback["valid_sources"]:
                raise ValueError("No valid telemetry linked to the RGB frame")
            skew = float(feedback["host_monotonic_s"]) - float(frame["host_monotonic_s"])
            if not np.isfinite(skew) or abs(skew) > 1 / reference.camera["fps"]:
                raise ValueError("RGB and pose timestamps differ by more than one camera frame interval")
            crop, mask, info = reference.render(cv2.imread(str(output / frame["path"])),
                                                feedback["actual_flange_pose_m_rad"])
            for field, pixels in (("rgb_path", crop), ("mask_path", mask)):
                path = directory / f"{name}_{field.removesuffix('_path')}.png"
                if not cv2.imwrite(str(path), pixels):
                    raise OSError(f"Could not save {path}")
                info[field] = path.relative_to(output).as_posix()
            view["slot_image"] = {**info, "telemetry_skew_s": skew}
        except (cv2.error, OSError, ValueError, KeyError, TypeError) as error:
            view["slot_image"] = {"status": "unavailable", "reason": str(error)}


def contact_fields(fields):
    channels = {"elapsed_s", "host_unix_s", "phase", "gripper_force_n",
                "gripper_width_m", "gripper_source_unix_s", "gripper_new_feedback"}
    channels.update(f"joint{index}_{suffix}" for index in range(1, 7)
                    for suffix in ("current_a", "torque_nm", "source_unix_s", "new_feedback"))
    return [field for field in fields if field in channels]


def write_blocked_contact(attempt, snapshot, directory, output):
    """Preserve the first perturbed trial's native-rate feedback through the alert."""
    try:
        with (attempt / "samples.csv").open(newline="") as stream:
            reader = csv.DictReader(stream)
            rows = [row for row in reader if row["phase"] in ("descending", "signal_test_detected_hold")
                    and float(row["elapsed_s"]) <= snapshot["elapsed_s"]]
            fields = contact_fields(reader.fieldnames or [])
        if not rows:
            raise ValueError("No descent feedback at or before the first obstruction alert")
        path = directory / "contact_feedback.csv"
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return {"status": "available", "path": path.relative_to(output).as_posix(), "samples": len(rows),
                "alert_elapsed_s": snapshot["elapsed_s"]}
    except (OSError, KeyError, TypeError, ValueError) as error:
        return {"status": "unavailable", "reason": str(error)}


def compact_plane_view(view):
    if not view:
        return None
    fields = ("valid", "image", "host_monotonic_s", "host_unix_s", "source_unix_s",
              "flange_pose_m_rad", "gripper_width_m", "issues")
    return {field: view[field] for field in fields if field in view}


def write_trial_sequence(attempt, snapshot, directory, output, *, contact_only=False):
    """Export the full observed baseline/descent prefix with native source timing."""
    recording = attempt_recording(attempt)
    try:
        end_elapsed = snapshot["elapsed_s"]
        end_mono = snapshot["host_monotonic_s"]
        with (attempt / "samples.csv").open(newline="") as stream:
            reader = csv.DictReader(stream)
            rows = [row for row in reader if float(row["elapsed_s"]) <= end_elapsed]
            fields = reader.fieldnames
        if not rows:
            raise ValueError("No samples at or before the observation")
        start_mono = end_mono + float(rows[0]["elapsed_s"]) - end_elapsed
        precontact = snapshot.get("precontact") or {}
        precontact_mono = (precontact.get("image") or {}).get(
            "host_monotonic_s", precontact.get("host_monotonic_s", start_mono))
        start_mono = min(start_mono, precontact_mono)
        frames = [frame for frame in lines(recording / "images.jsonl")
                  if start_mono <= float(frame["host_monotonic_s"]) <= end_mono]
        times = np.array([float(frame["host_monotonic_s"]) for frame in frames])
        if len(times) < 2 or np.any(np.diff(times) <= 0):
            raise ValueError("Trial RGB sequence is missing or has invalid timestamps")
        fps = float((len(times)-1)/(times[-1]-times[0]))
        with TemporaryDirectory(dir=directory) as folder:
            staging = Path(folder) / "sequence"
            staging.mkdir()
            with (staging / "feedback.csv").open("x", newline="") as stream:
                if contact_only:
                    fields = contact_fields(fields)
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            video = None
            try:
                with (staging / "frames.jsonl").open("x") as stream:
                    for index, frame in enumerate(frames):
                        path = (recording / frame["path"]).resolve()
                        if not path.is_relative_to(recording.resolve()):
                            raise ValueError("RGB frame is outside its recording")
                        pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)
                        if pixels is None:
                            raise ValueError(f"Unreadable RGB frame {frame['path']}")
                        if video is None:
                            shape = pixels.shape
                            video = cv2.VideoWriter(str(staging / "rgb.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                    fps, (shape[1], shape[0]))
                            if not video.isOpened():
                                raise OSError("Could not open trial video encoder")
                        if pixels.shape != shape:
                            raise ValueError("RGB frame dimensions changed during the trial")
                        video.write(pixels)
                        stream.write(dumps({"video_frame": index, "relative_time_s": times[index]-end_mono,
                                            **{key: frame.get(key) for key in (
                                                "host_monotonic_s", "source_frame_number",
                                                "source_timestamp_ms", "phase")}})+"\n")
            finally:
                if video is not None:
                    video.release()
            staging.rename(directory / "sequence")
        relative = (directory / "sequence").relative_to(output)
        return {"status": "available", "video_path": (relative / "rgb.mp4").as_posix(),
                "frame_times_path": (relative / "frames.jsonl").as_posix(),
                "feedback_path": (relative / "feedback.csv").as_posix(), "frames": len(frames),
                "feedback_samples": len(rows), "playback_fps": fps,
                "feedback_channels": "contact_only" if contact_only else "all_recorded",
                "feedback_time_zero_elapsed_s": end_elapsed,
                "scope": "precontact_and_recorded_baseline_through_observation"}
    except (cv2.error, OSError, ValueError, KeyError, TypeError) as error:
        return {"status": "unavailable", "reason": str(error)}


def export_session(source, output):
    """Create a portable derived dataset without mutating raw attempts or labels."""
    source, output = Path(source).resolve(), Path(output).resolve()
    report = read_json(source / "session.json")
    program = report.get("program")
    if program not in ("insertion_teaching", "insertion_torque_collection", "insertion_signal_test"):
        raise ValueError("Expected insertion teaching or insertion diagnostic session")
    diagnostic = program != "insertion_teaching"
    options = report.get("options", {})
    plane_training = options.get("training_adjustment_plane", False)
    compact = options.get("compact_training", False)
    output.mkdir(parents=True, exist_ok=False)
    identity = {"created_at_utc": report.get("created_at_utc", str(source)),
                "slot": report.get("slot"), "aligned_sha256": report.get("aligned_pose", {}).get("sha256")}
    group = report.get("group_id") or hashlib.sha256(dumps(identity).encode()).hexdigest()[:20]
    batch_mode = report.get("collection_mode") == "batch_noise_recovery"
    schema_version = 5 if compact else 4 if plane_training else 3 if batch_mode else 2
    contexts = batch_reference_contexts(source, report) if batch_mode else {}
    goal = session_goal = ({"valid": False, "issues": ["diagnostic_session_has_no_correction_pairs"],
                            "flange_pose_m_rad": None} if diagnostic else confirmed_goal(source, report))
    if not compact:
        atomic_json(output / "reference.json", {**goal, "network_input": False,
            "batch_scopes": contexts if batch_mode else None,
            "pairing_assumption": "same target and unchanged grasp within one loading session; quit if the tube slips"})
    # The final image is optional audit evidence, never part of model input.
    if not compact and goal["valid"] and goal["actual_feedback"].get("captured_at") is not None:
        try:
            recording = attempt_recording(source / "attempts" / f"attempt_{goal['attempt_index']:03d}")
            path, _ = image_before(recording, goal["actual_feedback"]["captured_at"])
            shutil.copy2(path, output / "reference_image.png")
        except (OSError, ValueError, KeyError):
            pass
    window = float(report.get("options", {}).get("observation_window_s", .8))
    if not np.isfinite(window) or window <= 0:
        raise ValueError("Invalid torque observation window")
    slot_reference, slot_reference_error = None, None
    if not compact:
        try:
            slot_reference = SlotReference.load(source, report)
        except (cv2.error, OSError, ValueError, KeyError, TypeError) as error:
            slot_reference_error = f"Empty-gripper slot reference unavailable: {error}"
    records = []
    for folder in sorted((source / "attempts").glob("attempt_*")):
        try:
            metadata = read_json(folder / "metadata.json")
        except (OSError, ValueError):
            metadata = {}
        # A cancelled XY adjustment did not produce a trial input. Keep its raw
        # trace in place; do not fabricate a contact observation.
        if not (folder / "samples.csv").exists():
            continue
        snapshot = observation(folder, metadata, window)
        directory = output / "observations" / folder.name
        directory.mkdir(parents=True)
        image_source = snapshot.pop("_image_source", None)
        if not compact and image_source is not None:
            shutil.copy2(image_source, directory / "image.png")
            snapshot["image"]["path"] = f"observations/{folder.name}/image.png"
        precontact = snapshot.get("precontact")
        if precontact is not None:
            image_source = precontact.pop("_image_source", None)
            if image_source is not None:
                shutil.copy2(image_source, directory / "precontact.png")
                precontact["image"]["path"] = f"observations/{folder.name}/precontact.png"
        if not compact:
            write_slot_images(snapshot, attempt_recording(folder), directory, output, slot_reference, slot_reference_error)
        if options.get("export_trial_sequence"):
            snapshot["sequence"] = write_trial_sequence(folder, snapshot, directory, output, contact_only=plane_training)
        if plane_training and metadata.get("retry_plane_feedback") is not None:
            snapshot["retry_plane"] = retry_plane_observation(
                attempt_recording(folder), metadata["retry_plane_feedback"], options, directory, output)
        slot_views_valid = all(view and view.get("slot_image", {}).get("status") == "registered"
                               for view in (snapshot, precontact))
        if not compact:
            atomic_json(directory / "observation.json", snapshot)
        issues = [] if plane_training else list(snapshot["issues"])
        attempt_index = metadata.get("index")
        valid_index = type(attempt_index) is int and attempt_index >= 1
        if not valid_index:
            issues.append("missing_attempt_metadata")
        if batch_mode:
            context = contexts.get(attempt_index, {})
            goal = context.get("goal", {"valid": False, "issues": ["missing_batch_scope"], "flange_pose_m_rad": None})
            if metadata.get("round_index") != context.get("round_index"):
                issues.append("batch_round_index_mismatch")
        human_success = metadata.get("operator_result") == "success" and metadata.get("physical_success") is True
        inferred_success = (report.get("options", {}).get("auto_seat") is True
                            and metadata.get("seating_basis") == DETECTOR_SEATING
                            and detector_accepts_endpoint(metadata))
        is_success = human_success or inferred_success
        obstruction = None
        obstruction_valid = False
        if plane_training:
            if metadata.get("record_end_reason") == "signal_test_detected":
                obstruction = "blocked"
            elif detector_accepts_endpoint(metadata) or human_success:
                obstruction = "clear"
            plane_issues = adjustment_plane_issues(precontact, options)
            if not precontact or not precontact.get("image") or "accepted_xy_feedback" not in metadata:
                plane_issues.append("missing_accepted_adjustment_plane_view")
            obstruction_valid = obstruction is not None and not plane_issues
            issues.extend(plane_issues)
            if obstruction == "blocked":
                retry = snapshot.get("retry_plane")
                if not retry or not retry["valid"]:
                    issues.append("missing_valid_retry_plane_view")
            elif not is_success:
                issues.append("no_blocked_retry_to_correct")
        if not goal["valid"]:
            issues.append("no_confirmed_success_reference")
        elif is_success and metadata.get("index") != goal["attempt_index"]:
            issues.append("success_reference_attempt_mismatch")
        elif not is_success and valid_index and attempt_index >= goal["attempt_index"]:
            issues.append("observation_not_before_successful_attempt")
        if (is_success and goal["valid"] and snapshot.get("host_monotonic_s") is not None
                and snapshot["host_monotonic_s"] > goal["actual_feedback"]["captured_at"]):
            issues.append("success_observation_after_confirmation")
        if not plane_training:
            expected = float(options.get("grip_width_m", .007))
            for name, view in (("observation", snapshot), ("precontact", precontact or {})):
                width = view.get("gripper_width_m")
                if width is not None and abs(width - expected) > .001:
                    issues.append(f"{name}_grasp_width_changed")
        usable = not issues and (obstruction_valid if plane_training else snapshot["valid"]) and goal["valid"]
        valid, success_valid = usable and not is_success, usable and is_success
        target = (goal["adjustment_plane_xy_m"] if plane_training else goal["flange_pose_m_rad"][:2]) if valid else None
        origin = snapshot.get("retry_plane") if plane_training else snapshot
        delta = (np.asarray(target)-np.asarray(origin["flange_pose_m_rad"][:2])).tolist() if valid else None
        record = {"schema_version": schema_version, "sample_id": f"{group}_{folder.name}", "group_id": group,
            "source_session": str(source), "attempt_index": metadata.get("index"), "slot": report.get("slot"),
            "observation_path": f"observations/{folder.name}/observation.json", "input": snapshot,
            "regression_valid": bool(valid), "delta_xy_m": delta, "target_xy_m": target,
            "sample_kind": ("detector_inferred_success" if inferred_success
                            else "confirmed_success" if human_success else "correction_candidate"),
            "success_valid": bool(success_valid), "slot_views_valid": slot_views_valid,
            "reference_basis": goal.get("basis"),
            "reference_attempt_index": goal.get("attempt_index"), "invalid_reasons": issues,
            "round_index": metadata.get("round_index"), "trial_role": metadata.get("trial_role"),
            "physical_success": metadata.get("physical_success"),
            "operator_result": metadata.get("operator_result"),
            "operator_label": metadata.get("operator_label"),
            "detector_result": metadata.get("obstruction_detection", {}).get("result"),
            "classification_note": "Alert/retry is not a human-confirmed failure label"}
        if plane_training:
            record.update(obstruction_outcome=obstruction, obstruction_valid=obstruction_valid,
                          nominal_adjustment_z_m=options["xy_adjust_flange_z_m"],
                          xy_label_basis="successful_trial_start_minus_retry_plane")
        if compact:
            record.pop("source_session")
            record.pop("observation_path")
            signal_test = metadata.get("insertion_signal_test", {})
            target_pose = metadata.get("descent_target_flange_pose_m_rad")
            observed_pose = snapshot.get("flange_pose_m_rad")
            record["descent_audit"] = {
                "end_reason": metadata.get("record_end_reason"),
                "target_flange_z_m": target_pose[2] if target_pose else options.get("end_flange_z_m"),
                "observed_flange_z_m": observed_pose[2] if observed_pose else None,
                "observation_basis": snapshot.get("selection_basis"),
                "stop_sources": signal_test.get("stop_sources", []),
                "first_alerts": signal_test.get("first_alerts", {}),
            }
            record["input"] = {"precontact": compact_plane_view(precontact)}
            if snapshot.get("retry_plane"):
                record["input"]["retry_plane"] = compact_plane_view(snapshot["retry_plane"])
            if obstruction == "blocked":
                record["input"]["contact_feedback"] = write_blocked_contact(folder, snapshot, directory, output)
        if report.get("raw_recording"):
            record["raw_attempt"] = f"attempts/{folder.name}"
            record["predecessor_attempt_index"] = metadata.get("predecessor_attempt_index")
            record["trial_origin"] = metadata.get("trial_origin")
            handoff = report.get("placement_handoff")
            if handoff and attempt_index == report.get("successful_attempt"):
                record["post_release_outcome"] = {
                    key: handoff[key] for key in ("correct_cell", "press_execution", "final_seating")
                    if key in handoff
                }
        records.append(record)
    write_indices(output, records, compact=compact)
    pairs = []
    by_index = {row["attempt_index"]: row for row in records}
    for round_ in report.get("batch", {}).get("rounds", []) if batch_mode else []:
        noisy = by_index.get(round_.get("noise_attempt_index"))
        recovery = by_index.get(round_.get("reference_attempt_index"))
        pairs.append({"pair_id": f"{group}_round_{round_['round_index']:03d}", "group_id": group,
            "round_index": round_["round_index"], "noise_sample_id": noisy["sample_id"] if noisy else None,
            "recovery_sample_id": recovery["sample_id"] if recovery else None,
            "valid": bool(noisy and recovery and noisy["regression_valid"] and recovery["success_valid"]
                          and noisy["reference_attempt_index"] == recovery["attempt_index"])})
    with (output / "pairs.jsonl").open("x") as stream:
        for pair in pairs:
            stream.write(dumps(pair)+"\n")
    goals = [context["goal"] for context in contexts.values()] if batch_mode else [session_goal]
    summary = {"status": "completed", "group_id": group, "source_session": str(source),
        "output": str(output), "samples": len(records),
        "regression_samples": sum(r["regression_valid"] for r in records),
        "schema_version": schema_version, "success_samples": sum(r["success_valid"] for r in records),
        "pairs": len(pairs), "valid_pairs": sum(pair["valid"] for pair in pairs),
        "sequence_samples": sum(r["input"].get("sequence", {}).get("status") == "available" for r in records),
        "registered_views": sum(view.get("slot_image", {}).get("status") == "registered"
                                for record in records for view in (record["input"], record["input"].get("precontact"))
                                if view is not None),
        "samples_with_both_slot_views": sum(r["slot_views_valid"] for r in records),
        "regression_samples_with_both_slot_views": sum(r["slot_views_valid"] and r["regression_valid"] for r in records),
        "slot_reference_sources": slot_reference.sources if slot_reference is not None else None,
        "slot_reference_error": slot_reference_error,
        "unlabeled_samples": sum(not (r["regression_valid"] or r["success_valid"]) for r in records),
        "invalid_reasons": dict(Counter(reason for r in records for reason in r["invalid_reasons"])),
        "split_unit": "group_id", "target_unit": "metres", "target_frame": "base",
        "reference_valid": any(goal["valid"] for goal in goals),
        "reference_issues": sorted({issue for goal in goals for issue in goal["issues"]}),
        "training_inputs": ["input.precontact.image.path", "input.precontact.flange_pose_m_rad",
                            "input.precontact.joint_rad", "input.image.path", "input.torque_history",
                            "input.flange_pose_m_rad", "input.joint_rad"],
        "sequence_inputs": ["input.sequence.video_path", "input.sequence.frame_times_path",
                            "input.sequence.feedback_path"] if report.get("options", {}).get("export_trial_sequence") else [],
        "slot_image_inputs": ["input.precontact.slot_image.rgb_path", "input.precontact.slot_image.mask_path",
                              "input.slot_image.rgb_path", "input.slot_image.mask_path"],
        "meaning": "Regression offsets and human-confirmed successes have separate indices; null is never zero"}
    if plane_training:
        summary.update(
            training_inputs=[f"input.retry_plane.{name}" for name in (
                "image.path", "flange_pose_m_rad", "gripper_width_m")],
            obstruction_inputs=[f"input.precontact.{name}" for name in (
                "image.path", "flange_pose_m_rad", "gripper_width_m")],
            sequence_inputs=["input.sequence.feedback_path"],
            slot_image_inputs=["input.precontact.slot_image.rgb_path", "input.precontact.slot_image.mask_path"],
            obstruction_counts=dict(Counter(r["obstruction_outcome"] for r in records if r["obstruction_valid"])),
            nominal_adjustment_z_m=options["xy_adjust_flange_z_m"])
    if compact:
        noise = next((r for r in records if r["trial_role"] == "noise"), None)
        complete = bool(noise and noise["obstruction_valid"] and summary["success_samples"]
                        and (noise["obstruction_outcome"] != "blocked"
                             or noise["regression_valid"]
                             and noise["input"]["contact_feedback"]["status"] == "available"))
        if options.get("trial_origin") == "routine":
            complete = bool(summary["success_samples"])
        summary.pop("source_session")
        summary.update(retention_ready=complete, compact=True, source_slot=report.get("source_slot"),
                       target_slot=report.get("slot"), slot_image_inputs=[],
                       sequence_inputs=["input.contact_feedback.path"])
    if report.get("raw_recording"):
        summary["raw_group"] = {"session": str(source), "session_id": report.get("session_id"),
                                "streams": str((source / report["raw_recording"]).resolve()),
                                "placement_handoff": report.get("placement_handoff"),
                                "trial_origin": report.get("trial_origin")}
    atomic_json(output / "manifest.json", summary)
    return summary


def export_sessions(sessions, output):
    """Aggregate sessions; all attempts sharing a goal retain one split group."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    records, groups, pairs = [], set(), []
    summaries = []
    for index, session in enumerate(sessions, 1):
        prefix = f"sessions/{index:04d}"
        summary = export_session(session, output / prefix)
        if summary["group_id"] in groups:
            raise ValueError("Duplicate loading session: cannot duplicate it across dataset splits")
        groups.add(summary["group_id"])
        summaries.append(summary)
        pairs.extend(lines(output / prefix / "pairs.jsonl"))
        for record in lines(output / prefix / "samples.jsonl"):
            if "observation_path" in record:
                record["observation_path"] = prefix+"/"+record["observation_path"]
            contact = record["input"].get("contact_feedback", {})
            if contact.get("path") is not None:
                contact["path"] = prefix+"/"+contact["path"]
            sequence = record["input"].get("sequence", {})
            for field in ("video_path", "frame_times_path", "feedback_path"):
                if field in sequence:
                    sequence[field] = prefix+"/"+sequence[field]
            for view in (record["input"], record["input"].get("precontact"), record["input"].get("retry_plane")):
                if view is None:
                    continue
                if view.get("image") is not None:
                    view["image"]["path"] = prefix+"/"+view["image"]["path"]
                slot_image = view.get("slot_image", {})
                for field in ("rgb_path", "mask_path"):
                    if field in slot_image:
                        slot_image[field] = prefix+"/"+slot_image[field]
            records.append(record)
    write_indices(output, records)
    with (output / "pairs.jsonl").open("x") as stream:
        for pair in pairs:
            stream.write(dumps(pair)+"\n")
    manifest = {"schema_version": max((s["schema_version"] for s in summaries), default=2),
                "status": "completed", "sessions": summaries, "split_unit": "group_id",
                "pairs": len(pairs), "valid_pairs": sum(pair["valid"] for pair in pairs),
                "sequence_samples": sum(s["sequence_samples"] for s in summaries),
                "samples": len(records), "regression_samples": sum(r["regression_valid"] for r in records),
                "success_samples": sum(r["success_valid"] for r in records),
                "registered_views": sum(s["registered_views"] for s in summaries),
                "samples_with_both_slot_views": sum(s["samples_with_both_slot_views"] for s in summaries),
                "regression_samples_with_both_slot_views": sum(s["regression_samples_with_both_slot_views"] for s in summaries),
                "unlabeled_samples": sum(not (r["regression_valid"] or r["success_valid"]) for r in records)}
    atomic_json(output / "manifest.json", manifest)
    return manifest
