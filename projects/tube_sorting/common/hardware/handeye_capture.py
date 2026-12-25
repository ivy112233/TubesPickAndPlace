"""Read-only Piper flange feedback paired with a stationary wrist RGB frame."""

from datetime import datetime, timezone
from contextlib import contextmanager
import json
from pathlib import Path
import time

import cv2
import numpy as np

from tube_sorting.common.calibration.camera.marker import rack_marker
from tube_sorting.common.calibration.camera.targets import detect_target, draw_target_axes, load_target
from tube_sorting.common.calibration.camera.records import (
    BASE_FRAME, CAMERA_FRAME, END_FRAME, file_reference, stationary_pair,
)
from tube_sorting.common.calibration.camera.transforms import from_pose, pose_distance
from tube_sorting.common.vision.observation.capture import color_intrinsics
from ..recording.storage import atomic_json


def read_feedback(robot):
    """Read actual flange, never a configured TCP or commanded setpoint."""
    joint, flange = robot.get_joint_angles(), robot.get_flange_pose()
    if joint is None or flange is None:
        return None
    q, pose = np.asarray(joint.msg, float).copy(), np.asarray(flange.msg, float).copy()
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("Invalid joint feedback")
    transform = from_pose(pose)
    predicted = from_pose(robot.fk(q.tolist()))
    position_error, angle_error = pose_distance(transform, predicted)
    if position_error > .005 or angle_error > .03:
        raise ValueError("Actual flange feedback is not FK-consistent")
    return {"joint_rad": q.tolist(), "flange_pose_m_rad": pose.tolist(),
            "joint_source_timestamp_s": float(joint.timestamp),
            "flange_source_timestamp_s": float(flange.timestamp),
            "host_monotonic_s": time.monotonic(), "host_unix_s": time.time()}


class CaptureCancelled(Exception):
    """The operator closed the preview during an unfinished sample."""


def acquire_pair(robot, camera, *, timeout_s=6., on_frame=None, cancel_event=None):
    """Bracket an RGB sample by fresh, stationary feedback; no motion calls."""
    deadline = time.monotonic() + timeout_s
    feedback, image = [], None
    last_error = None
    while time.monotonic() < deadline:
        if cancel_event is not None and cancel_event.is_set():
            raise CaptureCancelled("Capture cancelled")
        try:
            item = read_feedback(robot)
        except ValueError as error:
            if feedback:
                raise
            # The SDK may expose initialized zeros immediately after connect.
            last_error, item = error, None
        if item is not None:
            if not feedback or all(item[key] > feedback[-1][key] for key in (
                "joint_source_timestamp_s", "flange_source_timestamp_s",
            )):
                feedback.append(item)
        # Keep draining RGB so the chosen frame is inside the static window.
        frame = camera.capture()
        if on_frame is not None:
            on_frame(frame)
        if cancel_event is not None and cancel_event.is_set():
            raise CaptureCancelled("Capture cancelled")
        if feedback:
            elapsed = time.monotonic() - feedback[0]["host_monotonic_s"]
            if image is None and elapsed >= .35:
                image = frame
            if image is not None and elapsed >= .8 and len(feedback) >= 8:
                transform, quality = stationary_pair(feedback, image.timestamp)
                return image, feedback, transform, quality
        time.sleep(.01)
    raise ValueError(f"No fresh stationary image/flange pair within capture timeout: {last_error}")


def acquire_settled_pair(robot, camera, *, timeout_s=10., check=lambda: None,
                         window_s=.8, max_joint_span_rad=.002):
    """Roll a fresh stationary window after motion, without waiting for target arrival."""
    if not np.isfinite(window_s) or window_s < .2:
        raise ValueError("Capture window must be at least 0.2 seconds")
    minimum_samples = 4 if window_s < .6 else 8
    minimum_duration = min(.6, window_s)
    policy = {"minimum_duration_s": minimum_duration, "minimum_samples": minimum_samples,
              "max_joint_span_rad": max_joint_span_rad}
    deadline = time.monotonic() + timeout_s
    feedback, frames = [], []
    last_error = None
    while time.monotonic() < deadline:
        check()
        item = read_feedback(robot)
        if item is not None:
            for key in ("joint_source_timestamp_s", "flange_source_timestamp_s"):
                age = item["host_unix_s"] - item[key]
                if not -.02 <= age <= .25:
                    raise ValueError("Stale CAN feedback while waiting for stationary image")
                if feedback and item[key] < feedback[-1][key]:
                    raise ValueError("Regressing CAN feedback while waiting for stationary image")
            if not feedback or all(item[key] > feedback[-1][key] for key in (
                    "joint_source_timestamp_s", "flange_source_timestamp_s")):
                feedback.append(item)
        frame = camera.capture()
        check()
        frames.append(frame)
        cutoff = time.monotonic() - (window_s + .2)
        feedback = [row for row in feedback if row["host_monotonic_s"] >= cutoff]
        frames = [row for row in frames if row.timestamp >= cutoff]
        if window_s < .6 and feedback:
            # Keep the shortest tail spanning the requested short window,
            # rather than requiring the entire drain buffer to be still.
            # Use the same subtraction as the duration test below at exact frame periods.
            end = feedback[-1]["host_monotonic_s"]
            starts = [index for index, row in enumerate(feedback)
                      if end - row["host_monotonic_s"] >= window_s]
            if starts:
                feedback = feedback[starts[-1]:]
        if len(feedback) >= minimum_samples and feedback[-1]["host_monotonic_s"] - feedback[0]["host_monotonic_s"] >= window_s:
            middle = (feedback[0]["host_monotonic_s"] + feedback[-1]["host_monotonic_s"]) / 2
            image = min(frames, key=lambda row: abs(row.timestamp - middle))
            try:
                transform, quality = stationary_pair(feedback, image.timestamp, **policy)
                quality["stationary_policy"] = policy
                return image, feedback, transform, quality
            except ValueError as error:
                last_error = error
        time.sleep(.01)
    raise ValueError(f"Arm did not provide a fresh stationary image window: {last_error}")


@contextmanager
def handeye_devices(config, *, target_config=None, target=None):
    """Own one wrist stream and read-only CAN connection for the entire UI."""
    from .ownership import DeviceLease
    from .piper_driver import PiperHardware
    from .realsense_driver import WristCamera

    if (config["arm"]["model"], config["arm"]["firmware"]) != ("piper_x", "v189"):
        raise ValueError("This capture adapter requires Piper X / v189")
    if target is None:
        target = load_target(target_config)
    settings = config["camera"]
    names = ["serial", "width", "height", "fps", "warmup_frames", "start_attempts",
             "frame_timeout_ms", "start_retry_delay_s", "auto_exposure", "exposure", "gain"]
    lease, camera, hardware = DeviceLease(config), None, None
    try:
        camera = WristCamera(**{name: settings[name] for name in names if name in settings},
                             expected_model="D435", role="wrist", with_depth=False)
        camera.start()
        hardware = PiperHardware(channel=config["arm"]["channel"], with_gripper=False)
        hardware.connect()
        # Do not call enable, reset, set_motion_mode, move_*, or gripper methods.
        yield hardware.robot, camera, target
    finally:
        try:
            if hardware is not None:
                hardware.disconnect()
        finally:
            try:
                if camera is not None:
                    camera.stop()
            finally:
                lease.close()


def write_sample(config, output, image, feedback, transform, quality, intrinsics, observation):
    """Write an already checked pair into a new directory; sample.json is last."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    image_path, camera_path = output / "wrist_original.png", output / "camera_intrinsics.json"
    if not cv2.imwrite(str(image_path), image.color):
        raise OSError("Could not save calibration image")
    atomic_json(camera_path, intrinsics)
    image_ref, camera_ref = file_reference(image_path), file_reference(camera_path)
    image_ref["path"], camera_ref["path"] = image_path.name, camera_path.name
    joint = observation.get("kind") == "joint_rack_pose"
    board = not joint and observation["target"].get("type") == "asymmetric_circles"
    observation_key = "rack_pose" if joint else "target_observation" if board else "marker"
    sample = {
        "schema_version": 2 if board else 1,
        "kind": "rack_observation" if joint else "eye_in_hand_sample",
        "frames": {"base": BASE_FRAME, "end": END_FRAME, "camera": CAMERA_FRAME},
        "image": image_ref, "camera": camera_ref,
        "image_host_monotonic_s": image.timestamp,
        "image_frame_number": image.source_frame_number,
        "image_device_timestamp_ms": image.source_timestamp_ms,
        "T_base_flange": transform.tolist(),
        observation_key: observation,
        "feedback": feedback, "quality": quality,
        "arm": {key: config["arm"][key] for key in ("model", "firmware", "channel")},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if joint:
        from tube_sorting.common.calibration.camera.rack_pose import draw_rack_axes
        sample["geometry"] = file_reference(config.path(config["observation"]["rack_geometry_path"]))
        overlay = draw_rack_axes(image.color, intrinsics, observation)
    else:
        overlay = draw_target_axes(image.color, intrinsics, observation)
    overlay_name = "rack_overlay.png" if joint else "target_overlay.png" if board else "marker_overlay.png"
    if not cv2.imwrite(str(output / overlay_name), overlay):
        raise OSError("Could not save target overlay")
    atomic_json(output / "sample.json", sample)
    return {"sample": str(output / "sample.json"), "quality": quality,
            "target_reprojection_rms_px": observation["reprojection_rms_px"]}


def capture_handeye(config, output, *, target_config=None):
    """Capture the independent circle board with actual flange feedback."""
    return _capture_target(config, output, load_target(target_config))


def capture_rack_observation(config, output, *, marker_id=4):
    """Pair rack ArUco with actual feedback for later occupancy/base projection."""
    geometry_path = config.path(config["observation"]["rack_geometry_path"])
    rack = json.loads(geometry_path.read_text())["racks"]["1"]
    target, _ = rack_marker(rack, marker_id)
    return _capture_target(config, output, target)


def capture_joint_rack_observation(config, output, *, required_ids=(4, 3)):
    """Read one stationary joint-rack pair without enabling or moving the arm."""
    from tube_sorting.common.calibration.camera.rack_pose import detect_rack_pose, rack_model

    if Path(output).exists():
        raise FileExistsError(f"Use a new observation directory: {output}")
    geometry = json.loads(config.path(config["observation"]["rack_geometry_path"]).read_text())
    rack_model(geometry, required_ids)
    target, _ = rack_marker(geometry["racks"]["1"], required_ids[0])
    with handeye_devices(config, target=target) as (robot, camera, _):
        image, feedback, transform, quality = acquire_pair(robot, camera)
        intrinsics = color_intrinsics(camera, image, config["camera"])
        try:
            pose = detect_rack_pose(image.color, intrinsics, geometry, required_ids)
        except ValueError:
            from tube_sorting.common.vision.observation.target_projection import save_current_pair
            save_current_pair(config, output, image, feedback, transform, quality, intrinsics)
            raise
        return write_sample(config, output, image, feedback, transform, quality, intrinsics, pose)


def _capture_target(config, output, target):
    """Create one immutable pair; connect/disconnect never enables the arm."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new sample directory: {output}")
    with handeye_devices(config, target=target) as (robot, camera, target):
        image, feedback, transform, quality = acquire_pair(robot, camera)
        intrinsics = color_intrinsics(camera, image, config["camera"])
        observation = detect_target(image.color, intrinsics, target)
        return write_sample(config, output, image, feedback, transform, quality,
                            intrinsics, observation)
