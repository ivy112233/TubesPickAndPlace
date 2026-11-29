"""Measured height projection and guarded, vertical-only placement descent."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .execution_hooks import current_execution_hooks, emit_global_preview, emit_preview
from .kinematics import rotation_error_rad
from .perception import ROW_LABELS
from .pixel_placement import ROW_TOLERANCE_PX
from .entry_geometry import prepare_entry_reference
from .side_place_servo import (
    _observe_side_tip_box,
    _side_stationary_summary,
    detect_wrist_column,
    draw_side_overlay,
    draw_wrist_column_overlay,
    project_side_row_band,
    project_side_slot,
    _wrist_column_detection_config,
)


def entry_settings(config):
    """Return the optional placement-entry guard settings."""
    return config.get("side_camera", {}).get("servo", {}).get("entry_projection", {})


def _cancel():
    hooks = current_execution_hooks()
    if hooks is not None:
        hooks.check_cancelled()


def _save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _pose(hardware):
    pose = np.asarray(hardware.snapshot().tcp_pose, dtype=float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise RuntimeError("entry check requires finite six-axis TCP feedback")
    return pose.copy()


def _fresh_frame(camera, camera_config, role):
    """Require a fresh, unique host-timestamped frame from the owned camera."""
    _cancel()
    frame = camera.capture()
    stamp = getattr(frame, "timestamp", None)
    number = getattr(frame, "source_frame_number", None)
    previous_stamp = getattr(camera, "_entry_previous_stamp", None)
    previous_number = getattr(camera, "_entry_previous_number", None)
    if (stamp is None or not np.isfinite(stamp)
            or not 0 <= time.monotonic() - stamp <= 0.25):
        raise RuntimeError(f"entry check received a stale {role} frame")
    if (previous_stamp is not None and stamp <= previous_stamp
            or number is not None and number == previous_number):
        raise RuntimeError(f"entry check reused a {role} source frame")
    camera._entry_previous_stamp = stamp
    camera._entry_previous_number = number
    expected = (int(camera_config["height"]), int(camera_config["width"]), 3)
    if frame.color.shape != expected:
        raise RuntimeError(f"entry check received a changed {role} image profile")
    return frame


def move_vertical(hardware, target, arm_config, label):
    """Require actual feedback to confirm a fixed-XY, fixed-RPY vertical move."""
    _cancel()
    before = _pose(hardware)
    target = np.asarray(target, dtype=float)
    if not np.isfinite(target).all() or target.shape != (6,):
        raise RuntimeError("invalid entry descent pose")
    if np.linalg.norm(target[:2] - before[:2]) > 0.0006:
        raise RuntimeError("guarded placement refuses lateral motion during descent")
    if rotation_error_rad(before[3:], target[3:]) > 0.02:
        raise RuntimeError("guarded placement refuses rotation during descent")
    hardware.move_to_tcp_target(
        target, min(float(arm_config["motion_position_tolerance_m"]), 0.0008),
        float(arm_config["motion_timeout_s"]),
        stable_delta_m=float(arm_config["motion_stable_delta_m"]),
        orientation_tolerance_rad=min(float(arm_config["motion_orientation_tolerance_rad"]), 0.02),
        completion_fraction=float(arm_config["motion_completion_fraction"]),
        label=label, linear=True,
    )
    _cancel()
    after = _pose(hardware)
    if (
        np.linalg.norm(after[:2] - before[:2]) > 0.0006
        or abs(after[2] - target[2]) > 0.0008
        or rotation_error_rad(after[3:], before[3:]) > 0.02
    ):
        raise RuntimeError("entry vertical motion feedback exceeded XY/Z/RPY bounds")
    return after


def capture_side_entry(camera, config, box_id, slot, directory, state, lines=None,
                       runtime_servo=None, captured_frames=None):
    """Save new raw side frames and require stable independent tube geometry."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    side = config["side_camera"]
    target, axis = project_side_slot(config, box_id, slot)
    band = project_side_row_band(config, box_id, slot[0])
    rack = tuple(project_side_row_band(config, box_id, row) for row in ("K", "A"))
    observations, diagnostics = [], []
    frames = captured_frames if captured_frames is not None else [
        _fresh_frame(camera, side, "D415") for _ in range(3)
    ]
    failures = []
    for index, frame in enumerate(frames):
        _cancel()
        image = frame.color
        cv2.imwrite(str(directory / f"{state}_side_{index+1:02d}_raw.png"), image)
        geometry = {}
        servo = dict(side["servo"], _placement_diagnostics=geometry)
        servo.update(runtime_servo or {})
        try:
            observation = _observe_side_tip_box(
                image, target, axis, band, rack, ROW_LABELS.index(slot[0]), servo, lines,
            )
        except RuntimeError as error:
            failures.append({"index": index, "reason": str(error), "geometry": geometry})
            continue
        overlay = draw_side_overlay(image, observation, box_id, slot, state)
        cv2.imwrite(str(directory / f"{state}_side_{index+1:02d}_overlay.png"), overlay)
        emit_global_preview(overlay)
        observations.append(observation)
        diagnostics.append({
            "observation": asdict(observation), "geometry": geometry,
            "frame_index": index,
            "timestamp": frame.timestamp,
            "source_frame_number": getattr(frame, "source_frame_number", None),
        })
    if len(observations) < 2:
        _save(directory / f"{state}_side.json", {"samples": diagnostics, "failures": failures})
        raise RuntimeError("entry D415 needs at least two independent tube measurements")
    summary = _side_stationary_summary(observations, 1.5)
    summary["measured_frames"] = len(observations)
    _save(directory / f"{state}_side.json", {
        "samples": diagnostics, "summary": summary, "failures": failures,
    })
    if not summary["stable"]:
        raise RuntimeError("entry D415 geometry did not remain stable across three frames")
    # Releasing or taking a next step requires the latest raw frame itself to
    # contain the held tube. Two earlier reads cannot authorize blind motion.
    if diagnostics[-1]["frame_index"] != len(frames) - 1:
        raise RuntimeError("entry D415 latest frame did not measure the held tube")
    # The stable batch establishes consensus; the latest direct measurement
    # establishes the current clearance and the next Z prediction.
    return observations[-1], diagnostics[-1]["geometry"]


def _capture_entry_pairs(side_camera, wrist_camera, config):
    """Capture both owned cameras concurrently, with bounded host-clock skew."""
    side_frames, wrist_frames = [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(3):
            _cancel()
            side = pool.submit(_fresh_frame, side_camera, config["side_camera"], "D415")
            wrist = pool.submit(_fresh_frame, wrist_camera, config["camera"], "D435")
            side_frame, wrist_frame = side.result(), wrist.result()
            _cancel()
            if abs(side_frame.timestamp - wrist_frame.timestamp) > 0.10:
                raise RuntimeError("entry dual-camera frames exceeded 100 ms pairing skew")
            side_frames.append(side_frame)
            wrist_frames.append(wrist_frame)
    return side_frames, wrist_frames


def fit_vertical_projection(samples, plane_y, settings):
    """Fit the tube's observed vertical image path from actual raised TCP poses."""
    values = np.asarray(samples, dtype=float)
    if values.shape != (3, 4) or not np.isfinite(values).all():
        raise RuntimeError("entry height calibration needs three finite observations")
    z, x, y, width = values.T
    if np.ptp(z) < 0.006 or np.any(np.diff(z) < 0.002):
        raise RuntimeError("entry height calibration has insufficient actual Z motion")
    z_centered = z - z.mean()
    dy_dz, y0 = np.polyfit(z_centered, y, 1)
    dx_dz, x0 = np.polyfit(z_centered, x, 1)
    dw_dz, _ = np.polyfit(z_centered, width, 1)
    residual = max(
        float(np.max(np.abs(y - (dy_dz * z_centered + y0)))),
        float(np.max(np.abs(x - (dx_dz * z_centered + x0)))),
    )
    minimum_response = float(settings.get("minimum_z_response_px_per_m", 800.0))
    if not minimum_response <= abs(dy_dz) <= 15000 or residual > 1.2:
        raise RuntimeError("entry height projection lacks a stable measured Z response")
    # A straight world Z trajectory projects to an image line. Fit that line
    # directly; y(Z) is only a local speed predictor under perspective.
    centered_xy = np.column_stack((y-y.mean(), x-x.mean()))
    direction = np.linalg.svd(centered_xy, full_matrices=False)[2][0]
    slope = float(direction[1]/direction[0])
    if np.any(np.abs(np.diff(y)) < 1.0):
        raise RuntimeError("entry Z probe lacks independently resolved image steps")
    slope_pairs = np.diff(x) / np.diff(y)
    slope_uncertainty = float(np.max(np.abs(slope_pairs - slope)))
    if (not np.isfinite([slope, slope_uncertainty]).all()
            or abs(slope) > 0.8 or slope_uncertainty > 0.10):
        raise RuntimeError("entry height projection has inconsistent vertical directions")
    dz_to_plane = (float(plane_y) - y[0]) / dy_dz
    if not -0.060 <= dz_to_plane < -0.003:
        raise RuntimeError("entry slot plane is inconsistent with measured vertical projection")
    divider_half_width = float(settings.get("divider_half_width_px", 2.0))
    if not np.isfinite(divider_half_width) or not 1.0 <= divider_half_width <= 4.0:
        raise RuntimeError("entry divider half width must be 1..4 px")
    return {
        "plane_y_px": float(plane_y), "dx_dy": slope,
        "width_dx_dy": float(dw_dz / dy_dz), "dy_dz_px_per_m": float(dy_dz),
        "uncertainty_px": max(0.5, residual) + abs(slope) * 2.0,
        "slope_uncertainty": slope_uncertainty,
        "divider_half_width_px": divider_half_width,
        "samples": values.tolist(), "reference_tcp_z_m": float(z[0]),
        "estimated_plane_tcp_z_m": float(z[0] + dz_to_plane),
    }


def calibrate_entry_projection(hardware, camera, config, arm_config, box_id, slot, directory):
    """Probe upwards only, then return to the same safe servo pose."""
    settings = entry_settings(config)
    servo = config["side_camera"]["servo"]
    servo["_entry_descent_verified"] = False
    prepare_entry_reference(config, box_id, slot)
    probe = float(settings.get("upward_probe_m", 0.008))
    if not 0.006 <= probe <= 0.012:
        raise RuntimeError("entry upward Z probe must be 6..12 mm")
    speed = int(settings.get("descent_speed_percent", 5))
    if not 1 <= speed <= 10:
        raise RuntimeError("entry Z probe speed must be 1..10 percent")
    hardware.robot.set_speed_percent(speed)
    start = _pose(hardware)
    if rotation_error_rad(start[3:], [np.pi, 0, start[5]]) > 0.02:
        raise RuntimeError("entry Z probe requires a vertical held tube pose")
    samples = []
    servo.pop("_entry_slot_lines", None)
    reference_lines = None  # A previous task/slot must never seed this probe.
    for index, dz in enumerate((0.0, probe / 2, probe)):
        if index:
            target = start.copy()
            target[2] += dz
            move_vertical(hardware, target, arm_config, "entry upward height probe")
        runtime = {}
        if samples:
            # The first move has no Z response yet. Bound it by the validated
            # maximum; the second move uses the actual response of move one.
            y_previous = samples[-1][2]
            dz_actual = _pose(hardware)[2] - samples[-1][0]
            if len(samples) > 1:
                response = (samples[-1][2] - samples[0][2]) / (
                    samples[-1][0] - samples[0][0]
                )
                expected = y_previous + response * dz_actual
                y_range = [expected - 5, expected + 5]
            else:
                maximum = abs(dz_actual) * 15000 + 5
                y_range = [y_previous - maximum, y_previous + maximum]
            runtime = {
                "_entry_tip_y_range_px": [
                    max(12, y_range[0]),
                    min(int(config["side_camera"]["height"]) - 5, y_range[1]),
                ],
                "_temporal_tube_center_x": samples[-1][1],
            }
        observation, _ = capture_side_entry(
            camera, config, box_id, slot, directory, f"height_probe_{index}", reference_lines,
            runtime_servo=runtime,
        )
        reference_lines = observation.slot_divider_lines
        actual = _pose(hardware)
        if np.linalg.norm(actual[:2] - start[:2]) > 0.0006:
            raise RuntimeError("entry Z probe moved laterally")
        width = observation.tip_edges_x[1] - observation.tip_edges_x[0]
        samples.append([actual[2], *observation.tube_center, width])
    plane_y = float(project_side_slot(config, box_id, slot)[0][1])
    if observation.entry_gate_line is not None:
        a, b, c = observation.entry_gate_line
        plane_y = float(-(a*samples[0][1]+c)/b)
    projection = fit_vertical_projection(samples, plane_y, settings)
    move_vertical(hardware, start, arm_config, "entry return to servo height")
    returned, _ = capture_side_entry(
        camera, config, box_id, slot, directory, "height_probe_return", reference_lines,
    )
    if np.linalg.norm(np.asarray(returned.tube_center) - samples[0][1:3]) > 1.5:
        raise RuntimeError("entry Z probe failed its image return-closure check")
    _save(Path(directory) / "entry_projection.json", projection)
    return projection


def update_descent_response(projection, samples):
    """Update the local y(Z) predictor from real descending feedback only."""
    if len(samples) < 3:
        return
    data = np.asarray(samples[-4:], float)
    z, y = data[:, 0], data[:, 2]
    if np.ptp(z) < .002:
        return
    response, intercept = np.polyfit(z-z.mean(), y, 1)
    previous = float(projection["dy_dz_px_per_m"])
    original = float(projection.setdefault("probe_dy_dz_px_per_m", previous))
    residual = float(np.max(np.abs(y-(response*(z-z.mean())+intercept))))
    if response*original <= 0 or not .5 <= abs(response/original) <= 2 or residual > 1.5:
        raise RuntimeError("entry descending Z response is inconsistent with the held tube")
    projection["dy_dz_px_per_m"] = float(.35*previous+.65*response)
    projection["local_z_fit_residual_px"] = residual


def require_clearance(observation, settings):
    """Center convergence alone cannot authorize a near-width-limit insertion."""
    details = observation.entry_projection
    if not details or not np.isfinite(details["clearance_px"]):
        raise RuntimeError("entry clearance lacks measured height projection")
    margin = float(settings.get("minimum_clearance_px", 1.0))
    if not np.isfinite(margin) or margin < 0.5:
        raise RuntimeError("entry clearance margin must be at least 0.5 px")
    if details["clearance_px"] < margin:
        raise RuntimeError(
            "entry side clearance is insufficient after uncertainty: "
            f"{details['clearance_px']:.2f}/{margin:.2f}px; keeping tube clamped"
        )


def guarded_entry_descent(hardware, side_camera, wrist_camera, config, perception_config,
                          box_id, slot, arm_config, release_tcp, directory):
    """Descend in bounded steps, checking geometry before every step and release."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    settings = entry_settings(config)
    config["side_camera"]["servo"]["_entry_descent_verified"] = False
    step = float(settings.get("descent_step_m", 0.002))
    speed = int(settings.get("descent_speed_percent", 5))
    if not 0.0005 <= step <= 0.003 or not 1 <= speed <= 10:
        raise RuntimeError("invalid guarded placement descent step or speed")
    row_tolerance, column_tolerance = config["side_camera"]["servo"].get(
        "_entry_axis_tolerances_px", [float(settings.get("row_tolerance_px", ROW_TOLERANCE_PX)), 3.0],
    )
    if (not np.isfinite([row_tolerance, column_tolerance]).all()
            or not 0 < row_tolerance <= 3.0 or not 0 < column_tolerance <= 3.0):
        raise RuntimeError("invalid guarded placement row/column tolerances")
    start = _pose(hardware)
    release = np.asarray(release_tcp, dtype=float)
    if release.shape != (6,) or not np.isfinite(release).all():
        raise RuntimeError("invalid guarded placement release pose")
    if not 0 < start[2] - release[2] <= 0.06:
        raise RuntimeError("guarded release must be 0..60 mm below the servo pose")
    if np.linalg.norm(release[:2] - start[:2]) > 0.0006:
        raise RuntimeError("guarded release XY differs from verified servo feedback")
    if rotation_error_rad(release[3:], start[3:]) > 0.02:
        raise RuntimeError("guarded release orientation differs from servo feedback")
    records = []
    projection = config["side_camera"]["servo"].get("_entry_projection")
    if projection is None:
        raise RuntimeError("guarded placement requires a fresh upward height probe")
    if not release[2] - 0.001 <= projection["estimated_plane_tcp_z_m"] < start[2] - 0.002:
        raise RuntimeError("release height is inconsistent with the measured entry plane")
    predicted_y = None
    previous_tip = None
    descent_samples = []
    reference_lines = config["side_camera"]["servo"].get("_entry_slot_lines")
    initial_reference_lines = reference_lines
    hardware.robot.set_speed_percent(speed)
    minimum_progress = max(step - 0.0008, step * 0.25)
    maximum_checks = int(np.ceil((start[2] - release[2]) / minimum_progress)) + 3
    while True:
        _cancel()
        actual = _pose(hardware)
        if (np.linalg.norm(actual[:2] - start[:2]) > 0.0006
                or rotation_error_rad(actual[3:], start[3:]) > 0.02):
            raise RuntimeError("entry descent accumulated lateral or rotational drift")
        if len(records) > maximum_checks:
            raise RuntimeError("entry descent failed to make bounded progress")
        state = f"entry_{len(records):02d}"
        side_frames, wrist_frames = _capture_entry_pairs(side_camera, wrist_camera, config)
        runtime = {}
        initial_tube_x = config["side_camera"]["servo"].get("_entry_tube_center_x")
        if initial_tube_x is not None:
            runtime["_temporal_tube_center_x"] = float(initial_tube_x)
        if predicted_y is not None:
            runtime["_entry_tip_y_range_px"] = [predicted_y - 5, predicted_y + 5]
            runtime["_temporal_tube_center_x"] = float(previous_tip[0])
        side, _ = capture_side_entry(
            side_camera, config, box_id, slot, directory, state, reference_lines,
            runtime_servo=runtime, captured_frames=side_frames,
        )
        reference_lines = side.slot_divider_lines
        if initial_reference_lines is None:
            initial_reference_lines = reference_lines
        plane_y = float(projection["plane_y_px"])
        if (reference_lines is None or initial_reference_lines is None
                or max(abs((a[0] - b[0]) * plane_y + a[1] - b[1])
                       for a, b in zip(reference_lines, initial_reference_lines)) > 5.0):
            raise RuntimeError("entry D415 slot identity drifted from verified alignment")
        require_clearance(side, settings)
        raw_tip = np.asarray(side.axis_source_center)
        if predicted_y is not None and abs(raw_tip[1] - predicted_y) > 2.5:
            raise RuntimeError("entry tube stopped following commanded vertical motion")
        if previous_tip is not None and abs(raw_tip[0] - previous_tip[0]) > 4.0:
            raise RuntimeError("entry tube axis moved unexpectedly; refusing release")
        resolved_perception = dict(perception_config)
        resolved_perception.update({
            key: value for key, value in config.get("servo", {}).items()
            if key.startswith("placement_")
        })
        column_settings = _wrist_column_detection_config(
            resolved_perception, config["grasp"]["placement_servo"],
        )
        wrist_samples = []
        wrist_failures = []
        column_reference = None
        for index, frame in enumerate(wrist_frames):
            _cancel()
            cv2.imwrite(str(directory / f"{state}_wrist_{index+1:02d}_raw.png"), frame.color)
            try:
                column = detect_wrist_column(
                    frame.color, column_settings, target_column=int(slot[1:]),
                    expected_boundaries=column_reference,
                )
            except RuntimeError as error:
                wrist_failures.append({"index": index, "reason": str(error)})
                continue
            wrist_samples.append(column)
            if column_reference is None:
                column_reference = (column.left_boundary_x, column.right_boundary_x)
            overlay = draw_wrist_column_overlay(frame.color, column, box_id, slot, state)
            cv2.imwrite(str(directory / f"{state}_wrist_{index+1:02d}_overlay.png"), overlay)
            emit_preview(overlay)
        errors = np.asarray([o.column_error_px for o in wrist_samples])
        if (len(wrist_samples) < 2 or any(f["index"] == 2 for f in wrist_failures)
                or not np.isfinite(errors).all() or np.ptp(errors) > 2.0
                or abs(np.median(errors)) > column_tolerance
                or abs(errors[-1]) > column_tolerance):
            _save(directory / f"{state}_wrist_failure.json", {
                "column_errors_px": errors.tolist(), "failures": wrist_failures,
            })
            raise RuntimeError("entry D435 column check failed; refusing further descent")
        if abs(side.row_error_px) > row_tolerance:
            raise RuntimeError("entry compensated row check failed; refusing further descent")
        descent_samples.append([float(actual[2]), float(raw_tip[0]), float(raw_tip[1])])
        update_descent_response(projection, descent_samples)
        records.append({"tcp_pose": actual.tolist(), "side": asdict(side),
                        "column_errors_px": errors.tolist(),
                        "axis_tolerances_px": [float(row_tolerance), float(column_tolerance)],
                        "pair_skew_s": [abs(a.timestamp - b.timestamp)
                                        for a, b in zip(side_frames, wrist_frames)]})
        _save(directory / "entry_descent.json", records)
        _save(directory / "entry_projection_descending.json", projection)
        if actual[2] <= release[2] + 0.0003:
            # The measured bottom must reach the plane before releasing. A
            # wrong release height is not repaired by automatically going lower.
            signed_travel = (
                (raw_tip[1] - float(projection["plane_y_px"]))
                * -np.sign(float(projection["dy_dz_px_per_m"]))
            )
            if signed_travel < -2.0:
                raise RuntimeError("release height leaves tube above entry plane; keeping clamped")
            config["side_camera"]["servo"]["_entry_descent_verified"] = True
            return records
        target = start.copy()
        target[2] = max(float(release[2]), float(actual[2]) - step)
        previous_tip = raw_tip
        reached = move_vertical(hardware, target, arm_config, "guarded placement vertical step")
        if actual[2] - reached[2] < min(minimum_progress, actual[2] - release[2]) - 1e-6:
            raise RuntimeError("entry descent produced insufficient actual Z progress")
        # Image motion follows actual TCP feedback. The commanded target can
        # differ by up to the completion tolerance, enough to create a false
        # collision alarm at this camera scale.
        dz = reached[2] - actual[2]
        predicted_y = raw_tip[1] + float(projection["dy_dz_px_per_m"]) * dz
