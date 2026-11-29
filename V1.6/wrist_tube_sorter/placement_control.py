"""Bounded dual-view XY refinement at the raised placement pose."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .kinematics import rotation_error_rad
from .piper_hardware import XYStoppedWithResidual
from .placement_entry import _cancel, _capture_entry_pairs, capture_side_entry, require_clearance
from .side_place_servo import detect_wrist_column, _wrist_column_detection_config


def solve_xy_step(jacobian, error, maximum_m, damping=.6, condition_max=30):
    """Solve pixels/mm against both errors, with a finite trust radius."""
    j, e = np.asarray(jacobian, float), np.asarray(error, float)
    if (j.shape != (2, 2) or e.shape != (2,) or not np.isfinite(j).all()
            or not np.isfinite(e).all() or np.linalg.cond(j) > condition_max
            or not .35 <= damping <= 1 or not 0 < maximum_m <= .003):
        raise RuntimeError("coupled placement response is singular or unbounded")
    step = -damping*np.linalg.solve(j.T@j+.01*np.eye(2), j.T@e)/1000
    length = float(np.linalg.norm(step))
    if length > maximum_m:
        step *= maximum_m/length
    return step


def align_coupled_entry(hardware, side_camera, wrist_camera, config, perception_config,
                        box_id, slot, row_axis, column_axis, arm_config, directory):
    """Refine only independently measured inner edges, retaining all release gates."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    settings = config["side_camera"]["servo"]["coupled_xy"]
    maximum = float(settings.get("maximum_step_m", .0015))
    probe = float(settings.get("probe_m", .0015))
    minimum = float(settings.get("minimum_step_m", .0006))
    travel_limit = float(settings.get("maximum_travel_m", .012))
    steps = int(settings.get("maximum_steps", 8))
    condition = float(settings.get("condition_max", 30))
    if (not .0006 <= probe <= .002 or not .0003 <= minimum <= maximum <= .003
            or not 2*probe <= travel_limit <= .025 or not 1 <= steps <= 12
            or not 1 <= condition <= 30):
        raise RuntimeError("invalid coupled entry motion bounds")
    start = np.asarray(hardware.snapshot().tcp_pose, float).copy()
    if start.shape != (6,) or not np.isfinite(start).all():
        raise RuntimeError("coupled entry requires finite TCP feedback")
    servo = config["side_camera"]["servo"]
    if start[2]-float(servo["_entry_projection"]["estimated_plane_tcp_z_m"]) < .003:
        raise RuntimeError("coupled XY requires a tube bottom above the entry plane")
    row_gate, column_gate = servo.get("_entry_axis_tolerances_px", [2.0, 3.0])
    records, counter = [], 0
    lines = servo.get("_entry_slot_lines")
    travel = 0.0

    def capture():
        nonlocal lines, counter
        _cancel()
        side_frames, wrist_frames = _capture_entry_pairs(side_camera, wrist_camera, config)
        side, geometry = capture_side_entry(
            side_camera, config, box_id, slot, directory, f"coupled_{counter:02d}", lines,
            captured_frames=side_frames)
        if side.inner_slot_lines is None or side.entry_projection is None:
            raise RuntimeError("coupled placement requires measured physical inner edges")
        lines = side.slot_divider_lines
        resolved = dict(perception_config)
        resolved.update({key: value for key, value in config.get("servo", {}).items()
                         if key.startswith("placement_")})
        column_config = _wrist_column_detection_config(resolved, config["grasp"]["placement_servo"])
        observations, failures = [], []
        boundaries = None
        for index, frame in enumerate(wrist_frames):
            cv2.imwrite(str(directory/f"coupled_{counter:02d}_wrist_{index}.png"), frame.color)
            try:
                column = detect_wrist_column(frame.color, column_config, target_column=int(slot[1:]),
                                             expected_boundaries=boundaries)
            except RuntimeError:
                failures.append(index)
                continue
            boundaries = (column.left_boundary_x, column.right_boundary_x)
            observations.append(column)
        errors = np.asarray([o.column_error_px for o in observations], float)
        if len(errors) < 2 or 2 in failures or not np.isfinite(errors).all() or np.ptp(errors) > 2:
            raise RuntimeError("coupled D435 latest independent measurements disagree")
        pose = np.asarray(hardware.snapshot().tcp_pose, float)
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise RuntimeError("coupled entry received invalid TCP feedback")
        if np.linalg.norm(pose[2:3]-start[2:3]) > .0006 or rotation_error_rad(pose[3:], start[3:]) > .02:
            raise RuntimeError("coupled XY feedback changed Z or orientation")
        error = np.asarray([side.row_error_px, float(errors[-1])])
        records.append({"tcp_pose": pose.tolist(), "error_px": error.tolist(),
                        "entry": side.entry_projection, "geometry": geometry})
        (directory/"coupled_xy_trace.json").write_text(json.dumps(records, indent=2, allow_nan=False)+"\n")
        counter += 1
        return error, side, pose

    def move(delta):
        nonlocal travel
        _cancel()
        delta = np.asarray(delta, float)
        if delta.shape != (2,) or not np.isfinite(delta).all():
            raise RuntimeError("coupled entry refuses invalid XY commands")
        length = float(np.linalg.norm(delta))
        current = np.asarray(hardware.snapshot().tcp_pose, float)
        if travel+length > travel_limit or np.linalg.norm(current[:2]-start[:2])+length > travel_limit:
            raise RuntimeError("coupled entry exceeded its local XY travel bound")
        try:
            hardware.move_xy(delta, .0002, float(arm_config["motion_completion_fraction"]),
                             float(arm_config["motion_timeout_s"]),
                             stable_delta_m=float(arm_config["motion_stable_delta_m"]),
                             orientation_tolerance_rad=.02, locked_tcp_pose=start,
                             visual_residual_limit_m=.00075)
        except XYStoppedWithResidual:
            pass  # Every partial move is followed by new paired measurements.
        travel += length

    error, side, pose = capture()
    columns, actual_vectors = [], []
    axes = np.asarray([row_axis, column_axis], float)
    if axes.shape != (2, 2) or not np.isfinite(axes).all() or np.any(np.linalg.norm(axes, axis=1) < .1):
        raise RuntimeError("coupled rack XY axes are invalid")
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    if np.linalg.cond(axes) > condition:
        raise RuntimeError("coupled rack XY axes are degenerate")
    for index, axis in enumerate(axes):
        # Fresh 1D probes determine direction; the 2D stage measures coupling
        # from actual motion, never from requested displacement.
        prior = (servo.get("_measured_row_response") if index == 0
                 else config["grasp"]["placement_servo"].get("_measured_column_response"))
        if prior is None or not 100 <= abs(float(prior)) <= 20000:
            raise RuntimeError("coupled entry lacks a fresh signed axis response")
        sign = -np.sign(error[index]/float(prior)) if abs(error[index]) > .1 else 1
        before_error, before_pose, before_side = error.copy(), pose.copy(), side
        move(axis*sign*probe)
        error, side, pose = capture()
        actual = pose[:2]-before_pose[:2]
        if (np.dot(actual, axis*sign) < probe*.35
                or side.boundary_model != before_side.boundary_model
                or abs(side.target_center[0]-before_side.target_center[0]) > 1.5):
            raise RuntimeError("coupled probe lacks consistent geometry/actual progress")
        if abs(error[index]-before_error[index]) < 1.0:
            raise RuntimeError("coupled probe image response is below measurement resolution")
        columns.append(error-before_error)
        actual_vectors.append(actual*1000)
    displacement = np.column_stack(actual_vectors)
    if np.linalg.cond(displacement) > condition:
        raise RuntimeError("coupled probes do not span two actual XY directions")
    jacobian = np.column_stack(columns)@np.linalg.inv(displacement)
    if np.linalg.cond(jacobian) > condition:
        raise RuntimeError("coupled image response is ill-conditioned")
    for index in range(steps+1):
        if abs(error[0]) <= row_gate and abs(error[1]) <= column_gate:
            require_clearance(side, servo["entry_projection"])
            (directory/"coupled_xy_model.json").write_text(json.dumps({
                "jacobian_px_per_mm": jacobian.tolist(), "actual_probe_xy_mm": actual_vectors,
                "travel_m": travel, "steps": index, "condition": float(np.linalg.cond(jacobian)),
            }, default=lambda x: x.tolist(), indent=2)+"\n")
            # The caller always performs the original stationary dual-view
            # final check after this refinement; this return never releases.
            return pose
        if index == steps:
            break
        delta = solve_xy_step(jacobian, error, maximum, condition_max=condition)
        length = float(np.linalg.norm(delta))
        if length < minimum:
            # A raised minimum step is allowed only if it predicts a useful
            # reduction and remains inside the measured landing corridor.
            if length < 1e-9:
                raise RuntimeError("coupled entry correction is below execution resolution")
            delta *= minimum/length
        predicted = error+jacobian@(delta*1000)
        if np.linalg.norm(predicted) >= np.linalg.norm(error)-.25:
            raise RuntimeError("coupled minimum step does not improve both-view error")
        clearance = side.entry_projection["clearance_px"]
        if abs(predicted[0])+.5 > abs(error[0])+clearance:
            raise RuntimeError("coupled correction exceeds measured row clearance")
        before_error, before_pose = error.copy(), pose.copy()
        move(delta)
        error, side, pose = capture()
        actual = (pose[:2]-before_pose[:2])*1000
        if np.linalg.norm(actual) < .15:
            raise RuntimeError("coupled XY command produced insufficient actual motion")
        residual = error-before_error-jacobian@actual
        if np.linalg.norm(residual) > 3:
            raise RuntimeError("coupled response disagrees with fresh image motion")
        update = jacobian+.25*np.outer(residual, actual)/np.dot(actual, actual)
        if np.linalg.cond(update) <= condition:
            jacobian = update
    raise RuntimeError("coupled placement exceeded its bounded correction steps")
