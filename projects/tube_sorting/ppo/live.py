"""Grid02 station parameters and runtime geometry, independent of recordings."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
import yaml

from tube_sorting.common.calibration.camera.transforms import from_pose, inverse
from tube_sorting.common.workflow import central_auto, central_heights
from tube_sorting.common.workflow.central_grip import force_settings
from tube_sorting.common.workflow.config import Config
from tube_sorting.common.workflow.grasp_settings import load_settings
from .approach import MIN_RIMS
from .calibration.close import rim_contours
from .calibration.settings import GRID
from .control import CARRY, CELL_PITCH_M, GRIP, SERVO_Z_M, ALIGN_Z_M, RELEASE_Z_M, TIP
from .policy import require, rgb
from .vision import GEOMETRY, HAND_EYE, read, wrist, digest


def settings() -> tuple:
    """Only committed settings, explicitly taught features and calibrated optics."""
    from .station import cap_speeds
    from .pick_plan import validate_profile
    arm = Config.load(overrides={"observation": {"rack_geometry_path": str(GEOMETRY)}}).with_observation("3")
    arm.values["survey_seed"] = central_heights.observation_target(
        arm, arm["survey_seed"], "tcp_pose", x_shift_mm=central_heights.SURVEY_X_SHIFT_MM)
    cap_speeds(arm.values)
    central = yaml.safe_load(arm.path("config/central_grasp.yaml").read_text())
    cycle = yaml.safe_load(arm.path("config/observation2_cycle.yaml").read_text())
    opts = load_settings(arm, arm.path(cycle["grasp_settings_path"]))
    cap_speeds(opts)
    require(arm.path(opts["handeye_path"]) == HAND_EYE.resolve()
            and digest(HAND_EYE) == GRID["handeye_sha256"]
            and digest(GEOMETRY) == GRID["geometry_sha256"], "Grid02 标定或架体几何已改变")
    require(np.allclose(opts["tcp_offset_flange_m"], TIP) and TIP[2] > 0, "TCP offset mismatch")
    for rack in read(GEOMETRY)["racks"].values():
        require(np.allclose(rack["slot_pitch_m"], CELL_PITCH_M), "Grid02 pitch mismatch")
    grasp = GRID["grasp"]
    place = GRID["placement"]
    require(grasp["feature"] == "pale_mouth_rim_ellipse" and grasp["flange_z_m"] == SERVO_Z_M
            and grasp["open_m"] == central["align_width_m"]
            and place["feature"] == "slot_center_at_taught_alignment" and place["flange_z_m"] == ALIGN_Z_M,
            "Grid02 示教高度或特征不匹配")
    for target in (grasp, place):
        uv = np.asarray(target["desired_uv"], float)
        require(uv.shape == (2,) and (uv >= 0).all() and (uv < [640, 480]).all(), "Invalid taught pixel")
    grip = force_settings(central)
    support = grasp["minimum_edge_support_fraction"]
    require(0 < support <= 1, "Invalid Grid02 minimum edge support")
    opts["detector"]["minimum_edge_support_fraction"] = support
    opts.pop("rack_pose")
    opts.update(target_flange_z_m=SERVO_Z_M, grip_flange_z_m=GRIP, run_timeout_s=cycle["run_timeout_s"],
                target_flange_rpy_rad=[np.pi, 0., -np.pi/2], center_marker_roi=central["center_marker_roi"],
                tracking_preopen_width_m=opts["gripper_width_m"], grip_force_n=grip["grip_force_n"],
                grip_min_width_m=grip["grip_min_width_m"])
    opts["grasp"].update(setpoint_px=grasp["desired_uv"], reference_status="operator_taught_grasp_mouth",
                         align_width_m=grasp["open_m"], grip_width_m=grip["grip_width_m"],
                         descent_m=SERVO_Z_M-GRIP, lift_m=CARRY-GRIP)
    validate_profile(opts)
    speeds = central_auto.insertion_speeds(central)
    require(set(speeds.values()) == {10}, "Invalid Grid02 press speeds")
    profile = dict(**grip, **speeds, median_contact=True, width_tol_m=opts["gripper_tolerance_m"],
                   position_tol_m=arm["arm"]["motion_position_tolerance_m"],
                   reference_close_z_m=GRIP, held_width_m=grip["grip_width_m"],
                   release_z_m=RELEASE_Z_M, tube_length_range_m=GRID["tube_length_range_m"])
    return arm, opts, profile


def geometry(survey, profile: dict) -> tuple[dict, dict]:
    """Compute entry and transit heights from the tube span and this survey only."""
    from .slots import locations
    pair = survey.pair
    src, dst = pair
    require(survey.inventory["A"][src[1:]] is True and survey.inventory["B"][dst[1:]] is False,
            "须选择已确认有管的源孔和空的目标孔")
    cells = locations(survey, pair)
    source, dest = cells
    heights = [survey.geometry["racks"][box]["tube_mouth_height_m"] for box in ("1", "2")]
    mouth = source + heights[0] * survey.poses["A"][:3, 2]
    grip_point = GRIP - TIP[2]
    tol = profile["position_tol_m"]
    require(source[2] + central_auto.VERTICAL_Z_TOL_M < grip_point < mouth[2] - central_auto.VERTICAL_Z_TOL_M,
            "夹取高度不在本轮格板与管口之间")
    short, long = profile["tube_length_range_m"]
    require(np.isfinite([short, long]).all() and max(heights) < short <= long,
            "请核实试管总长范围")
    # At first entry the carried tube's bottom is level with the destination grid.
    entry = GRIP + dest[2] - mouth[2] + long
    lower = entry - (long - short)
    require(RELEASE_Z_M + central_auto.VERTICAL_Z_TOL_M + tol < lower
            and dest[2] + TIP[2] + 2*tol <= RELEASE_Z_M, "目标孔深度或夹指净空不足")
    # Cover both racks, including cells with uncertain occupancy.
    highest = max((survey.slots[r] @ survey.poses[r][2, :3] + survey.poses[r][2, 3]
                   + h * survey.poses[r][2, 2]).max() for r, h in zip("AB", heights))
    crossing = GRIP + highest - mouth[2] + long
    limit = min(ALIGN_Z_M, central_heights.XY_ALIGN_Z_M - heights[1]) - tol
    extra = max(0., entry + central_auto.VERTICAL_Z_TOL_M - limit,
                crossing + tol - central_heights.MIN_TRANSFER_Z_M)
    require(entry < limit + extra and crossing < central_heights.MIN_TRANSFER_Z_M + extra,
            "本轮试管转运净空不足")
    checked = dict(profile, slot=dst[1:], entry_z_m=entry, entry_limit_m=limit+extra,
                   release_entry_lower_m=lower, clearance_lift_m=extra,
                   rack_batch=dict(source=src[1:], source_top_m=mouth, target_grid_m=dest,
                                   highest_mouth_m=highest, crossing_z_m=crossing, live_checked=True))
    # Keep the actor's lattice fixed. The measured slot pair defines the map to the arm.
    return dict(pair=pair, live_cells_m=cells, sim_xy=rgb.policy_xy_mm(pair), clearance_lift_m=extra), checked


def _mouth_hint(image, camera, scene, intrinsics, mouths, occupied, index, tip, aim, pitch):
    """Project the occupied lattice relative to the taught image of the grip axis."""
    view = inverse(camera)
    pixels = wrist._project(mouths, view @ scene, intrinsics)
    # At this stop the optical projection of the tool axis can differ from
    # its taught pixel. Compare both on the same tilted mouth plane.
    point = scene[:3, :3] @ mouths[index] + scene[:3, 3]
    normal = scene[:3, 2]
    z = point[2] - normal[:2] @ (tip[:2] - point[:2]) / normal[2]
    axis_uv = wrist._project(np.array([[tip[0], tip[1], z]]), view, intrinsics)[0]
    predicted = pixels + (np.asarray(aim) - axis_uv)

    # Only other occupied slots vote. Half-spacing disks cannot share a rim.
    # Sparse views still have the tool-relative prediction.
    rims = rim_contours(image, pitch)
    distance, nearest = cKDTree(rims).query(predicted)
    matched = occupied & (distance < wrist._spacing(pixels) / 2)
    matched[index] = False
    count = int(matched.sum())
    hint = predicted[index]
    if count >= MIN_RIMS:
        hint = hint + np.median(rims[nearest[matched]] - predicted[matched], axis=0)
    return hint, count


def wrist_measurement(frame, pose: np.ndarray, survey, opts: dict, *, source: bool, verify: bool) -> dict:
    """Intersect the observed and taught rays with the same measured feature plane."""
    from .policy_io import tool_xyz
    from .sensing import measure_mouth
    from tube_sorting.common.workflow.loaded_alignment import _rims

    key = survey.pair[int(not source)]
    rack = key[0]
    cells = survey.slots[rack]
    index = wrist.NAMES.index(key[1:])
    height = survey.geometry["racks"]["1" if source else "2"]["tube_mouth_height_m"]
    camera = from_pose(pose) @ survey.hand
    scene = survey.poses[rack]
    initial = inverse(camera) @ scene
    target = GRID["grasp" if source else "placement"]
    if source:
        mouths = cells + [0., 0., height]
        mouth = mouths[index]
        # Measure the local pixel pitch from both axes at this camera distance.
        axes = np.eye(3)[:2] * CELL_PITCH_M / 2
        uv = wrist._project(np.vstack((mouth + axes, mouth - axes)), initial, survey.camera)
        pitch = float(np.mean(np.linalg.norm(uv[:2] - uv[2:], axis=1)))
        hint, matches = _mouth_hint(frame.color, camera, scene, survey.camera, mouths,
                                    survey.present[rack], index, tool_xyz(pose), target["desired_uv"], pitch)
        row = measure_mouth(frame.color, opts, pitch, survey.camera["serial"],
                            frame.source_frame_number, frame.timestamp, verify=verify, hint_px=hint)
        row.update(predicted_uv=hint, neighbor_matches=matches)
        feature = mouth
    else:
        fit = wrist.refine_close_rack(frame.color, survey.camera, cells, survey.present[rack],
                                      index, initial, height=height)
        require(fit["status"] == "refined" and fit["slot_index"] == index
                and fit["rim_matches"] >= 4 and fit["validation"]["matches"] > 0,
                "无法从本轮近景确认目标孔")
        scene = camera @ np.asarray(fit["T_camera_rack"])
        feature = cells[index]
        row = dict(pixel_uv=fit["pixel_uv"], inliers=fit["rim_matches"],
                   method="live_close_rack", verify=verify)
    plane = scene.copy()
    plane[:3, 3] += scene[:3, :3] @ feature
    # Grasp alignment is a direct pixel test. For placement, compensate the
    # measured height difference from the taught plane, including any extra lift.
    nominal = camera.copy()
    if not source:
        nominal[2, 3] += target["flange_z_m"] - pose[2]
    matrix = survey.camera["matrix"]
    aim = _rims([target["desired_uv"]], nominal, matrix, plane)[0]
    seen = _rims([row["pixel_uv"]], camera, matrix, plane)[0]
    delta = seen - aim
    gap = float(np.linalg.norm(delta))
    row.update(xy_m=tool_xyz(pose)[:2] + delta, delta_m=delta, error_m=gap)
    return row
