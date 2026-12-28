#!/usr/bin/env python3
"""Preview the P5-to-table expert path in base_link without connecting to the arm."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from pick_from_fixture import DEFAULT_RECORD, PROJECT
from tube_box_transfer.motion.fixture_kinematics import TCP_OFFSET, fixture_ik, offset_pose
from tube_box_transfer.motion.teaching import load_points
from tube_box_transfer.motion.table_timing import (
    CARRY_BRAKE_DISTANCE_M, CARRY_CRUISE_M_S, CARRY_FINAL_DISTANCE_M, POST_RELEASE_RAMPS_S,
    SQUARE_ANGULAR_SPEED_RAD_S, STAGE_SPEED_M_S, TOUCH_DISTANCE_M, waypoint_clock,
)
from tube_box_transfer.motion.fixture_kinematics import LINE_SPEED_M_S
from tube_box_transfer.skills.fixture_pick import check_fixture_lines, offline_joint_limits, plan_pick
from common.geometry import euler_xyz

RELEASE_RECORD = PROJECT / "data/teaching/piper_x/20261210_192231_f80c4350329b4320bcfd2fef140c9e7f.json"

PUSH_WIDTH_MM = 40.
TABLE_RETREAT_M = .075
# Tool +Z points into the table (+Y). The camera bracket on tool -Y faces up.
PUSH_UPRIGHT = Rotation.from_matrix([[1, 0, 0], [0, 0, 1], [0, -1, 0]])


def measured_geometry(settings):
    geometry = settings["push_geometry"]
    release, = load_points(RELEASE_RECORD)
    contact, = load_points(PROJECT / geometry["contact_record"])
    push_z_mm = 1000 * contact.xyz_m[2] + geometry.get("push_z_offset_mm", 0.)
    y_offset_mm = geometry.get("release_y_offset_mm", 0.)
    result = dict(geometry, release_y_offset_mm=y_offset_mm,
                  contact_dy_mm=1000 * (contact.xyz_m[1] - release.xyz_m[1]) - y_offset_mm,
                  contact_dz_mm=push_z_mm - 1000 * release.xyz_m[2] - geometry["release_z_offset_mm"])
    if not all(math.isfinite(result[k]) for k in ("table_z_mm", "contact_dy_mm", "contact_dz_mm")):
        raise ValueError("推盒几何参数必须为有限数值")
    return result


def samples(start, end, rotation_a, rotation_b, *, controls=None):
    """Geometric samples with a rest-to-rest quintic phase parameter."""
    turn = Slerp([0, 1], Rotation.concatenate([rotation_a, rotation_b]))
    polygon = [start, *(controls or ()), end]
    length = sum(np.linalg.norm(b - a) for a, b in zip(polygon, polygon[1:]))
    angle = (rotation_a.inv() * rotation_b).magnitude()
    count = max(1, math.ceil(1.875 * max(length / .003, angle / math.radians(2))))
    for phase in np.linspace(0., 1., count + 1):
        u = phase ** 3 * (10 + phase * (-15 + 6 * phase))
        u = float(np.clip(u, 0., 1.))
        xyz = (1 - u) * start + u * end
        if controls:
            c1, c2 = controls
            xyz = (1-u)**3*start + 3*(1-u)**2*u*c1 + 3*(1-u)*u*u*c2 + u**3*end
        yield float(phase), xyz, turn(u)


def plan(x_offset_mm, push_mm, contact_dy_mm, contact_dz_mm, *, release_z_offset_mm, release_y_offset_mm=0., pickup=None, supplement=None):
    if pickup is None:
        pickup = plan_pick(DEFAULT_RECORD)
    seed = check_fixture_lines(pickup)[-1].joints_rad[-1]
    solver = fixture_ik(offline_joint_limits())
    taught, = load_points(RELEASE_RECORD)
    a = np.asarray(pickup.handover.xyz_m)
    reference = np.asarray(taught.xyz_m) + [x_offset_mm / 1000, 0, 0]
    b = reference + [0, release_y_offset_mm / 1000, release_z_offset_mm / 1000]
    start, release = (Rotation.from_quat(p.quat_xyzw) for p in (pickup.handover, taught))
    upright = PUSH_UPRIGHT
    back = reference + [0, -TABLE_RETREAT_M, 0]
    contact = b + [0, contact_dy_mm/1000, contact_dz_mm/1000]
    ready = contact - [0, TOUCH_DISTANCE_M, 0]
    if ready[1] < back[1]:
        raise ValueError("预接触点位于退出点后方，请检查接触偏移或退出距离")
    approach_end, approach_rotation, start_width = ready, upright, PUSH_WIDTH_MM
    push_rotation, push_width = upright, PUSH_WIDTH_MM
    direction = np.array([0., 1., 0.])
    if supplement:
        yaw = Rotation.from_euler("z", supplement["release_yaw_deg"], degrees=True)
        # The release TCP is the pivot of the commanded in-plane box turn.
        release = yaw * release
        contact = b + yaw.apply(contact - b)
        direction = yaw.apply(direction)
        # Offsets from taught contact recover ACT's measured Y/Z at t=56 s.
        approach_end = contact + yaw.apply([supplement["approach_lateral_mm"] / 1000, -.005591, -.001888])
        approach_rotation = yaw * upright * Rotation.from_euler("z", supplement["wrist_deg"], degrees=True)
        start_width = supplement["start_width_mm"]
        if supplement["correct_before_push"]:
            push_rotation = yaw * upright
        else:
            push_rotation, push_width = approach_rotation, start_width
    end = contact + direction * push_mm / 1000
    segments = [
        ("carry", a, b, start, release, 50, [a + [-.09, 0, .035], b + [0, 0, .09]]),
        ("open", b, b, release, release, 90, None),
        ("retreat_open", b, back, release, release, 90, None),
        ("close", back, back, release, release, 0, None),
        ("square", back, back, release, approach_rotation, 0, None),
        ("open_for_push", back, back, approach_rotation, approach_rotation, start_width, None),
        ("approach_face", back, approach_end, approach_rotation, approach_rotation, start_width, None),
    ]
    touch_start = approach_end
    if supplement and supplement["correct_before_push"]:
        touch_start = contact - TOUCH_DISTANCE_M * direction
        segments.append(("realign_before_push", approach_end, touch_start, approach_rotation,
                         push_rotation, start_width, None))
    if push_width != start_width:
        segments.append(("adjust_push_width", touch_start, touch_start, push_rotation, push_rotation, push_width, None))
    segments.extend([
        ("touch", touch_start, contact, push_rotation, push_rotation, push_width, None),
        ("push", contact, end, push_rotation, push_rotation, push_width, None),
        ("clear", end, end - .045 * direction, push_rotation, push_rotation, push_width, None),
    ])
    rows = []
    for name, origin, goal, r0, r1, jaw, controls in segments:
        for phase, xyz, rotation in samples(origin, goal, r0, r1, controls=controls):
            flange = offset_pose([*xyz, *euler_xyz(rotation)], -TCP_OFFSET[2])
            seed = solver.solve(flange, [seed], continuity_seed=seed)
            rows.append([name, phase, *xyz, *rotation.as_quat(), *seed, jaw])
    return rows


def stage_clock(rows, name):
    poses = np.array([r[1:15] for r in rows if r[0] == name])
    return waypoint_clock(name, poses[:, 0], poses[:, 1:4], Rotation.from_quat(poses[:, 4:8]),
                          joints=poses[:, 8:14])


def post_release_summary(rows):
    timing = {}
    for stage in POST_RELEASE_RAMPS_S:
        clock, ramp = stage_clock(rows, stage)
        timing[stage] = dict(nominal_s=float(clock[-1] + ramp), ramp_s=ramp)
    timing["retreat_open"]["speed_mm_s"] = STAGE_SPEED_M_S["retreat_open"] * 1000
    timing["square"]["speed_deg_s"] = math.degrees(SQUARE_ANGULAR_SPEED_RAD_S)
    return timing


def carry_summary(rows):
    clock, ramp = stage_clock(rows, "carry")
    return dict(nominal_s=float(clock[-1] + ramp), cruise_mm_s=CARRY_CRUISE_M_S * 1000,
                final_mm_s=LINE_SPEED_M_S * 1000, brake_distance_mm=CARRY_BRAKE_DISTANCE_M * 1000,
                final_distance_mm=CARRY_FINAL_DISTANCE_M * 1000, ramp_s=ramp)


def push_clearance(rows, table_z_mm):
    push_tcp_z_mm = next(row[4] * 1000 for row in rows if row[0] == "push")
    # Bounds of the repository Piper X collision meshes in the camera-up orientation.
    # Vertical is flange -Y. Fingers extend to +28 mm, palm to +32.983 mm on Y.
    lowest_z = {"fingers": push_tcp_z_mm - 28., "gripper_base": push_tcp_z_mm - 32.983}
    clearance = None
    if table_z_mm is not None:
        if not math.isfinite(table_z_mm):
            raise ValueError("table_z_mm 应为基座系中的有限数值")
        clearance = {part: z - table_z_mm for part, z in lowest_z.items()}
        if min(clearance.values()) <= 0:
            raise ValueError(f"推盒高度不满足夹爪整体高于台面的条件，模型净空 (mm): {clearance}")
    return lowest_z, clearance


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--x-offset-mm", type=float, default=0)
    cli.add_argument("--push-mm", type=float, default=70., help="从预计接触点起的推进行程")
    args = cli.parse_args()
    if not math.isfinite(args.x_offset_mm) or not math.isfinite(args.push_mm) or args.push_mm <= 0:
        cli.error("X 偏移必须有限，推进行程必须为有限正数")
    geometry = measured_geometry(json.loads((PROJECT / "config/expert_table.json").read_text()))
    rows = plan(args.x_offset_mm, args.push_mm, geometry["contact_dy_mm"], geometry["contact_dz_mm"],
                release_y_offset_mm=geometry["release_y_offset_mm"], release_z_offset_mm=geometry["release_z_offset_mm"])
    lowest_z, clearance = push_clearance(rows, geometry["table_z_mm"])
    directory = PROJECT / "experiments/table_placement" / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "trajectory.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "phase_fraction", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw",
                         *(f"joint{i}_rad" for i in range(1, 7)), "gripper_target_mm"])
        writer.writerows(rows)
    spec = dict(frame="base_link", offline_preview=True, pickup_record=str(DEFAULT_RECORD),
                release_record=str(RELEASE_RECORD), parameters={**vars(args), **geometry},
                carry_timing=carry_summary(rows), post_release_timing=post_release_summary(rows), push_width_mm=PUSH_WIDTH_MM,
                push_mesh_min_z_mm=lowest_z, push_mesh_clearance_mm=clearance,
                push_tool_z_base=[0, 1, 0], camera_bracket_side_base=[0, 0, 1],
                note="接触偏移、退距、推距和侧滚姿态为规划输入；路点为几何预览，无控制时间戳。")
    (directory / "plan.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2))
    print(f"{len(rows)} samples · {directory}")


if __name__ == "__main__":
    main()
