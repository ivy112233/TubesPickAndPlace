#!/usr/bin/env python3
"""Record a placement demonstration from settled P5 through the push and retreat, then return the empty arm home."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import time
from uuid import uuid4

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from collect_episode import PROJECT, load_task
from mark_table_placement import mark
from plan_table_placement import (
    PUSH_WIDTH_MM, RELEASE_RECORD, TABLE_RETREAT_M, carry_summary, measured_geometry, plan, post_release_summary,
    push_clearance, samples,
)
from tube_box_transfer.hardware.expert_recording import ExpertRecording, fixture_reference
from tube_box_transfer.hardware.piper_can import piper_session
from tube_box_transfer.motion.back_contact import FINGERS, collision_model, world_vertices
from tube_box_transfer.motion.teaching import load_points
from common.geometry import euler_xyz
from tube_box_transfer.hardware.expert_stop import ExpertStopped
from tube_box_transfer.motion.fixture_kinematics import (
    FIXTURE_SPEED_M_S, POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE_RAD, TCP_OFFSET, fixture_ik, offset_pose,
)
from tube_box_transfer.motion.table_timing import (
    HOME_JOINT_SPEED_RAD_S, HOME_SDK_SPEED_PERCENT, PLACEMENT_RATE_HZ, PLACEMENT_SDK_SPEED_PERCENT,
    STAGE_RAMPS_S, STAGE_SPEED_M_S, waypoint_clock,
)
from common.trajectory import descent_distance
from tube_box_transfer.placement_vision import SettledBox, TransferredBox, lid_edge_deg
from tube_box_transfer.skills.fixture_pick import FixturePickup, measured_state, offline_joint_limits, plan_pick


def wait_for_release_settle(pick, record):
    """Allow a brief joint rebound after opening, before commanding the retreat."""
    arm = pick.arm

    def ready():
        if record is not None:
            record.check()
        pick.check_gripper()
        arm.observed()  # Missing or stale feedback is a fault, not settling.
        return arm.joints_still() and arm.ready_for_next()

    pick.wait("松爪后等待六轴停稳（最多 3 秒）", ready, timeout=3.0)


def follow(pick, rows, record, *, check_payload=None):
    """Clock the prechecked branch at a bounded rate, limited by live TCP progress."""
    arm = pick.arm
    values = np.array([r[1:-1] for r in rows])
    phase, xyz, quat, joints = values[:, 0], values[:, 1:4], values[:, 4:8], values[:, 8:14]
    rotations = Rotation.from_quat(quat)
    slerp = Slerp(phase, rotations)
    clock, ramp = waypoint_clock(rows[0][0], phase, xyz, rotations, joints=joints)
    joint_path = PchipInterpolator(clock, joints, axis=0, extrapolate=False)
    duration = clock[-1] + ramp
    if rows[0][0] == "retreat_open":
        wait_for_release_settle(pick, record)
    else:
        arm.poll()
    arm.check_motion()
    if np.max(np.abs(joints[0]-arm.joints.msg)) > .15:
        raise ValueError("实测起点关节与预检逆解分支不一致")
    arm.write_command(arm.robot.set_speed_percent, PLACEMENT_SDK_SPEED_PERCENT)
    elapsed = 0.
    deadline = time.monotonic() + 30
    last_sent = joints[0]
    next_report = time.monotonic()
    while elapsed < duration:
        tick = time.monotonic()
        if arm.before_command:
            arm.before_command()
        arm.poll()
        fault = arm.motion_block()
        if fault:
            raise RuntimeError(fault)
        pick.check_gripper()
        if check_payload:
            check_payload()
        pose = arm.observed()
        if record is not None and tick >= next_report:
            cameras = ", ".join(f"{name}={counts['new']}" for name, counts in record.frames.copy().items())
            coords = ", ".join(f"{value * 1000:.1f}" for value in pose.xyz_m)
            print(f"录制中 · {rows[0][0]} 轨迹进度 {elapsed / duration:.0%} · 实测 TCP (mm) ({coords})"
                  f" · 累计实帧 {cameras}", flush=True)
            next_report = tick + 5
        candidate = min(duration, elapsed + 1 / PLACEMENT_RATE_HZ)
        path_time = descent_distance(candidate, clock[-1], 1., ramp) if ramp else candidate
        i = min(len(clock)-2, clock.searchsorted(path_time, side="right")-1)
        weight = (path_time-clock[i]) / (clock[i+1]-clock[i])
        candidate_phase = phase[i] + weight * (phase[i+1]-phase[i])
        target = joint_path(path_time)
        expected = xyz[i] + weight * (xyz[i+1]-xyz[i])
        angle = (slerp(candidate_phase).inv() * Rotation.from_quat(pose.quat_xyzw)).magnitude()
        if np.max(np.abs(last_sent-arm.joints.msg)) > .15:
            raise ValueError("专家关节目标偏离实测角度")
        if (math.dist(pose.xyz_m, expected) <= POSITION_TOLERANCE_M
                and angle <= ORIENTATION_TOLERANCE_RAD):
            arm.send_joints(target)
            last_sent, elapsed = target, candidate
            deadline = tick + 30
        elif tick >= deadline:
            raise TimeoutError(f"{rows[0][0]} 实测位姿无法跟随专家路径")
        time.sleep(max(0., 1/PLACEMENT_RATE_HZ - (time.monotonic()-tick)))
    arm.still_since = None

    def arrived():
        pick.check_gripper()
        if check_payload:
            check_payload()
        actual = arm.observed()
        return (math.dist(actual.xyz_m, xyz[-1]) <= POSITION_TOLERANCE_M and
                (rotations[-1].inv()*Rotation.from_quat(actual.quat_xyzw)).magnitude()
                <= ORIENTATION_TOLERANCE_RAD and arm.joints_still())
    pick.wait(rows[0][0], arrived)


def settled_frame(record, detector, vision, *, before_push=False):
    window = SettledBox(vision["settle_seconds"], vision["settle_jitter_px"])
    locate = detector.observe_before_push if before_push else detector.locate
    matched = seen = 0
    previous = record.latest["global_d455"][0]
    deadline = time.monotonic() + vision["settle_timeout_s"]
    while time.monotonic() < deadline:
        record.check()
        index, stamp, frame = record.latest["global_d455"]
        if index != previous:
            previous = index
            seen += 1
            found = locate(frame)
            matched += int(found is not None)
            if window.update(stamp/1e9, found):
                return index, found, frame
        time.sleep(.01)
    raise TimeoutError(f"未确认盒子停稳，{seen} 张实帧中有 {matched} 张匹配本次盒子；采集保留待复核")


def settle(record, detector, vision):
    index, item, _ = settled_frame(record, detector, vision)
    return index, item


def mark_after_clear(record, detector):
    """Use one fresh D455 frame for the paired pickup's target annotation."""
    previous = record.latest["global_d455"][0]
    while True:
        record.check()  # Includes cancellation and camera freshness.
        index, _, frame = record.latest["global_d455"]
        if index != previous:
            break
        time.sleep(.005)
    item = detector.locate(frame)
    if item is None:
        raise ValueError("撤手后 D455 未能唯一定位本次盒子，无法生成取盒目标框")
    return index, item


def execute(arm, directory, task, pickup, rows, vision, notify=None):
    reference = fixture_reference(task, check=arm.check_cancelled)
    if not cv2.imwrite(str(directory/"fixture_reference.png"), reference):
        raise OSError("无法保存抓前 D455 参考图")
    # Paired numbers have a separate namespace from the original placement series.
    trial = task.get("cycle_sample") or task.get("collection_trial")
    detector = TransferredBox(reference, vision, trial["color"] if trial else None)
    if not detector.fixture_boxes:
        raise ValueError("抓盒前 D455 未辨认出盒座内的彩色盒子，请检查相机视野")
    if trial and not any(color == trial["color"] for color, _ in detector.fixture_boxes):
        raise ValueError(f"盒座画面中缺少计划颜色 {trial['color']}，请核对本条的盒子")
    arm.wait_for_feedback(task["can_port"])
    if "cycle_start" in task:
        arm.check_motion()
        if np.max(np.abs(np.subtract(arm.joints.msg, task["cycle_start"]["p0_start_rad"]))) > .02:
            raise ValueError("盒座检测期间起点发生变化，已取消前往 P0")
    pick = FixturePickup(arm, pickup)
    pick_start = time.monotonic()
    handover = pick.pick_from_fixture(measured_state(arm, "empty"), "base")
    task["fixture_pick_elapsed_s"] = time.monotonic() - pick_start
    with ExpertRecording(directory, task, arm, gripper_target_mm=rows[0][-1]) as record:
        arm.wait_for_feedback(task["can_port"])
        first, _, p5_image = record.latest["global_d455"]
        detector.observe_handover(p5_image)
        record.stage("P5_settled")
        if notify:
            notify("P5 已停稳，正在录制放盒、推盒和撤手")
        index, color, bbox = record_placement(pick, record, rows, detector, vision, trial=trial,
                                               paired="cycle_id" in task)
        record.completed = True
    return first, index, color, bbox, asdict(handover)


def record_placement(pick, record, rows, detector, vision, *, trial=None, paired=False):
    arm = pick.arm
    before_push = None
    supplement = trial and trial.get("supplement")
    evidence = {}
    for name, stage_rows in groupby(rows, key=lambda r: r[0]):
        group = list(stage_rows)
        record.check()
        if supplement and name == "approach_face":
            record.stage("observe_released_box")
            index, before_push, frame = settled_frame(record, detector, vision, before_push=True)
            angle = lid_edge_deg(frame, before_push)
            evidence.update(before_push_frame=index, before_push_color=before_push[0],
                            before_push_bbox=before_push[1], lid_image_edge_deg=angle)
            save(record.directory / "push_evidence.json", evidence)
            yaw = trial["release_yaw_deg"]
            if yaw:
                # Fixed D455: base +X maps up and +Y left. A base yaw turns
                # clockwise in the opposite sense to the image edge angle.
                delta = (angle - record.task["reference_lid_edge_deg"] + 45) % 90 - 45
                if abs(delta + yaw) > abs(yaw) / 2:
                    raise ValueError(f"推前实测盒盖边相对参考 {delta:.1f}°，未匹配预检的 {yaw:+g}° 接触路径")
        elif before_push is None and name in ("approach_face", "touch", "push"):
            before_push = detector.observe_before_push(record.latest["global_d455"][2])
        record.stage(name)
        if name in ("open", "close", "open_for_push", "adjust_push_width"):
            width = group[-1][-1]
            arm.set_gripper_width(width)
            pick.wait(name, lambda: pick.gripper_enabled() and abs(arm.gripper_width_mm()-width) <= 2)
        else:
            follow(pick, group, record)
        if supplement and name == "approach_face":
            arm.poll()
            j6 = math.degrees(arm.joints.msg[5])
            width = arm.gripper_width_mm()
            evidence.update(biased_j6_deg=j6, biased_width_mm=width, biased_tcp_m=list(arm.observed().xyz_m),
                            biased_stamp_ns=time.time_ns())
            save(record.directory / "push_evidence.json", evidence)
            if (abs(j6 - trial["wrist_deg"]) > math.degrees(ORIENTATION_TOLERANCE_RAD)
                    or abs(width - trial["start_width_mm"]) > 2):
                raise ValueError("实测腕角或开度未到达计划补采起点，保留本次记录")
    if paired:
        record.stage("mark_after_clear")
        index, (color, bbox) = mark_after_clear(record, detector)
    else:
        record.stage("wait_for_box_to_settle")
        index, (color, bbox) = settle(record, detector, vision)
    if before_push is not None:
        initial_color, initial_box = before_push
        displacement = np.subtract(np.add(bbox[:2], bbox[2:]), np.add(initial_box[:2], initial_box[2:])) / 2
        if initial_color != color or max(abs(displacement)) <= vision["settle_jitter_px"]:
            raise RuntimeError("推前与推后画面未确认同一盒子发生位移，保留采集待复核")
        if supplement:
            x, y = (np.array(bbox[:2]) + bbox[2:]) / 2
            left, top, right, bottom = record.task["reference_goal_xyxy_px"]
            evidence.update(after_push_frame=index, after_push_bbox=bbox, displacement_px=displacement.tolist())
            save(record.directory / "push_evidence.json", evidence)
            if displacement[0] >= -vision["settle_jitter_px"] or not (left <= x < right and top <= y < bottom):
                raise ValueError("D455 未确认盒子向桌内移动且中心到达参考目标框")
    return index, color, bbox


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def supplement_clearance(rows, table_z_mm):
    """Screen actual joint/width samples and midpoints from approach through withdrawal."""
    model, hulls = collision_model()
    links = (*FINGERS, "gripper_base")
    minimum = {link: math.inf for link in links}
    previous = None
    for row in rows:
        if row[0] not in ("approach_face", "realign_before_push", "adjust_push_width", "touch", "push", "clear", "home_retreat"):
            continue
        q = np.r_[row[9:15], row[-1] / 1000]
        for sample in (q,) if previous is None else ((previous + q) / 2, q):
            transforms = model.transforms(sample)
            for link in links:
                z = world_vertices(link, transforms, hulls)[:, 2].min() * 1000
                minimum[link] = min(minimum[link], float(z - table_z_mm))
        previous = q
    if min(minimum.values()) <= POSITION_TOLERANCE_M * 1000 or not all(map(math.isfinite, minimum.values())):
        raise ValueError(f"补采轨迹未通过夹指及掌部桌面净空预检 {minimum}")
    return minimum


def prepare_placement(side, x_offset_mm, push_mm, execute_hardware, *, supplement=None):
    task = load_task("place_on_table")
    if not {"global_d455", "wrist_d435_1"} <= task["selected_cameras"].keys() or not all(
        task["signals"].get(k) for k in ("joint_angles", "tcp_pose", "gripper_feedback", "action")
    ):
        raise ValueError("专家采集需要双相机及完整反馈和动作通道")
    vision = json.loads((PROJECT / "config/expert_table.json").read_text())
    geometry = measured_geometry(vision)
    vision.pop("push_geometry")
    trajectory = PROJECT / task["trajectory"]
    pickup = plan_pick(trajectory, side=side)
    rows = plan(x_offset_mm, push_mm, geometry["contact_dy_mm"], geometry["contact_dz_mm"],
                release_y_offset_mm=geometry["release_y_offset_mm"],
                release_z_offset_mm=geometry["release_z_offset_mm"], pickup=pickup, supplement=supplement)
    _, clearance = push_clearance(rows, geometry["table_z_mm"])
    task.update(expert="table_edge_70mm" if push_mm == 70 else "table_edge", recording_start="P5_settled", parameters=dict(side=side, x_offset_mm=x_offset_mm, execute=execute_hardware, **geometry), vision=vision, push_mm=push_mm,
                carry_timing=carry_summary(rows), post_release_timing=post_release_summary(rows), push_width_mm=PUSH_WIDTH_MM,
                placement_rate_hz=PLACEMENT_RATE_HZ, stage_speed_overrides_m_s=STAGE_SPEED_M_S,
                trajectory_sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest(),
                release_record=str(RELEASE_RECORD), release_sha256=hashlib.sha256(RELEASE_RECORD.read_bytes()).hexdigest())
    return task, pickup, rows, vision, clearance


def finish_placement(directory, task, result, first, final, color, bbox, handover):
    # Keep the legacy frame key for readers of both placement and cycle data.
    if "cycle_id" in task:
        result["box_settle_checked"] = False
    result.update(outcome="unlabeled", box_color=color, settled_frame=final)
    mark(directory, final, bbox, method="fixture_to_table_color_change", initial_index=first)
    task.update(handover=handover, target={"camera": "global_d455", "image": f"global_d455.mp4#frame={first}",
                "settled_frame_index": final, "bbox_xyxy_px": bbox, "mark": "placement_mark/bbox.json"})
    save(directory/"episode.json", task)
    result.update(outcome="success", placement_mark="placement_mark/bbox.json")


def home_retreat(rows):
    """Continue backwards along the checked push line until outside the table edge."""
    last = rows[-1]
    back = next(r for r in rows if r[0] == "approach_face")
    return plan_home_retreat(last[2:5], back[2:5], last[5:9], last[9:15], last[-1])


def plan_home_retreat(start, goal, quat, joints, width_mm):
    """Keep the measured tool attitude while withdrawing to the table exterior."""
    start, goal = np.array(start), np.array(goal)
    rotation = Rotation.from_quat(quat)
    solver = fixture_ik(offline_joint_limits())
    joints = np.array(joints)
    retreat = []
    for phase, xyz, rot in samples(start, goal, rotation, rotation):
        flange = offset_pose([*xyz, *euler_xyz(rot)], -TCP_OFFSET[2])
        joints = solver.solve(flange, [joints], continuity_seed=joints)
        retreat.append(["home_retreat", phase, *xyz, *rot.as_quat(), *joints, width_mm])
    return retreat


def check_home_sweep(start_q, width_m, outside_y_m, table_z_m, *, stay_outside=False):
    """Screen the joint-space path against the table, extended to the retreat line."""
    check_joint_sweep(start_q, np.zeros(6), width_m, outside_y_m, table_z_m,
                      stay_outside=stay_outside, label="回零")


def check_joint_sweep(start_q, target_q, width_m, outside_y_m, table_z_m, *, stay_outside, label):
    """Screen the nominal joint interpolation with the given gripper opening."""
    model, hulls = collision_model()
    count = max(2, math.ceil(np.max(np.abs(np.subtract(target_q, start_q))) / .01) + 1)
    for q in np.linspace(start_q, target_q, count):
        transforms = model.transforms([*q, width_m])
        for link in hulls:
            vertices = world_vertices(link, transforms, hulls)
            if (vertices[:, 1].max() >= outside_y_m - POSITION_TOLERANCE_M
                    and (stay_outside or vertices[:, 2].min() <= table_z_m + POSITION_TOLERANCE_M)):
                raise ValueError(f"{label}路径的 {link} 未通过桌面净空预检")


def return_home(arm, pickup, retreat, table_z_m):
    pick = FixturePickup(arm, pickup)
    follow(pick, retreat, None)
    return home_joints(pick, retreat[-1][3], table_z_m)


def home_joints(pick, outside_y_m, table_z_m, *, stay_outside=False):
    arm = pick.arm
    arm.poll()
    arm.check_motion()
    start = np.array(arm.joints.msg)
    width_mm = arm.gripper_width_mm()
    check_home_sweep(start, width_mm / 1000, outside_y_m, table_z_m, stay_outside=stay_outside)
    arm.wait_for_feedback("回零预检")
    arm.check_motion()
    if np.max(np.abs(start - arm.joints.msg)) > .02 or abs(arm.gripper_width_mm() - width_mm) > 2:
        raise ValueError("回零预检期间关节或夹爪已偏离起点")
    arm.write_command(arm.robot.set_speed_percent, HOME_SDK_SPEED_PERCENT)
    # Bound the joint lead so the controller follows the screened interpolation.
    duration = max(1., 1.875 * np.max(np.abs(start)) / HOME_JOINT_SPEED_RAD_S)
    elapsed = 0.
    deadline = time.monotonic() + 30
    last = start
    while elapsed < duration:
        arm.poll()
        block = arm.motion_block()
        if block:
            raise RuntimeError(block)
        arm.observed()
        tick = time.monotonic()
        if np.max(np.abs(last - arm.joints.msg)) <= .02:
            elapsed = min(duration, elapsed + 1 / PLACEMENT_RATE_HZ)
            u = elapsed / duration
            last = start * (1 - u**3 * (10 + u * (-15 + 6*u)))
            arm.send_joints(last)
            deadline = tick + 30
        elif tick >= deadline:
            raise TimeoutError("回零跟随超时")
        time.sleep(max(0., 1 / PLACEMENT_RATE_HZ - (time.monotonic() - tick)))
    arm.still_since = None
    pick.wait("六轴回零", lambda: arm.joints_still() and max(map(abs, arm.joints.msg)) <= .02)
    return list(arm.joints.msg)


def run_placement_only(arm, directory, task, result, pickup, rows, vision, retreat, notify=None):
    evidence = execute(arm, directory, task, pickup, rows, vision, notify)
    finish_placement(directory, task, result, *evidence)
    trial = task.get("collection_trial")
    if trial and result["box_color"] != trial["color"]:
        result["outcome"] = "color_mismatch"
    result["home"] = {"status": "in_progress"}
    save(directory/"result.json", result)
    print("录制与标注已结束，空爪退出桌缘后回零，停止按钮仍有效。", flush=True)
    if notify:
        notify("放盒已停录并标注，空爪正在回零")
    try:
        home_start = time.monotonic()
        feedback = return_home(arm, pickup, retreat, task["parameters"]["table_z_mm"] / 1000)
    except BaseException as exc:
        result["home"]["status"] = "stopped" if isinstance(exc, ExpertStopped) else "failed"
        raise
    result["home"] = {"status": "complete", "joints_rad": feedback,
                      "elapsed_s": time.monotonic() - home_start}
    print(f"六轴回零并停稳，可换盒。本条结果 {result['outcome']}", flush=True)


def prepare_run(side, trial, x_offset_mm, push_mm, mass_g, execute_hardware):
    supplement = trial if trial and trial.get("supplement") else None
    task, pickup, rows, vision, clearance = prepare_placement(side, x_offset_mm, push_mm, execute_hardware,
                                                             supplement=supplement)
    retreat = home_retreat(rows)
    if supplement:
        clearance = supplement_clearance([*rows, *retreat], task["parameters"]["table_z_mm"])
        start = next(r for r in reversed(rows) if r[0] == "approach_face")
        if abs(math.degrees(start[14]) - trial["wrist_deg"]) > math.degrees(ORIENTATION_TOLERANCE_RAD):
            raise ValueError("偏姿态的逆解 J6 与计划不符")
        task.update(output_dir=str(PROJECT / "datasets/place_on_table_supplement"),
                    reference_validation="20261211_190513_act_05e34bb2", reference_goal_xyxy_px=[121, 178, 219, 271],
                    reference_lid_frame="place_on_table/20261211_123301_d29957c3604b/global_d455.mp4#frame=925",
                    reference_lid_edge_deg=8.1301, push_width_mm=rows[-1][-1],
                    setup_stages=(["carry", "open", "retreat_open"] if trial["release_yaw_deg"] else []) +
                                 ["square", "open_for_push", "observe_released_box", "approach_face"],
                    recovery_start_stage="realign_before_push" if trial["correct_before_push"] else "touch",
                    approach_to_home_clearance_mm=clearance)
        print(f"补采 S{trial['supplement']:02d} · {task['output_dir']} · 偏姿态逆解 J6 {math.degrees(start[14]):+.2f}°"
              f" · 开度 {start[-1]:g} mm · TCP (mm) {np.round(np.array(start[2:5])*1000, 1)}", flush=True)
    check_home_sweep(retreat[-1][9:15], retreat[-1][-1]/1000, retreat[-1][3], task["parameters"]["table_z_mm"]/1000)
    task.update(collection_trial=trial, mass_g=mass_g, fixture_speed_overrides_m_s=FIXTURE_SPEED_M_S,
                after_recording="withdraw_and_return_to_joint_zero",
                home_joint_speed_rad_s=HOME_JOINT_SPEED_RAD_S, home_sdk_speed_percent=HOME_SDK_SPEED_PERCENT,
                home_retreat_ramp_s=STAGE_RAMPS_S["home_retreat"])
    print(f"{side} 盒位，{len(rows)} 个轨迹样本，推程 {push_mm:g} mm，推段模型净空 (mm) {clearance}", flush=True)
    timing = carry_summary(rows)
    print(f"P5 到松爪点计划 {timing['nominal_s']:.1f} s · 推盒开度 {task['push_width_mm']:g} mm", flush=True)
    post_release = post_release_summary(rows)
    print(f"松爪后退出计划 {post_release['retreat_open']['nominal_s']:.2f} s"
          f" · 闭爪后转正计划 {post_release['square']['nominal_s']:.2f} s", flush=True)
    return task, pickup, rows, vision, retreat


def recover_after_clear(directory, parked_deg=None, *, session_control=None):
    """Return an empty gripper from the verified end of an interrupted placement."""
    from tube_box_transfer.expert_stop_window import run_with_stop_button
    from tube_box_transfer.hardware.expert_stop import ExpertStop

    episode = json.loads((directory/"episode.json").read_text())
    result = json.loads((directory/"result.json").read_text())
    with (directory/"stages.csv").open() as stream:
        stages = [row["stage"] for row in csv.DictReader(stream)]
    if (episode["task"] != "place_on_table" or stages[-2:] != ["clear", "wait_for_box_to_settle"]
            or not result.get("hold", {}).get("confirmed")):
        raise ValueError("需要已完成撤手并确认原位保持的放盒记录")
    params = episode["parameters"]
    task, pickup, _, _, retreat = prepare_run(params["side"], episode.get("collection_trial"),
                                              params["x_offset_mm"], episode["push_mm"], episode.get("mass_g"), False)
    if task["can_port"] != episode["can_port"]:
        raise ValueError("当前机械臂接口与本条记录不符")
    control = session_control if session_control is not None else ExpertStop()

    first = retreat[0]
    parked_q = np.radians(parked_deg) if parked_deg is not None else None
    table_z_m = params["table_z_mm"] / 1000
    outside_y_m = retreat[-1][3]
    if parked_q is not None:
        check_home_sweep(parked_q, first[-1] / 1000, outside_y_m, table_z_m, stay_outside=True)
        print("已预检停放位到零位的关节路径，全段位于白桌外侧。", flush=True)

    def verify_start(arm):
        pose = arm.observed()
        if not arm.joints_still():
            raise ValueError("当前机械臂尚未停稳")
        if abs(arm.gripper_width_mm() - first[-1]) > 2:
            raise ValueError("当前夹爪开度与推盒后的开度不符，请核对空爪状态")
        if parked_q is not None:
            if np.max(np.abs(parked_q - arm.joints.msg)) > .02:
                raise ValueError("当前关节位置已偏离本次预检的停放位，请重新读取位姿")
            return
        angle = (Rotation.from_quat(first[5:9]).inv() * Rotation.from_quat(pose.quat_xyzw)).magnitude()
        if (math.dist(pose.xyz_m, first[2:5]) > POSITION_TOLERANCE_M or angle > ORIENTATION_TOLERANCE_RAD
                or np.max(np.abs(np.array(arm.joints.msg) - result["hold"]["feedback_rad"])) > .02):
            raise ValueError("当前位姿与已确认的撤手位不符，请核对现场")

    def home_only():
        with piper_session(task["can_port"]) as arm, control.attached(arm):
            arm.poll()
            fault = arm.controller_fault()
            if fault:
                raise ValueError(fault)
            if arm.joints_still() and max(map(abs, arm.joints.msg)) <= .02:
                return
            verify_start(arm)
            if parked_q is not None:
                check_home_sweep(arm.joints.msg, arm.gripper_width_mm()/1000, outside_y_m,
                                 table_z_m, stay_outside=True)
                arm.wait_for_feedback(task["can_port"])
                verify_start(arm)
            arm.ensure_can_control()
            arm.poll()
            arm.check_motion()
            verify_start(arm)
            if parked_q is None:
                return_home(arm, pickup, retreat, table_z_m)
            else:
                home_joints(FixturePickup(arm, pickup), outside_y_m, table_z_m, stay_outside=True)

    if session_control is None:
        run_with_stop_button(control, home_only, confirm_label="手已离开 · 仅恢复回零")
    else:
        control.check()
        home_only()


def home_from_parked(control, channel, outside_y_m, table_z_m):
    """Home an operator-confirmed empty arm wholly outside the white table."""
    with piper_session(channel) as arm, control.attached(arm):
        home_parked_arm(arm, channel, outside_y_m, table_z_m)


def home_parked_arm(arm, channel: str, outside_y_m: float, table_z_m: float) -> None:
    """Home within the caller's active driver lease and stop-control session."""
    fault = arm.controller_fault()
    if fault:
        raise ValueError(fault)
    if not arm.joints_still():
        raise ValueError("请先停稳机械臂")
    if arm.arm_status.teach_status == 1:
        raise ValueError("请先结束拖动示教，待机械臂停稳后再回零")
    if max(map(abs, arm.joints.msg)) <= .02:
        return
    start = np.array(arm.joints.msg)
    width_mm = arm.gripper_width_mm()
    check_home_sweep(start, width_mm / 1000, outside_y_m, table_z_m, stay_outside=True)
    arm.wait_for_feedback(channel)
    if np.max(np.abs(start - arm.joints.msg)) > .02 or abs(arm.gripper_width_mm() - width_mm) > 2:
        raise ValueError("预检期间机械臂或夹爪已移动，请重新核对现场")
    arm.ensure_can_control()
    # Screen again from the measured CAN-controlled pose after the handoff.
    home_joints(FixturePickup(arm, None), outside_y_m, table_z_m, stay_outside=True)


def collect_one(trial, side, mass_g, control, notify):
    from tube_box_transfer.placement_session import read_progress

    taught, = load_points(RELEASE_RECORD)
    prepared = prepare_run(side, trial if trial["trial"] else None,
                           trial["x_mm"] - 1000 * taught.xyz_m[0], trial["push_mm"], mass_g, True)
    task, pickup, rows, vision, retreat = prepared
    control.check()
    with piper_session(task["can_port"]) as arm, control.attached(arm):
        # Recheck under the exclusive driver lease in case a second panel was open.
        previous = read_progress(Path(task["output_dir"])).get(trial["trial"])
        if previous and previous.complete:
            raise ValueError("该编号已有完整示范，请选择待采编号")
        if trial["trial"] and max(map(abs, arm.joints.msg)) > .02:
            raise ValueError("编号采集须从已停稳的零位开始，请先恢复回零")
        return record_one(arm, task, pickup, rows, vision, retreat, control, notify)


def record_one(arm, task, pickup, rows, vision, retreat, control, notify):
    directory = Path(task["output_dir"]) / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:12]}"
    directory.mkdir(parents=True, exist_ok=False)
    print(f"本条示范 {directory}", flush=True)
    save(directory/"episode.json", task)
    result = {"outcome": "interrupted"}
    save(directory/"result.json", result)
    try:
        notify("正在从盒座取盒，P5 停稳后录制放盒")
        run_placement_only(arm, directory, task, result, pickup, rows, vision, retreat, notify)
        control.check()
        return result["outcome"]
    except ExpertStopped:
        result["stop_reason"] = "operator_stop"
        raise
    except BaseException as exc:
        result["error"] = str(exc) or type(exc).__name__
        raise
    finally:
        if result.get("error") or result.get("stop_reason"):
            control.request()
        if control.report is not None:
            result["hold"] = control.report
        save(directory/"result.json", result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--execute", action="store_true", help="打开常驻采集面板，每条由操作员确认")
    cli.add_argument("--recover-clear-from", type=Path, help="先由操作员确认从此放盒记录的撤手位回零")
    cli.add_argument("--recover-parked-deg", nargs=6, type=float, metavar="DEG",
                     help="配合恢复记录，从已核对的桌外停放位直接回零，按 1 至 6 轴输入实测角度")
    cli.add_argument("--recover-on-start", action="store_true", help="确认本条采集后，先恢复到已预检的起点，再连续取盒")
    cli.add_argument("--side", choices=["right", "left"], default="right")
    target = cli.add_mutually_exclusive_group()
    target.add_argument("--x-offset-mm", type=float)
    target.add_argument("--trial", type=int, choices=range(1, 51), metavar="1..50")
    target.add_argument("--supplement", type=int, choices=range(1, 13), metavar="1..12", help="右侧红盒补采，单条确认并单独存储")
    cli.add_argument("--mass-g", type=float, help="盒子含配重的实测总质量（克）")
    args = cli.parse_args()
    if args.x_offset_mm is not None and not math.isfinite(args.x_offset_mm):
        cli.error("X 偏移必须有限")
    if args.mass_g is not None and (not math.isfinite(args.mass_g) or args.mass_g <= 0):
        cli.error("盒子总质量必须为有限正数")
    trials = json.loads((PROJECT/"config/placement_50.json").read_text())
    trial = next((row for row in trials if row["trial"] == args.trial), None)
    taught, = load_points(RELEASE_RECORD)
    reference_x = 1000 * taught.xyz_m[0]
    if args.supplement:
        if args.side != "right" or args.recover_clear_from or args.recover_parked_deg or args.recover_on_start:
            cli.error("补采使用右侧盒座，恢复回零请单独运行")
        trial, = (row for row in json.loads((PROJECT / "config/placement_supplement_12.json").read_text())
                  if row["supplement"] == args.supplement)
        if args.execute:
            from tube_box_transfer.expert_stop_window import run_with_stop_button
            from tube_box_transfer.hardware.expert_stop import ExpertStop
            control = ExpertStop()
            run_with_stop_button(control, lambda: collect_one(trial, "right", args.mass_g, control, print),
                                 confirm_label=f"右侧红盒已就位 · 开始补采 S{args.supplement:02d}",
                                 confirm_status="确认机械臂在静止零位、夹爪为空、手已离开。")
            return
    if not args.execute:
        offset = trial["x_mm"] - reference_x if trial else args.x_offset_mm or 0.
        prepare_run(args.side, trial, offset, trial["push_mm"] if trial else 70., args.mass_g, False)
        print("离线预检完成。")
        return

    if args.recover_parked_deg is not None and (not args.recover_clear_from or not all(map(math.isfinite, args.recover_parked_deg))):
        cli.error("停放位恢复需要撤手记录和六个有限关节角")
    if args.recover_on_start and not args.recover_clear_from:
        cli.error("随采集恢复需要指定撤手记录")
    recovery_pending = args.recover_on_start
    if args.recover_clear_from and not recovery_pending:
        recover_after_clear(args.recover_clear_from, args.recover_parked_deg)
    from tube_box_transfer.placement_session import open_session
    preferred = args.trial
    if args.x_offset_mm is not None:
        trials.insert(0, dict(trial=0, color=None, weight_tier=None,
                              x_mm=reference_x + args.x_offset_mm, push_mm=70.))
        preferred = 0
    config = json.loads((PROJECT/"config/box_cycle.json").read_text())
    def taught_axis(n, axis):
        point, = load_points(PROJECT/config["points"][str(n)]["record"])
        return point.xyz_m[axis] * 1000
    geometry = measured_geometry(json.loads((PROJECT/"config/expert_table.json").read_text()))
    contact, = load_points(PROJECT/geometry["contact_record"])
    bounds = ((taught_axis(2, 0), taught_axis(3, 0)),
              (config["push_min_mm"], taught_axis(4, 1) - contact.xyz_m[1]*1000))
    def collect(trial, side, mass_g, control, notify):
        nonlocal recovery_pending
        if recovery_pending:
            notify("正在从已核对的停放位对齐采集起点，随后取盒")
            recover_after_clear(args.recover_clear_from, args.recover_parked_deg, session_control=control)
            recovery_pending = False
        return collect_one(trial, side, mass_g, control, notify)

    task = load_task("place_on_table")

    def home(control):
        nonlocal recovery_pending
        home_from_parked(control, task["can_port"], taught.xyz_m[1] - TABLE_RETREAT_M,
                         geometry["table_z_mm"] / 1000)
        recovery_pending = False

    open_session(trials, Path(task["output_dir"]), preferred, args.side, args.mass_g, bounds, collect, home)


if __name__ == "__main__":
    try:
        main()
    except ExpertStopped as exc:
        raise SystemExit(str(exc))
