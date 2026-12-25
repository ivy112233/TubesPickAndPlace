#!/usr/bin/env python3
"""Record a table pickup through settled P5 and leave the gripper holding the box."""
import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from collect_episode import PROJECT, load_task
from expert_table import follow, save
from plan_table_placement import samples
from tube_box_transfer.expert_stop_window import run_with_stop_button
from tube_box_transfer.hardware.expert_recording import ExpertRecording, fixture_reference
from tube_box_transfer.hardware.expert_stop import ExpertStop
from tube_box_transfer.hardware.piper_can import ARM_JOINTS, STILL_WINDOW_S, piper_session
from tube_box_transfer.motion.fixture_kinematics import (
    ORIENTATION_TOLERANCE_RAD, POSITION_TOLERANCE_M, TCP_OFFSET, fixture_ik, offset_pose,
)
from tube_box_transfer.motion.teaching import Point, load_points
from tube_box_transfer.placement_vision import boxes
from tube_box_transfer.skills.fixture_pick import FixturePickup, measured_state, offline_joint_limits, plan_pick
from common.geometry import euler_xyz

PROFILE = PROJECT / "config/expert_table_pick.json"
TABLE_POINTS = ("back_above", "back_contact", "push_clear", "grasp_pre", "grasp", "lift", "handover")
TABLE_MOVES = (*TABLE_POINTS[:2], "push_out", *TABLE_POINTS[2:-1], "handover_approach", "handover")
REQUIRED = ("reference_placement", "table_teaching_record", "push_end_y_mm", "push_width_mm",
            "open_width_mm", "grasp_command_mm", "held_width_range_mm")


def read_json(path):
    return json.loads(path.read_text())


def read_last(path):
    with path.open() as stream:
        row = None
        for row in csv.DictReader(stream):
            pass
    if row is None:
        raise ValueError(f"缺少末帧反馈 {path}")
    return row


def placement_context(directory):
    manifest = read_json(directory / "episode.json")
    result = read_json(directory / "result.json")
    capture = read_json(directory / "capture.json")
    mark = read_json(directory / "placement_mark/bbox.json")
    if (manifest["task"] != "place_on_table" or result["outcome"] != "success" or not capture["complete"]
            or mark["camera"] != "global_d455" or mark["frame_index"] != result["settled_frame"]):
        raise ValueError("需要有最终 D455 标注的成功放盒示范")
    pose = read_last(directory / "tcp_pose.csv")
    joints = read_last(directory / "joint_angles.csv")
    start = Point("start", tuple(float(pose[k]) for k in ("x_m","y_m","z_m")),
                  tuple(float(pose[k]) for k in ("qx","qy","qz","qw")))
    last_action = read_last(directory / "action.csv")
    context = dict(placement=str(directory), color=result["box_color"], mark=mark,
                   gripper_target_mm=1000 * float(last_action["gripper_width_m"]))
    return manifest, context, start, [
        float(joints[k+"_rad"]) for k in ARM_JOINTS]


def resolve_table_points(profile, directory, fixture):
    """Reference case only. Resolve future placement-dependent rules here, in base_link."""
    if directory != (PROJECT / profile["reference_placement"]).resolve():
        raise ValueError("这条放盒示范尚无已配置的点位变化规则")
    path = PROJECT / profile["table_teaching_record"]
    record = read_json(path)
    if [record.get(k) for k in ("backend","frame","tool","namespace")] != [
        "piper_x","base_link","piper_x","/box_arm"
    ]:
        raise ValueError("桌面取盒需要 /box_arm 的独立 base_link TCP 示教")
    taught = load_points(path)
    pts = {p.name: p for p in taught}
    if len(pts) != len(taught) or set(TABLE_POINTS) - pts.keys():
        raise ValueError(f"示教点必须唯一并包含 {', '.join(TABLE_POINTS)}")
    contact = pts["back_contact"]
    x, y, z = contact.xyz_m
    end_y = profile["push_end_y_mm"] / 1000
    if not math.isfinite(end_y) or end_y >= y:
        raise ValueError("外推终点 Y 必须小于背面接触点 Y")
    pts["push_out"] = replace(contact, name="push_out", xyz_m=(x, end_y, z))
    # The original taught handover is only near P5. Keep it on the way to the fixed pose.
    pts["handover_approach"] = replace(pts["handover"], name="handover_approach")
    pts["handover"] = replace(fixture.handover, name="handover")
    return pts


def validate_jaw(profile, maximum):
    push, opened, command = (profile[k] for k in ("push_width_mm", "open_width_mm", "grasp_command_mm"))
    if profile.get("holding_check") == "operator":
        if not (0 <= push <= maximum and 0 <= command < opened <= maximum):
            raise ValueError("推盒、夹持或张爪指令超出允许范围")
        return
    low, high = profile["held_width_range_mm"]
    if not (0 <= push <= maximum and 0 <= command < low <= high < opened <= maximum):
        raise ValueError("请填写推盒、张爪、夹持指令及有盒时的实测开度区间，区间需能区分空夹和张爪")


def plan_moves(start, seed, pts, table_moves=TABLE_MOVES):
    """Precompute the pickup through P5 on one continuous IK branch."""
    solver = fixture_ik(offline_joint_limits())
    paths = {}
    for name in table_moves:
        goal = pts[name]
        rows = []
        for u, xyz, rot in samples(np.array(start.xyz_m), np.array(goal.xyz_m),
                                   Rotation.from_quat(start.quat_xyzw), Rotation.from_quat(goal.quat_xyzw)):
            flange = offset_pose([*xyz, *euler_xyz(rot)], -TCP_OFFSET[2])
            seed = solver.solve(flange, [seed], continuity_seed=seed)
            # follow reads the geometric/joint columns. Jaw commands are separate stages.
            rows.append([name, u, *xyz, *rot.as_quat(), *seed, None])
        paths[name] = rows
        start = goal
    return paths


def check_start(start, pose, joints, *, label="来源放盒示范的撤手终点", joint_tol=.15):
    angle = (Rotation.from_quat(start[5:9]).inv() * Rotation.from_quat(pose.quat_xyzw)).magnitude()
    if (math.dist(start[2:5], pose.xyz_m) > POSITION_TOLERANCE_M or angle > ORIENTATION_TOLERANCE_RAD
            or np.max(np.abs(np.subtract(start[9:15], joints))) > joint_tol):
        raise ValueError(f"实测起点不在{label}")


def source_box(task, image):
    mark = task["source"]["mark"]
    if list(image.shape[1::-1]) != mark["image_size_px"]:
        raise ValueError("D455 图像尺寸与来源标注不一致")
    matches = [b for color,b in boxes(image) if color == task["source"]["color"] and
               np.max(np.abs(np.subtract(b, mark["bbox_xyxy_px"]))) <= task["source_jitter_px"]]
    if len(matches) != 1:
        raise ValueError("当前 D455 未在来源位置确认同一颜色的盒子")
    return matches[0]


def capture_to_p5(arm, directory, task, profile, fixture, paths, result, table_moves=TABLE_MOVES,
                  *, setup_moves=(), notify=None):
    pick = FixturePickup(arm, fixture)
    monitor_width = profile.get("holding_check") != "operator"
    if monitor_width:
        low, high = profile["held_width_range_mm"]

    def held():
        width = arm.gripper_width_mm()
        if not low <= width <= high:
            raise ValueError(f"实测夹爪开度 {width:.3f} mm 超出持盒区间 {low:g}–{high:g} mm"
                             f"（反馈时间 {arm.grip.timestamp:.6f} s）")

    def jaw(label, target, grasp=False):
        arm.set_gripper_width(target)
        if grasp and not monitor_width:
            # Match the fixture pickup's closing dwell without inferring payload from width.
            lift_after = time.monotonic() + .5
            def closed():
                pick.check_gripper()
                return time.monotonic() >= lift_after and arm.ready_for_next()
            pick.wait(label, closed)
            return
        in_range_since = None

        def reached():
            nonlocal in_range_since
            pick.check_gripper()
            width = arm.gripper_width_mm()
            if not grasp:
                return abs(width - target) <= 2
            if not low <= width <= high:
                in_range_since = None
                return False
            stamp = arm.grip.timestamp
            if in_range_since is None:
                in_range_since = stamp
            return stamp - in_range_since >= STILL_WINDOW_S
        pick.wait(label, reached)

    initial_width = task["source"]["gripper_target_mm"]
    recheck_box = task.get("source_box_recheck", True)
    if setup_moves:
        if recheck_box:
            source_box(task, fixture_reference(task, check=arm.check_cancelled))
        if not math.isclose(initial_width, task["push_width_mm"], abs_tol=.01):
            raise ValueError("来源撤手开度与预检不一致")

    def check_width():
        if abs(arm.gripper_width_mm() - initial_width) > 2:
            raise ValueError("录制准备时实测夹爪开度与来源不一致")

    def check_ready():
        arm.wait_for_feedback(task["can_port"])
        arm.check_motion()
        pick.check_gripper()
        check_width()
        check_start(paths[table_moves[0]][0], arm.observed(), arm.joints.msg,
                    label="统一取盒录制起点", joint_tol=.02)

    arm.wait_for_feedback(task["can_port"])
    check_start(paths[(setup_moves or table_moves)[0]][0], arm.observed(), arm.joints.msg)
    if setup_moves:
        check_width()
    arm.ensure_can_control()
    if setup_moves:
        for name in setup_moves:
            print(f"录制前准备 · {name}", flush=True)
            follow(pick, paths[name], None, check_payload=check_width)
        check_ready()
    with ExpertRecording(directory, task, arm, gripper_target_mm=initial_width) as rec:
        if setup_moves:
            check_ready()
            task["pickup_start"] = asdict(measured_state(arm, "empty"))
        if recheck_box:
            index, _, image = rec.latest["global_d455"]
            task["initial_box"] = dict(camera="global_d455", frame_index=index, bbox_xyxy_px=source_box(task, image))
        if setup_moves:
            rec.stage("pickup_start_settled")
            if notify:
                notify("统一起点已停稳，正在录制取盒并前往盒背")
        save(directory/"episode.json", task)
        rec.stage("prepare_push")
        jaw("prepare_push", profile["push_width_mm"])
        for name in table_moves:
            rec.check()
            if notify and name == "push_out":
                notify("正在反推盒子至桌缘")
            if name == "grasp_pre":
                if notify:
                    notify("正在抓取，随后持盒返回 P5")
                rec.stage("open_for_grasp")
                jaw("open_for_grasp", profile["open_width_mm"])
            rec.stage(name)
            carrying = name in ("lift", "handover_approach", "handover")
            guard = held if monitor_width and carrying else None
            follow(pick, paths[name], rec, check_payload=guard)
            if name == "grasp":
                rec.stage("close_on_box")
                jaw("close_on_box", profile["grasp_command_mm"], grasp=True)
        if monitor_width:
            held()
        rec.stage("handover_settled")
        stamp = time.time_ns()
        while any(rec.latest[c][1] < stamp for c in task["selected_cameras"]):
            rec.check()
            time.sleep(.01)
        arm.poll()
        if monitor_width:
            held()
        else:
            pick.check_gripper()
        task["handover"] = asdict(measured_state(arm, "held" if monitor_width else "unknown"))
        rec.completed = True

    save(directory/"episode.json", task)
    result["recording"] = "complete"
    print("已停稳在 P5，采集完成。保持夹持指令，不回座。", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--placement", type=Path, help="本次取盒对应的成功放盒目录")
    ap.add_argument("--profile", type=Path, default=PROFILE)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    profile = read_json(args.profile)
    missing = [key for key in REQUIRED if profile.get(key) is None]
    if missing:
        print("采集阶段：" + " → ".join(TABLE_MOVES) + " → P5 持盒停稳并停录")
        print("待示教或配置：" + ", ".join(missing))
        print("复用已有七点示教单独取盒可用 ./box-arm cycle --pick-only <成功放盒目录>")
        if args.execute:
            ap.error("配置未完成，未连接设备")
        return
    source_dir = (PROJECT / (args.placement or profile["reference_placement"])).resolve()
    source, target, start, seed = placement_context(source_dir)
    task = load_task("place_on_table")
    if (set(task["selected_cameras"]) != {"global_d455","wrist_d435_1"} or
            not all(task["signals"].get(k) for k in ("tcp_pose","joint_angles","gripper_feedback","action"))):
        ap.error("桌面取盒需要双相机及完整机械臂和动作通道")
    if source["selected_cameras"]["global_d455"]["serial"] != task["selected_cameras"]["global_d455"]["serial"]:
        ap.error("D455 与来源示范不一致")
    validate_jaw(profile, task["gripper_max_width_mm"])
    side = source["parameters"]["side"]
    fixture_path = PROJECT / source["trajectory"]
    fixture_hash = hashlib.sha256(fixture_path.read_bytes()).hexdigest()
    if fixture_hash != source["trajectory_sha256"]:
        ap.error("盒座示教记录与来源版本不一致")
    fixture = plan_pick(fixture_path, side=side)
    points = resolve_table_points(profile, source_dir, fixture)
    paths = plan_moves(start, seed, points)
    print(f"已预检 {len(paths)} 段。持盒到固定 P5 停稳后结束，不松爪、不回座。")
    if not args.execute:
        return
    directory = PROJECT / "datasets/pick_from_table" / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:12]}"
    directory.mkdir(parents=True, exist_ok=False)
    print(f"本条示范 {directory}", flush=True)
    task.update(task="pick_from_table", expert="table_pick", prepare="placed_box", source=target,
                output_dir=str(directory.parent), recording_start="before_prepare_push",
                recording_end="handover_settled", table_pick_profile=profile, fixture_side=side,
                trajectory=source["trajectory"], trajectory_sha256=fixture_hash,
                resolved_table_points={k: asdict(points[k]) for k in TABLE_MOVES},
                source_jitter_px=source["vision"]["settle_jitter_px"])
    result = dict(outcome="interrupted", recording="incomplete", fixture_return="skipped")
    save(directory/"episode.json", task)
    save(directory/"result.json", result)
    control = ExpertStop()
    def work():
        with piper_session(task["can_port"]) as arm, control.attached(arm):
            capture_to_p5(arm, directory, task, profile, fixture, paths, result)
    try:
        run_with_stop_button(control, work)
        result["outcome"] = "success"
    except BaseException as exc:
        result["error"] = str(exc) or type(exc).__name__
        raise
    finally:
        if control.report is not None:
            result["hold"] = control.report
        save(directory/"result.json", result)


if __name__ == "__main__":
    main()
