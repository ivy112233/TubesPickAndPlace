#!/usr/bin/env python3
"""Record a table pickup to P5, optionally paired with a preceding placement."""
import argparse
import logging
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import math
from pathlib import Path
import random
import sys
import time
from uuid import uuid4

import expert_table as place
import expert_table_pick as pick
from collect_episode import PROJECT, load_task
from plan_table_placement import PUSH_UPRIGHT, RELEASE_RECORD, stage_clock
from tube_box_transfer.hardware.piper_can import ARM_JOINTS, STILL_WINDOW_S, piper_session
from tube_box_transfer.motion.back_contact import (
    REVERSE_TILT_DEG, check_back_path, check_pickup_setup, collision_model, parallel_contact, FINGERS, world_vertices,
)
from tube_box_transfer.motion.fixture_kinematics import POSITION_TOLERANCE_M
from tube_box_transfer.skills.fixture_pick import solve_waypoint
from common.diagnostics import TaskError, configure_logging
from tube_box_transfer.motion.teaching import Point, load_points

CONFIG = PROJECT / "config/box_cycle.json"
logger = logging.getLogger("tube_box_transfer.box_cycle")
sys.path.append(str(PROJECT.parents[1] / "scripts"))
SETUP_MOVES = ("front_above", "pickup_start")
RECORDED_MOVES = ("back_above", "back_contact", "push_out", "push_clear",
                  "grasp_above", "grasp_pre", "grasp", "lift", "handover")
MOVES = SETUP_MOVES + RECORDED_MOVES


def verify_box_binding(task):
    """Compare the whole original B snapshot, including Linux ifindex and USB path."""
    import record_real as station

    if task.get("arm") != "B" or not task.get("can_transport"):
        raise RuntimeError("缺少搬运臂 B 的 USB-CAN 绑定，禁止使用默认接口")
    station.verify_binding(task)


def box_write_guard(task):
    """Recheck sysfs at dispatch time without spawning ip during the control loop."""
    import record_real as station

    link = task["can_transport"]
    channel, serial, index = link["channel"], link["serial"], link["ifindex"]
    interface = station.can_binding.NET / channel
    index_path = interface / "ifindex"
    serial_path = interface / "device/../serial"

    def check():
        try:
            actual_index = int(index_path.read_text())
            actual_serial = serial_path.read_text().strip()
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"无法核验搬运臂 B 的 USB-CAN 绑定 {channel} · {serial}") from exc
        if (actual_index, actual_serial) != (index, serial):
            raise RuntimeError(f"搬运臂 B 的 CAN 绑定发生变化，{channel} 预期 {index}/{serial}，"
                               f"实测 {actual_index}/{actual_serial}")

    return check


def bind_box_station(task, *, cameras=True):
    """Use the workstation's B bindings only for live sessions. Keep offline planning device-free."""
    import record_real as station

    link = dict(station.transport("B"))
    if (type(link.get("ifindex")) is not int or link["ifindex"] <= 0
            or not isinstance(link.get("channel"), str) or not link["channel"].strip()
            or not isinstance(link.get("serial"), str) or not link["serial"].strip()):
        raise RuntimeError("搬运臂 B 的 USB-CAN 身份不完整，无法绑定")
    task.update(arm="B", can_port=link["channel"], can_transport=link)
    logger.info("搬盒臂 B · %s · USB-CAN %s · ifindex %d", link["channel"], link["serial"], link["ifindex"])
    if cameras:
        specs = station.camera_specs("B", None)
        selected = task["selected_cameras"]
        # Keep the dataset channel name stable while using B's physical D435i.
        wrist = specs["wrist_d435i"]
        selected["wrist_d435_1"] = dict(selected["wrist_d435_1"], serial=wrist["serial"],
                                        model=wrist["model"].lower())
        station.verify_cameras(selected)
        logger.info("腕部 D435i %s · 全局 D455 %s", wrist["serial"], selected["global_d455"]["serial"])
    return verify_box_binding


def point_record(config, n):
    path = PROJECT / config["points"][str(n)]["record"]
    p, = load_points(path)
    return p, pick.read_json(path)


def teach(number, *, reteach=False):
    task = load_task("place_on_table")
    verify_binding = bind_box_station(task, cameras=False)
    # Keep the same station lease until both the immutable sample and its pointer are saved.
    with piper_session(task["can_port"]) as arm:
        verify_binding(task)
        config = pick.read_json(CONFIG)
        key = str(number)
        entry = config["points"][key]
        if entry["record"] and not reteach:
            raise ValueError(f"点 {number} 已有示教记录 {entry['record']}")
        arm.wait_for_feedback(task["can_port"])
        p = replace(arm.observed(), name=f"point_{number}")
        width = arm.gripper_width_mm()
        if number == 7 and width <= config["grasp_command_mm"]:
            raise ValueError("点7需实际持盒，实测开度应大于空夹目标；请核对夹持指令")
        record = dict(schema_version=1, backend="piper_x", frame="base_link", tool="piper_x",
                      namespace="/box_arm", can_port=task["can_port"], points=[asdict(p)],
                      role=entry["role"], recorded_at=datetime.now().astimezone().isoformat(),
                      feedback=[dict(joint_names=ARM_JOINTS, positions=list(arm.joints.msg),
                                     pose_stamp_s=arm.pose.timestamp, joints_stamp_s=arm.joints.timestamp,
                                     gripper_stamp_s=arm.grip.timestamp, gripper_width_mm=width)])
        directory = PROJECT / "data/teaching/piper_x"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex}.json"
        place.save(path, record)
        entry["record"] = str(path.relative_to(PROJECT))
        if number == 6:
            # A newly taught endpoint supersedes the previous correction.
            entry["y_offset_mm"] = 0.0
        if number == 7:
            entry["z_offset_mm"] = 0.0
        place.save(CONFIG, config)
        print(f"已保存点 {number} · TCP XYZ(mm) {tuple(round(v*1000,2) for v in p.xyz_m)} · {path}")


def trial_bounds(points, push_min_mm, contact_y_m):
    x_low, x_high = (points[n].xyz_m[0] for n in (2, 3))
    push_max_mm = (points[4].xyz_m[1] - contact_y_m) * 1000
    if x_low >= x_high or push_max_mm < push_min_mm - 1e-9:
        raise ValueError("请核对点2/3的 X 顺序，以及点4相对正面接触位的最大推距")
    if points[6].xyz_m[1] >= points[5].xyz_m[1]:
        raise ValueError("点6的终点 Y 应小于点5的初触 Y")
    return dict(reference_push_mm=push_min_mm, push_max_mm=max(push_max_mm, push_min_mm),
                x_bounds_m=[x_low, x_high])


def sample_trial(points, push_min_mm, contact_y_m, rng, *, x_mm=None, push_mm=None, max_push=False):
    bounds = trial_bounds(points, push_min_mm, contact_y_m)
    low, high = bounds["x_bounds_m"]
    x = rng.uniform(low, high) if x_mm is None else x_mm / 1000
    if max_push:
        push_mm = bounds["push_max_mm"]
    elif push_mm is None:
        push_mm = rng.uniform(push_min_mm, bounds["push_max_mm"])
    if not (low <= x <= high and push_min_mm <= push_mm <= bounds["push_max_mm"]):
        raise ValueError(f"超出示教范围：X {low*1000:.3f}～{high*1000:.3f} mm，"
                         f"正推 {push_min_mm:.3f}～{bounds['push_max_mm']:.3f} mm")
    return dict(x_m=x, x_offset_mm=1000*(x-points[1].xyz_m[0]), push_mm=push_mm, **bounds)


def joint_margin(rows, limits):
    """Smallest angular distance to either joint bound among planned waypoints."""
    gap, stage, joint = min(
        (min(q - low, high - q), row[0], name)
        for row in rows for q, (name, (low, high)) in zip(row[9:15], limits.items())
    )
    return dict(stage=stage, joint=joint, margin_deg=math.degrees(gap))


def placed_trial(points, push_min_mm, contact_y_m, source):
    """Use the recorded placement instead of sampling a new box location."""
    bounds = trial_bounds(points, push_min_mm, contact_y_m)
    offset = source["parameters"]["x_offset_mm"]
    x = points[1].xyz_m[0] + offset / 1000
    push = source["push_mm"]
    low, high = bounds["x_bounds_m"]
    if not (low <= x <= high and push_min_mm <= push <= bounds["push_max_mm"]):
        raise ValueError("来源放盒的 X 或推距超出七点示教范围")
    return dict(x_m=x, x_offset_mm=offset, push_mm=push, **bounds)


def check_source(source, task):
    if source["selected_cameras"]["global_d455"]["serial"] != task["selected_cameras"]["global_d455"]["serial"]:
        raise ValueError("D455 与来源示范不一致")
    if (source.get("expert") != task["expert"] or (source.get("collection_trial") or {}).get("supplement")
            or any(source.get(key) != task[key] for key in ("trajectory_sha256", "release_sha256", "push_width_mm"))
            or any(source["parameters"].get(k) != v for k, v in task["parameters"].items() if k != "execute")):
        raise ValueError("来源示范与当前标准正推轨迹或标定不一致")


def at(p, name, *, x=None, y=None, z=None):
    xyz = tuple(v if new is None else new for v, new in zip(p.xyz_m, (x, y, z)))
    return replace(p, name=name, xyz_m=xyz)


def retrieval_points(points, trial, start, fixture):
    x = trial["x_m"]
    back = at(points[5], "back_contact", x=x,
              y=points[5].xyz_m[1] + (trial["push_mm"]-trial["reference_push_mm"])/1000)
    offset = trial.get("push_out_y_offset_mm", 0.)
    end_y = points[6].xyz_m[1] + offset / 1000
    if not (0 <= offset and end_y < points[5].xyz_m[1] and end_y < back.xyz_m[1]):
        raise ValueError("点6的 Y 偏移需非负，修正后终点须仍在反推初触位的 −Y 方向")
    end = at(back, "push_out", y=end_y)
    dz = trial.get("grasp_z_offset_mm", 0.)
    if not math.isfinite(dz) or dz < 0:
        raise ValueError("点7的抓取高度偏移需为有限非负数")
    grasp = at(points[7], "grasp", x=x, z=points[7].xyz_m[2] + dz/1000)
    high = fixture.handover.xyz_m[2]
    if high <= max(start.xyz_m[2], back.xyz_m[2], grasp.xyz_m[2]):
        raise ValueError("示教点与 P5 过渡高度不匹配，请核对过渡路径")
    pre = at(grasp, "grasp_pre", y=grasp.xyz_m[1]-.075)
    sx, sy = trial["pickup_start_xy_mm"]
    ready = Point("pickup_start", (sx/1000, sy/1000, high), tuple(PUSH_UPRIGHT.as_quat()))
    poses = (at(start,"front_above",z=high), ready, at(back,"back_above",z=high), back, end,
             at(end,"push_clear",z=high), at(pre,"grasp_above",z=high), pre, grasp,
             at(grasp,"lift",z=high), replace(fixture.handover,name="handover"))
    return {p.name:p for p in poses}


def plan_retrieval(points, trial, start, fixture, placement_rows, feedback, table_z, box_height, *, start_joints=None):
    poses = retrieval_points(points, trial, start, fixture)
    if start_joints is None:
        start_joints = placement_rows[-1][9:15]
    width = feedback["gripper_width_mm"]/1000
    lid_z = table_z + box_height
    quat, contact_z, rear_offset = parallel_contact(points[5], feedback["positions"], width, lid_z)
    for name in ("back_above", "back_contact", "push_out", "push_clear"):
        target = replace(poses[name], quat_xyzw=quat)
        if name in ("back_contact", "push_out"):
            target = at(target, name, z=contact_z)
        poses[name] = target
    # The contacted front face is at least as far in Y as the nearest finger vertex.
    front = next(row for row in reversed(placement_rows) if row[0] == "push")
    model, hulls = collision_model()
    front_frames = model.transforms([*front[9:15],front[-1]/1000])
    near = min(world_vertices(k,front_frames,hulls)[:,1].min() for k in FINGERS)
    solver = pick.fixture_ik(pick.offline_joint_limits())
    setup = pick.plan_moves(start, start_joints, poses, SETUP_MOVES)
    ready = poses["pickup_start"]
    # Select one IK branch independently of the previous placement and its retreat.
    ready_joints = solve_waypoint(solver, ready, feedback["positions"])
    if math.dist(setup["pickup_start"][-1][9:15], ready_joints) > 1e-5:
        raise ValueError("撤手路径无法连续到达统一起点的指定关节姿态")
    # On the front side the taught push TCP is behind the contacting fingertips.
    # The back-side bound 'near' also includes the finger roots, behind the retreat.
    check_pickup_setup(setup, placement_rows[-1][-1]/1000, front[3], table_z, lid_z)
    # Never fall back to a skewed attitude to satisfy a joint limit.
    paths = pick.plan_moves(ready, ready_joints, poses, RECORDED_MOVES)
    checks = check_back_path(paths, poses, width, near, rear_offset, table_z, lid_z)
    return poses, setup | paths, dict(alignment="base_x", tilt_deg=REVERSE_TILT_DEG,
                                      contact_z_mm=contact_z*1000, lid_z_mm=1000*lid_z, **checks)


def run_pair(arm, place_dir, pick_dir, task, fixture, rows, vision, table_points, paths, jaw, *, notify=None):
    placement_result = dict(outcome="interrupted")
    place.save(place_dir/"episode.json", task)
    place.save(place_dir/"result.json", placement_result)
    try:
        if notify:
            notify("正在核对盒座颜色并取盒，P5 停稳后录制放盒")
        observation = place.execute(arm, place_dir, task, fixture, rows, vision, notify)
        sample = task.get("cycle_sample")
        if sample and observation[2] != sample["color"]:
            placement_result.update(outcome="color_mismatch", box_color=observation[2])
            raise ValueError("放盒颜色与配对计划不符，已取消取盒")
        place.finish_placement(place_dir, task, placement_result, *observation)
    except BaseException as exc:
        placement_result["error"] = str(exc)
        raise
    finally:
        place.save(place_dir/"result.json", placement_result)
    arm.check_cancelled()
    _, target, _, _ = pick.placement_context(place_dir)
    if notify:
        notify("放盒已完成，正在移至统一取盒起点，请留意盒子位置")
    record_pickup(arm, pick_dir, task, fixture, vision, table_points, paths, jaw, target,
                  paired=True, notify=notify)


def record_pickup(arm, pick_dir, task, fixture, vision, table_points, paths, jaw, target, *,
                  paired=False, notify=None):
    pick_dir.mkdir(parents=True, exist_ok=False)
    print(f"白桌取盒示范 {pick_dir}", flush=True)
    pickup_task = dict(task, task="pick_from_table", expert="table_pick_cycle", prepare="placed_box",
                       output_dir=str(pick_dir.parent), source=target, recording_start="pickup_start_settled",
                       recording_end="handover_settled", source_box_recheck=not paired,
                       table_pick_profile=jaw, resolved_table_points={k:asdict(v) for k,v in table_points.items()})
    if not paired:
        pickup_task["source_jitter_px"] = vision["settle_jitter_px"]
    # The placement target and its handover are retained in the paired placement episode.
    for key in ("target", "handover"):
        pickup_task.pop(key, None)
    result = dict(outcome="interrupted", recording="incomplete", fixture_return="skipped")
    place.save(pick_dir/"episode.json", pickup_task)
    place.save(pick_dir/"result.json", result)
    try:
        pick.capture_to_p5(arm, pick_dir, pickup_task, jaw, fixture, paths, result, RECORDED_MOVES,
                           setup_moves=SETUP_MOVES, notify=notify)
        result["outcome"] = "success"
    except BaseException as exc:
        result["error"] = str(exc)
        raise
    finally:
        place.save(pick_dir/"result.json", result)


def main():
    configure_logging("tube_box_transfer")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--teach", type=int, choices=range(2,8), metavar="2..7")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--reteach", action="store_true", help="重新示教该点，保留原始记录")
    parser.add_argument("--trial", type=int, choices=range(1, 51), metavar="1..50",
                        help="预检配对计划编号，搭配 --execute 在采集面板中预选")
    parser.add_argument("--panel", action="store_true", help="打开配对面板，未加 --execute 时仅离线预检")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--x-mm", type=float, help="指定示教范围内的松爪 X（mm）")
    distance = parser.add_mutually_exclusive_group()
    distance.add_argument("--push-mm", type=float, help="指定示教范围内的正推行程（mm）")
    distance.add_argument("--max-push", action="store_true", help="测试点4示教的最大正推行程，仍需通过取放预检")
    parser.add_argument("--side", choices=["left","right"])
    parser.add_argument("--pick-only", type=Path, metavar="放盒目录",
                        help="从已完成放盒的撤手位开始，只采集白桌取盒到 P5")
    args = parser.parse_args()
    numbered = args.trial is not None or args.panel
    custom = (args.pick_only or args.teach is not None or args.seed is not None
              or (args.side is not None and not numbered)
              or args.x_mm is not None or args.push_mm is not None or args.max_push)
    if custom and numbered:
        parser.error("编号和面板模式使用计划中的点位，不能指定其他点位、种子、示教或单独取盒")
    if (args.pick_only or args.teach is not None) and (args.x_mm is not None or args.push_mm is not None or args.max_push):
        parser.error("指定 X 和正推行程只适用于配对采集")
    if args.pick_only and (args.teach is not None or args.seed is not None or args.side is not None):
        parser.error("--pick-only 使用来源示范的盒侧和落点，不能与 --teach、--seed 或 --side 同用")
    if args.reteach and args.teach is None:
        parser.error("--reteach 需要指定 --teach 点号")
    if args.teach is not None:
        teach(args.teach, reteach=args.reteach)
        return
    try:
        if numbered or (args.execute and not custom):
            numbered_session(args)
        else:
            run_cycle(args)
    except (ValueError, TaskError) as exc:
        parser.error(str(exc))


@dataclass(frozen=True)
class P5Handover:
    target: tuple
    jaw: dict
    transport: dict

    def check_pose(self, arm):
        """Verify the handover only when the operator requests a release."""
        arm.check_motion()
        if not arm.joints_still() or int(arm.arm_status.teach_status) not in (0, 2):
            raise ValueError("请确认 B 臂在 P5 停稳且未进入示教或回放")
        pose = arm.observed()
        if not all(map(math.isfinite, (*pose.xyz_m, *pose.quat_xyzw, *arm.joints.msg))):
            raise ValueError("P5 位姿反馈无效")
        pick.check_start(self.target, pose, arm.joints.msg, label="本组 P5 交接位", joint_tol=.02)


def release_at_p5(handover, control):
    """One operator-requested gripper action after both recordings are closed."""
    control.check()
    task = load_task("place_on_table")
    verify = bind_box_station(task, cameras=False)
    if task["can_transport"] != handover.transport:
        raise ValueError("B 臂 CAN 绑定与本组录制时不一致")
    channel = task["can_port"]
    opened = handover.jaw["open_width_mm"]
    with piper_session(channel) as arm:
        verify(task)
        control.check()
        arm.wait_for_feedback(channel)
        handover.check_pose(arm)
        fixture = place.FixturePickup(arm, None)
        fixture.check_gripper()
        if arm.gripper_width_mm() < opened - 2:
            # Gate this single write without attaching the arm's MoveJ stop handler.
            control.write(arm.set_gripper_width, opened)
        # A retry after a missed acknowledgement only checks the already-open jaw.
        deadline = time.monotonic() + 5
        since = None
        while time.monotonic() < deadline:
            control.check()
            arm.poll()
            handover.check_pose(arm)
            fixture.check_gripper()
            if abs(arm.gripper_width_mm() - opened) <= 2:
                if since is None:
                    since = arm.grip.timestamp
                if arm.grip.timestamp - since >= STILL_WINDOW_S:
                    control.check()
                    print(f"P5 已松爪至 {opened:g} mm，等待人工换盒。", flush=True)
                    return
            else:
                since = None
            time.sleep(.01)
        raise TimeoutError("P5 松爪开度未确认，请核对夹爪反馈")


def ready_for_cycle(arm, channel, *, startup=False):
    """Confirm an idle B arm. Never take over from active teaching or playback."""
    arm.wait_for_feedback(channel)
    if fault := arm.controller_fault():
        raise ValueError(fault)
    if int(arm.arm_status.teach_status) not in (0, 2):
        raise ValueError("请先结束示教或回放，待空爪停稳后再开始本组")
    if not arm.joints_still():
        raise ValueError("请等待 B 臂停稳")
    if startup and not arm.joints_enabled():
        return False  # Enabling a disabled arm requires the operator's Start click.
    if arm.motion_block():
        arm.ensure_can_control()
        arm.wait_for_feedback(channel)
    arm.check_motion()
    if not arm.joints_still() or int(arm.arm_status.teach_status) not in (0, 2):
        raise ValueError("未确认 CAN 接管后停稳并退出示教")
    return True


def prepare_panel_can(control):
    """Take over with a measured hold only. Disconnect leaves CAN mode active."""
    control.check()
    task = load_task("place_on_table")
    verify = bind_box_station(task, cameras=False)
    channel = task["can_port"]
    with piper_session(channel) as arm, control.attached(arm):
        verify(task)
        control.check()
        if not ready_for_cycle(arm, channel, startup=True):
            return "B 臂尚未全部使能，点击「开始本组」后会自动使能并接管 CAN。"
        control.check()
    print("B 臂 CAN 已就绪，等待开始本组", flush=True)
    return "B 臂 CAN 已就绪。确认空爪、盒座和路径净空后点击「开始本组」。"


def prepare_cycle_start(arm, channel, fixture, outside_y_m, table_z_m, notify):
    """Only P5 needs the zero waypoint to clear the overhead fixture view."""
    notify("正在确认 B 臂 CAN 控制，接管后自动继续")
    ready_for_cycle(arm, channel)
    pose = arm.observed()
    if not all(map(math.isfinite, (*pose.xyz_m, *pose.quat_xyzw, *arm.joints.msg))):
        raise ValueError("起点位姿反馈无效")
    at_p5 = math.dist(pose.xyz_m, fixture.handover.xyz_m) <= POSITION_TOLERANCE_M
    if at_p5:
        notify("B 臂在 P5，先空爪回零，检测盒座后 MoveJ 到 P0")
        print("起点 P5 · 先回零再前往 P0", flush=True)
        place.home_parked_arm(arm, channel, outside_y_m, table_z_m)
        arm.wait_for_feedback(channel)
        arm.check_motion()
        if (not arm.joints_still() or max(map(abs, arm.joints.msg)) > .02
                or int(arm.arm_status.teach_status) not in (0, 2)):
            raise ValueError("未确认六轴在零位停稳并退出示教，已取消盒座检测和取盒")
        notify("六轴已在零位停稳，准备检测盒座后 MoveJ 到 P0")
    else:
        notify("B 臂不在 P5，跳过回零，检测盒座后直接 MoveJ 到 P0")
        print("起点非 P5 · 跳过回零，直接前往 P0", flush=True)
    start = list(arm.joints.msg)
    place.check_joint_sweep(start, fixture.overhead_joints_rad, .090, outside_y_m, table_z_m,
                            stay_outside=True, label="前往 P0")
    return dict(via_zero=at_p5, p0_start_rad=start)


def numbered_session(args):
    from tube_box_transfer.cycle_session import load_cycle_plan, read_cycle_progress
    from tube_box_transfer.placement_session import COLORS, SIDES, WEIGHTS, open_session

    plan = load_cycle_plan(PROJECT/"config/box_cycle_50.json")
    default_side = args.side or plan["side"]
    place_root = Path(load_task("place_on_table")["output_dir"])
    pick_root = PROJECT/"datasets/pick_from_table"

    def progress():
        return read_cycle_progress(place_root, pick_root, plan)

    def collect(row, side, mass, control, notify):
        if side not in SIDES.values() or row != plan["trials"][row["trial"]-1]:
            raise ValueError("所选点位与配对计划不符")
        label = next(name for name, value in SIDES.items() if value == side)
        print(f"配对 #{row['trial']:02d} · {row['cell']} · {label}盒座 · "
              f"{COLORS[row['color']]}盒 · {WEIGHTS[row['weight_tier']]}载", flush=True)
        request = argparse.Namespace(**vars(args))
        request.side, request.x_mm, request.push_mm = side, row["x_mm"], row["push_mm"]
        return run_cycle(request, sample=row, plan=plan, mass=mass, control=control,
                         notify=notify, progress=progress)

    if not args.execute and not args.panel:
        return collect(plan["trials"][args.trial-1], default_side, None, None, None)
    bounds = plan["taught_bounds_mm"]
    open_session(plan["trials"], place_root, args.trial, default_side, None,
                 (bounds["release_x"], bounds["push"]), collect, None,
                 cycle_progress=progress, preview=not args.execute,
                 release=release_at_p5 if args.execute else None,
                 startup=prepare_panel_can if args.execute else None)


def run_cycle(args, *, sample=None, plan=None, mass=None, control=None, notify=None, progress=None):
    config = pick.read_json(CONFIG)
    missing = [n for n, spec in config["points"].items() if not spec["record"]]
    if missing:
        msg = "待示教点 " + "、".join(missing)
        if args.execute or sample:
            raise ValueError(msg)
        print(msg)
        return
    if (PROJECT / config["points"]["1"]["record"]).resolve() != RELEASE_RECORD.resolve():
        raise ValueError("点1须与放盒规划使用同一松爪记录")
    points, records = {}, {}
    for n in range(1,8):
        points[n], records[n] = point_record(config,n)
    geometry = pick.read_json(PROJECT/"config/expert_table.json")["push_geometry"]
    contact, = load_points(PROJECT/geometry["contact_record"])
    if args.pick_only:
        source, target, start, joints = pick.placement_context((PROJECT / args.pick_only).resolve())
        trial = placed_trial(points, config["push_min_mm"], contact.xyz_m[1], source)
        side = source["parameters"]["side"]
        seed = None
    else:
        seed = args.seed
        if seed is None and not sample:
            seed = random.SystemRandom().getrandbits(64)
        trial = sample_trial(points, config["push_min_mm"], contact.xyz_m[1], random.Random(seed),
                             x_mm=args.x_mm, push_mm=args.push_mm, max_push=args.max_push)
        side = args.side or "right"
        joints = None
    trial["push_out_y_offset_mm"] = config["points"]["6"].get("y_offset_mm", 0.)
    trial["grasp_z_offset_mm"] = config["points"]["7"].get("z_offset_mm", 0.)
    trial["pickup_start_xy_mm"] = config["pickup_start_xy_mm"]
    # The reverse clearance check uses the last push pose even for pickup-only runs.
    print(f"预检 X={trial['x_m']*1000:.3f} mm，正推 {trial['push_mm']:.3f} mm"
          f"（示教上限 {trial['push_max_mm']:.3f} mm）", flush=True)
    try:
        task, fixture, rows, vision, _ = place.prepare_placement(
            side, trial["x_offset_mm"], trial["push_mm"], args.execute and not args.pick_only)
    except (TaskError, ValueError) as exc:
        raise ValueError(f"放盒预检失败，未连接设备：{exc}")
    if control:
        control.check()
    limits = pick.offline_joint_limits()
    margins = {}
    def report_margin(label, path):
        info = joint_margin(path, limits)
        margins[label] = info
        print(f"{label} 路点最小关节余量 {info['margin_deg']:.3f}°"
              f" · {info['joint']} · {info['stage']}", flush=True)
    if not args.pick_only:
        report_margin("place_on_table", rows)
    if args.pick_only:
        check_source(source, task)
        pick.check_start(rows[-1], start, joints)
        task["parameters"]["execute"] = args.execute
        print(f"仅取盒 · 要求机械臂已在撤手终点，盒子仍在来源落点 · {args.pick_only}", flush=True)
    else:
        start = Point("start", tuple(rows[-1][2:5]), tuple(rows[-1][5:9]))
    try:
        poses, paths, attitude = plan_retrieval(points, trial, start, fixture, rows, records[5]["feedback"][0],
                                                geometry["table_z_mm"]/1000, config["box_height_mm"]/1000,
                                                start_joints=joints)
    except (TaskError, ValueError) as exc:
        raise ValueError(f"取盒预检失败，未连接设备：{exc}")
    for label, moves in (("pickup_setup", SETUP_MOVES), ("pick_from_table", RECORDED_MOVES)):
        report_margin(label, (row for name in moves for row in paths[name]))
    trial["joint_margins"] = margins
    print(f"反推双指沿 X 平行 · 倾斜 {attitude['tilt_deg']:g}° · TCP Z {attitude['contact_z_mm']:.3f} mm"
          f" · 最大偏角 {attitude['max_yaw_deg']:.5f}° · 最大前后差 {attitude['max_contact_dy_mm']:.4f} mm"
          f" · 最大高差 {attitude['max_tip_dz_mm']:.4f} mm")
    move_times = {}
    for name in MOVES:
        clock, ramp = stage_clock(paths[name], name)
        move_times[name] = float(clock[-1] + ramp)
    trial["pickup_setup_s"] = {name: move_times[name] for name in SETUP_MOVES}
    trial["pickup_stage_s"] = {name: move_times[name] for name in RECORDED_MOVES}
    approach_times = {name: move_times[name] for name in RECORDED_MOVES[:2]}
    ready_mm = tuple(round(v*1000, 3) for v in poses["pickup_start"].xyz_m)
    print(f"录制外抬升并移至统一起点 TCP {ready_mm} mm，计划 {sum(trial['pickup_setup_s'].values()):.1f} 秒")
    print(f"停稳开录，前往盒背高位 {move_times['back_above']:.2f} 秒，下降 {move_times['back_contact']:.2f} 秒，"
          f"反推开始至 P5 计划 {sum(move_times[n] for n in RECORDED_MOVES[2:]):.1f} 秒（不含调爪和停稳等待）")
    print(f"预抓和抓取 TCP Z={poses['grasp'].xyz_m[2]*1000:.2f} mm"
          f"（点7 偏移 {trial['grasp_z_offset_mm']:+.2f} mm）")
    jaw = dict(push_width_mm=records[5]["feedback"][0]["gripper_width_mm"],
               open_width_mm=config["open_width_mm"], grasp_command_mm=config["grasp_command_mm"],
               holding_check="operator")
    pick.validate_jaw(jaw, task["gripper_max_width_mm"])
    if sample:
        outside_y_m = points[1].xyz_m[1] - place.TABLE_RETREAT_M
        table_z_m = geometry["table_z_mm"] / 1000
        p5_target = tuple(paths["handover"][-1])
        place.check_home_sweep(p5_target[9:15], jaw["open_width_mm"] / 1000,
                               outside_y_m, table_z_m, stay_outside=True)
        place.check_joint_sweep([0.] * 6, fixture.overhead_joints_rad, .090, outside_y_m, table_z_m,
                                stay_outside=True, label="零位到 P0")
        print("录制前 · P5 经零位到 P0 预检通过，非 P5 起点按实测位置直接预检到 P0", flush=True)
    end_y_mm = poses["push_out"].xyz_m[1] * 1000
    trial["push_out_mm"] = poses["back_contact"].xyz_m[1] * 1000 - end_y_mm
    print(f"X={trial['x_m']*1000:.2f} mm，来源推距 {trial['push_mm']:.2f} mm，"
          f"反推 {trial['push_out_mm']:.2f} mm，终点 Y={end_y_mm:.2f} mm"
          f"（点6 偏移 {trial['push_out_y_offset_mm']:+.2f} mm），持盒停在 P5，不回座。"
          + (f" seed={seed}" if seed is not None else ""), flush=True)
    if control:
        control.check()
    if not args.execute:
        print("白桌取盒轨迹离线预检完成" if args.pick_only else "配对轨迹离线预检完成")
        return dict(trial, reverse_attitude=attitude)
    if sample:
        task.update(cycle_plan_id=plan["plan_id"], cycle_sample=sample, mass_g=mass)
        notify("预检通过，正在检查 B 臂 CAN 和双相机")
    verify_binding = bind_box_station(task)
    if sample:
        handover = P5Handover(p5_target, jaw, task["can_transport"])
    pair_id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:12]}"
    place_dir = Path(task["output_dir"]) / pair_id
    pick_dir = PROJECT/"datasets/pick_from_table"/pair_id
    task.update(cycle_id=pair_id, cycle_trial=dict(trial, seed=seed, reverse_attitude=attitude,
                                                  reverse_approach_s=approach_times), cycle_teaching=config)
    standalone = control is None
    if standalone:
        control = pick.ExpertStop()
    control.check()
    def work():
        verify_binding(task)
        with piper_session(task["can_port"]) as arm, control.attached(arm):
            verify_binding(task)
            if args.pick_only:
                record_pickup(arm, pick_dir, task, fixture, vision, poses, paths, jaw, target)
            else:
                if sample:
                    # Check again under the exclusive CAN lease in case another panel finished this row.
                    previous = progress().get(sample["trial"])
                    if previous and previous.complete:
                        raise ValueError("该编号已有完整配对，请选择待采编号")
                    control.check()
                    task["cycle_start"] = prepare_cycle_start(
                        arm, task["can_port"], fixture, outside_y_m, table_z_m, notify)
                    verify_binding(task)
                control.check()
                place_dir.mkdir(parents=True, exist_ok=False)
                run_pair(arm, place_dir, pick_dir, task, fixture, rows, vision, poses, paths, jaw, notify=notify)
    try:
        if standalone:
            pick.run_with_stop_button(control, work)
        else:
            work()
            control.check()
            saved = progress().get(sample["trial"])
            if not saved or not saved.complete:
                raise ValueError("两段落盘记录未通过配对复核，请检查采集目录")
            return handover
    finally:
        if control.report is not None:
            hold_dir = pick_dir if args.pick_only else place_dir
            if hold_dir.is_dir():
                place.save(hold_dir/"cycle_hold.json", control.report)


if __name__ == "__main__":
    main()
