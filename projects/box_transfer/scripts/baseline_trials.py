"""Randomized ACT comparisons and screened withdrawal from the measured end pose."""
from contextlib import ExitStack
import hashlib
import json
import logging
import random
import secrets
import shutil
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from collect_episode import PROJECT
from common.diagnostics.run_record import run_path
from expert_table import (RELEASE_RECORD, TABLE_RETREAT_M, check_home_sweep, load_points,
                          plan_home_retreat, return_home, save, supplement_clearance)
from tube_box_transfer.motion.act_actions import ACT_REPRESENTATIONS, BASELINE_WINDOWS
from tube_box_transfer.motion.fixture_kinematics import POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE_RAD
from tube_box_transfer.policy.live import policy_process, valid_box
from tube_box_transfer.policy.placement_finish import PostPushFinish

logger = logging.getLogger("tube_box_transfer.baseline_trials")
POLICIES = PROJECT / "output/placement_policies"
MATRIX = POLICIES / "action_matrix"


def schedule(seed, episodes, make_box, *, paired=False):
    rng = random.Random(seed)
    goals = {}
    for row in episodes:
        box = row["goal_xyxy"]
        if row["source_size"] != [640, 480] or not valid_box(box):
            raise ValueError("示范目标框规格错误")
        fixed = make_box((box[0]+box[2])//2, (box[1]+box[3])//2)
        goals.setdefault(tuple(fixed), row["trial"])
    if paired:
        order = ["act", "act-relative"]
        rng.shuffle(order)
        kinds = order + order[::-1]
        boxes = [box for box in rng.sample(list(goals), 2) for _ in range(2)]
    else:
        kinds = list(ACT_REPRESENTATIONS) * 3
        rng.shuffle(kinds)
        boxes = rng.sample(list(goals), len(kinds))
    return [dict(index=i, policy=kind, representation=ACT_REPRESENTATIONS[kind],
                 source_trial=goals[box], goal=list(box))
            for i, (kind, box) in enumerate(zip(kinds, boxes), 1)]


def shared_schedule(seed, boxes):
    if len(boxes) != 3 or len(set(map(tuple, boxes))) != 3 or not all(map(valid_box, boxes)):
        raise ValueError("需要三个不同的有效目标框")
    order = list(ACT_REPRESENTATIONS)
    random.Random(seed).shuffle(order)
    trials = []
    for i, box in enumerate(boxes):
        for kind in order[i:] + order[:i]:
            trials.append(dict(index=len(trials)+1, policy=kind, representation=ACT_REPRESENTATIONS[kind],
                               goal_index=i+1, goal=list(box)))
    return trials


def checkpoints():
    manifest = json.loads((MATRIX/"checkpoints.json").read_text())
    result = {}
    for kind, rep in ACT_REPRESENTATIONS.items():
        row = manifest[rep + "_act"]
        path = (MATRIX/rep/"act/best.pt").resolve()
        if (row["representation"] != rep or row["policy"] != "act"
                or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]):
            raise ValueError(f"{rep} 基线权重与实验清单不一致")
        result[kind] = path
    return result


def checked_retreat(pose, joints, width, peak_y, table_z):
    reference, = load_points(RELEASE_RECORD)
    outside = reference.xyz_m[1] - TABLE_RETREAT_M
    x, y, z = pose.xyz_m
    upright = Rotation.from_euler("x", -90, degrees=True)
    error = (upright.inv() * Rotation.from_quat(pose.quat_xyzw)).magnitude()
    if (not np.isfinite([x, y, z, width, peak_y, table_z, *joints]).all()
            or not 25 <= width <= 48 or error > np.deg2rad(12)
            or not .095 <= z <= .150 or not outside < y <= peak_y - PostPushFinish.min_retreat_m):
        raise ValueError("实测姿态、回撤距离或夹爪开度不符合推盒撤手状态，禁止自动回零")
    rows = plan_home_retreat(pose.xyz_m, [x, outside, z], pose.quat_xyzw, joints, width)
    if np.max(np.abs(np.diff([joints, *(r[9:15] for r in rows)], axis=0))) > .15:
        raise ValueError("退出路径关节逆解不连续")
    clearance = supplement_clearance(rows, table_z*1000)
    check_home_sweep(rows[-1][9:15], width/1000, outside, table_z)
    return rows, clearance


def home_after_finish(pick, finish, report, table_z):
    if not finish.done:
        raise ValueError("未确认撤手，禁止自动回零")
    arm = pick.arm
    # Wait for the last policy command to settle before taking the planning snapshot.
    arm.still_since = None
    arm.wait_for_feedback("撤手停稳")
    arm.check_motion()
    pick.check_gripper()
    pose, joints, width = arm.observed(), list(arm.joints.msg), arm.gripper_width_mm()
    rows, clearance = checked_retreat(pose, joints, width, finish.peak_y, table_z)
    report.update(start_joints_rad=joints, clearance_mm=clearance, outside_y_m=rows[-1][3])
    arm.wait_for_feedback("退出预检")
    arm.check_motion()
    pick.check_gripper()
    actual = arm.observed()
    delta = Rotation.from_quat(actual.quat_xyzw).inv() * Rotation.from_quat(pose.quat_xyzw)
    if (np.linalg.norm(np.subtract(actual.xyz_m, pose.xyz_m)) > POSITION_TOLERANCE_M
            or delta.magnitude() > ORIENTATION_TOLERANCE_RAD or abs(arm.gripper_width_mm()-width) > 2
            or np.max(np.abs(np.subtract(arm.joints.msg, joints))) > .02):
        raise ValueError("退出规划期间实测起点已变化")
    arm.check_cancelled()
    feedback = return_home(arm, pick.plan, rows, table_z)
    report.update(status="complete", joints_rad=feedback)


def run_batch(args, task, plan, vision, panel_class, make_box, operate, save_video):
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    roi = vision["table_roi_normalized"]
    paired = getattr(args, "paired", False)
    if getattr(args, "baseline_windows", False):
        from baseline_goals import select_goals
        centers = args.goal_centers
        boxes = ([make_box(x, y, roi) for x, y in zip(centers[::2], centers[1::2])] if centers
                 else select_goals(task, roi, make_box, seed, preview=args.execute))
        if boxes is None:
            logger.warning("已取消选框，未启动批测。")
            return
        trials = shared_schedule(seed, boxes)
        logger.info("共用位置 --seed %d --goal-centers %s", seed,
                    " ".join(f"{(x+r)//2} {(y+b)//2}" for x, y, r, b in boxes))
    else:
        audit = json.loads((POLICIES/"20261211_1412/audit.json").read_text())
        trials = schedule(seed, audit["episodes"], lambda x, y: make_box(x, y, roi), paired=paired)
    for trial in trials:
        trial["execution_steps"] = (BASELINE_WINDOWS[trial["representation"]]
                                    if getattr(args, "baseline_windows", False) else 1)
    end = getattr(args, "end_trial", None) or len(trials)
    selected = trials[args.start_trial-1:end]
    logger.info("随机种子 %d · 第 %d 至 %d 轮", seed, args.start_trial, end)
    for t in selected:
        logger.info("%02d/%d %s 执行 %d 步 目标框 %s", t["index"], len(trials), t["representation"],
                    t["execution_steps"], t["goal"])
    weights = checkpoints()
    with ExitStack() as stack:
        models = {}
        for kind in dict.fromkeys(t["policy"] for t in selected):
            checkpoint = weights[kind]
            link, horizon = stack.enter_context(policy_process(PROJECT, kind, checkpoint))
            if horizon != PostPushFinish.horizon or link.requires_goal_uv:
                raise ValueError("需要 50 步且仅通过图像接收目标框的 ACT 基线")
            models[kind] = link, horizon
        if not args.execute:
            logger.info("选定的 %d 组 ACT 权重、动作定义、GPU 推理与取盒路径预检通过。未驱动机械臂。", len(models))
            return
        root = getattr(args, "batch_root", None) or PROJECT/"output/place_on_table"
        directory = run_path(root, "baselines")
        directory.mkdir(parents=True)
        summary = dict(seed=seed, side=args.side, start_trial=args.start_trial, end_trial=end, paired=paired, trials=trials)
        save(directory/"batch.json", summary)
        logger.info("批次记录 %s", directory)
        for trial in selected:
            if shutil.disk_usage(directory).free < 4 * 1024**3:
                raise OSError("剩余空间不足 4 GiB，下一轮未启动")
            kind = trial["policy"]
            panel = panel_class(tuple(trial["goal"]), roi)
            panel.trial = trial["index"]
            panel.trial_count = len(trials)
            panel.side = args.side
            panel.set_block("正在读取机械臂反馈")
            opts = SimpleNamespace(**vars(args))
            opts.policy = kind
            opts.execution_steps = trial["execution_steps"]
            opts.baseline_trial = trial["index"]
            opts.batch_dir = directory
            opts.table_z = vision["push_geometry"]["table_z_mm"] / 1000
            link, horizon = models[kind]
            logger.info("第 %d/%d 轮 · %s · 确认空爪停稳、盒子就位、当前位置到 P0 及取放路径净空、手已离开后点击右下角启动。",
                        panel.trial, len(trials), kind)
            try:
                operate(opts, task, plan, link, horizon, weights[kind], panel)
            finally:
                if panel.directory is not None:
                    trial["directory"] = panel.directory.name
                    result = json.loads((panel.directory/"result.json").read_text())
                    trial.update(outcome=result["outcome"], home=result.get("home", {}).get("status"),
                                 held=bool((result.get("hold") or {}).get("confirmed")))
                    save(directory/"batch.json", summary)
                    save_video(panel)
            if panel.directory is None or panel.cancelled:
                logger.warning("操作员取消批测。")
                return
            if (trial.get("outcome") != "withdrawal_complete" or trial.get("home") != "complete"
                    or not trial.get("held")):
                logger.error("批次已停止。请先确认机械臂和盒子状态，下一轮不会自行启动。")
                return
        logger.info("本批次已结束，最后一轮已回零。")
