#!/usr/bin/env python3
"""White-table pick validation. The default and --check-cameras never open CAN."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import csv
from functools import partial
import hashlib
from itertools import islice
import json
from pathlib import Path
import shutil
import signal
import sys
from threading import Event, Lock, Timer
import time

import cv2
import numpy as np

import box_cycle
from collect_episode import PROJECT, load_task
from common.diagnostics import TaskError, configure_logging
from common.diagnostics.run_record import event, model_info, record_run, run_path
from expert_table import TABLE_RETREAT_M, check_joint_sweep, save
from expert_table_pick import check_start
from export_placement_video import export_video
from plan_table_placement import PUSH_UPRIGHT
from validate_placement import Cameras
from tube_box_transfer.diagnostics import get_logger, log_validation_result
from tube_box_transfer.hardware.expert_recording import color_stream
from tube_box_transfer.hardware.expert_stop import ExpertStop, ExpertStopped
from tube_box_transfer.hardware.piper_can import STILL_ANGLE_RAD, STILL_WINDOW_S, piper_session
from tube_box_transfer.motion.fixture_kinematics import fixture_ik
from tube_box_transfer.motion.teaching import Point
from tube_box_transfer.policy import roll_jepa
from tube_box_transfer.policy.act_trace import ActTrace
from tube_box_transfer.policy.live import (CAMERAS, FPS, PICK_HORIZON, _act_step, draw_goal,
                                           policy_process, rollout)
from tube_box_transfer.policy.pick import PickGuard, PickTarget, table_boxes
from tube_box_transfer.skills.fixture_pick import (FixturePickup, offline_joint_limits,
                                                   plan_pick, solve_waypoint)

logger = get_logger("tube_box_transfer.validate_pick")
RUN = PROJECT/"output/pick_policies/20261224_pick50"
DATA = PROJECT/"datasets/pick_from_table"
WINDOW = "Piper B | D455 + D435i | PICK"
CAMERA_RECOVERY_S = 10.  # Only while stationary at the pickup start.
ROLL_POLICIES = roll_jepa.POLICY_VERSIONS
CHECKPOINTS = {"act": RUN/"act/best.pt", "v8c": RUN/"v8c/final.pt",
               "v8c-xyz": RUN/"v8c_xyz/final.pt",
               **{name: roll_jepa.checkpoint(PROJECT, "pick", version)
                  for name, version in ROLL_POLICIES.items()}}


def read(path):
    return json.loads(path.read_text())


def pick_horizon(policy):
    return roll_jepa.HORIZON if policy in ROLL_POLICIES else PICK_HORIZON


def verify_files(policy):
    if policy in ROLL_POLICIES:
        roll_jepa.verify_checkpoint(CHECKPOINTS[policy], "pick", ROLL_POLICIES[policy])
        summary = {"audit_sha256": "b3700fb4036054391f70a7d32d06d6c6a79dbedf60295f943a82cd42a5d9ae35"}
    else:
        summary = read(RUN/"evaluation/summary.json")
    if policy == "v8c-xyz":
        xyz = read(RUN/"v8c_xyz/evaluation/summary.json")
        if (xyz["audit_sha256"] != summary["audit_sha256"]
                or xyz["v8c_sha256"] != summary["v8c_sha256"]):
            raise ValueError("XYZ 纠偏验证记录与原版 V8-C 不匹配")
        summary = xyz
    files = {"audit": RUN/"audit.json"}
    if policy not in ROLL_POLICIES:
        files[policy] = CHECKPOINTS[policy]
    for key, path in files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != summary[key+"_sha256"]:
            raise ValueError(f"文件与已验证结果不一致 {path}")
    rows = read(RUN/"audit.json")["episodes"]
    if sorted(r["trial"] for r in rows) != list(range(1,51)):
        raise ValueError("取盒示范清单不完整")
    return rows


class Setup:
    def __init__(self, rows):
        self.task = load_task("place_on_table")
        self.task["task"] = "pick_from_table"
        self.vision = read(PROJECT/"config/expert_table.json")
        self.table_z = self.vision["push_geometry"]["table_z_mm"]/1000
        config = read(box_cycle.CONFIG)
        self.outside_y = box_cycle.point_record(config, 1)[0].xyz_m[1]-TABLE_RETREAT_M
        seed = box_cycle.point_record(config, 5)[1]["feedback"][0]["positions"]
        fixture = plan_pick(PROJECT/self.task["trajectory"])
        self.p5 = fixture.handover
        x, y = config["pickup_start_xy_mm"]
        self.pose = Point("pickup_start", (x/1000, y/1000, self.p5.xyz_m[2]), tuple(PUSH_UPRIGHT.as_quat()))
        limits = offline_joint_limits()
        self.solver = fixture_ik(limits)
        self.q = np.asarray(solve_waypoint(self.solver, self.pose, seed))
        self.width = 40.
        self.target = PickTarget(self.vision, rows)
        self.rows = rows
        self.cameras = read(DATA/rows[0]["source"]/"episode.json")["selected_cameras"]
        if (self.task["rgb_profile"] != "640x480x30" or self.task["gripper_max_width_mm"] != 90
                or self.task["motion_gain"] != .75):
            raise ValueError("取盒采集配置已变化")
        self.screen(self.q)
        self.guard = PickGuard(self.p5, limits)
        self.guard.check_joints(self.q, "取盒起点")
        logger.info("取盒起点 TCP XYZ(mm)=%s · 空爪 %g mm",
                    np.round(np.array(self.pose.xyz_m)*1000, 3), self.width)

    def screen(self, start):
        if np.shape(start) != (6,) or not np.isfinite(start).all():
            raise ValueError("起点关节无效")
        check_joint_sweep(start, self.q, self.width/1000, self.outside_y, self.table_z,
                          stay_outside=False, label="前往统一取盒起点")

    def verify_camera_ids(self, cameras):
        if any(cameras[k]["serial"] != self.cameras[k]["serial"] for k in CAMERAS):
            raise ValueError("双相机序列号与取盒示范不一致")

    def check_ready(self, arm):
        arm.check_motion()
        FixturePickup(arm, None).check_gripper()
        ref = [None, None, *self.pose.xyz_m, *self.pose.quat_xyzw, *self.q]
        check_start(ref, arm.observed(), arm.joints.msg, label="统一取盒起点", joint_tol=.02)
        if not arm.joints_still() or abs(arm.gripper_width_mm()-self.width) > 2:
            raise ValueError("未在取盒起点停稳或开度偏差过大")


def check_empty_jaw(width, force):
    if not np.isfinite([width, force]).all():
        raise ValueError("夹爪反馈无效")
    # As in the policy, only the combination of width and load suggests a box.
    if 48 <= width <= 60 and abs(force) >= .25:
        raise ValueError(f"夹爪可能持盒，开度 {width:.1f} mm，力反馈 {force:.2f}")


def check_start_feedback(setup):
    """Read existing workstation feedback only. No SDK connection or control lease."""
    import can
    import record_real as station
    from station_capture import FEEDBACK_IDS, feedback_rows

    link = station.transport("B")
    filters = [dict(can_id=i, can_mask=0x7FF, extended=False) for i in FEEDBACK_IDS]
    stop = Event()
    timer = Timer(3., stop.set)
    with can.Bus(interface="socketcan", channel=link["channel"], can_filters=filters) as bus:
        timer.start()
        try:
            rows = list(islice(feedback_rows(bus, stop), 30))
        finally:
            timer.cancel()
    if link != station.transport("B"):
        raise ValueError("读取期间 B 臂接口已改变")
    if len(rows) < 30 or any(r[17] or r[19] for r in rows):
        raise ValueError("B 臂未收到完整反馈或控制器报错")
    # station_capture.feedback_rows returns the arm_state.csv column order.
    joint_stamps = np.array([r[24:27] for r in rows], dtype=np.int64)*1e-9
    q = np.array([r[2:8] for r in rows])
    if (not np.isfinite(q).all() or np.min(joint_stamps[-1]-joint_stamps[0]) < STILL_WINDOW_S
            or np.min(np.diff(joint_stamps, axis=0)) < 0
            or np.max(np.diff(joint_stamps, axis=0)) > STILL_WINDOW_S
            or np.max(np.ptp(q, axis=0)) > STILL_ANGLE_RAD
            or time.time()-min(rows[-1][20:])*1e-9 > STILL_WINDOW_S):
        raise ValueError("未确认 B 臂连续停稳")
    width, force = rows[-1][14]*1000, rows[-1][15]
    logger.info("只读 %s · 六轴角度 %s° · 开度 %.1f mm · 力反馈 %.2f",
                link["channel"], np.rad2deg(q[-1]).round(2), width, force)
    check_empty_jaw(width, force)
    setup.screen(q[-1])
    logger.info("当前姿态 → 取盒起点 MoveJ 桌面净空预检通过 · 未接管控制，未发送指令")


def approach(arm, setup, report):
    """Use the same single MoveJ as fixture pickup, from the live CAN pose."""
    channel = setup.task["can_port"]
    report["initial_joints_rad"] = list(arm.joints.msg)
    report["initial_width_mm"] = arm.gripper_width_mm()
    report["initial_force"] = arm.grip.msg.force
    check_empty_jaw(report["initial_width_mm"], report["initial_force"])

    box_cycle.ready_for_cycle(arm, channel)
    # Enabling CAN can change resting readings. Use the settled post-takeover
    # feedback as the start of the sweep, with no home or parked waypoint.
    check_empty_jaw(arm.gripper_width_mm(), arm.grip.msg.force)
    pick = FixturePickup(arm, None)
    arm.set_gripper_width(setup.width)

    def jaw_ready():
        return pick.gripper_enabled() and abs(arm.gripper_width_mm()-setup.width) <= 2

    pick.wait("取盒起始开度", jaw_ready, timeout=4)
    arm.wait_for_feedback(channel)
    start = np.array(arm.joints.msg, dtype=float)
    report.update(approach="direct_move_j", move_j_start_rad=start.tolist(),
                  move_j_target_rad=setup.q.tolist())
    setup.screen(start)
    arm.poll()
    if not jaw_ready():
        raise ValueError("MoveJ 前未确认夹爪开度")
    logger.info("从当前位置直接 MoveJ 至取盒起点，请保持净空。")
    pick.move(setup.pose, jaw_ready, joints_rad=setup.q)
    setup.check_ready(arm)


def infer_once(setup, link, frames, box, state):
    # A fresh deque is intentional. No stationary preview can contribute to execution.
    start = time.monotonic()
    plans = deque()
    pred, _, _ = _act_step(link, 0, start+.5, frames, state, box, plans, link.action_horizon,
                           solver=setup.solver, representation="relative_tcp")
    tcp = plans[0][1][0]
    setup.guard.check_joints(pred[:6], "取盒预推理")
    if not np.isfinite(pred).all() or np.max(abs(pred[:6]-state[:6])) > .15:
        raise ValueError("模型首拍与取盒起点偏差过大")
    return dict(first_xyz_mm=(1000*tcp[:3]).round(3).tolist(), width_mm=float(pred[6]*1000),
                latency_ms=round((time.monotonic()-start)*1000,2))


def preflight(setup, link):
    # Use real unmarked images and run the exact detector, resize, IPC and IK paths.
    row = next(row for row in setup.rows if row["trial"] == 27)
    folder = DATA/row["source"]
    target = PickTarget(setup.vision, setup.rows)
    streams = [cv2.VideoCapture(str(folder/f"{name}.mp4")) for name in CAMERAS]
    try:
        for i in range(90):
            frames = tuple(stream.read()[1] for stream in streams)
            if any(frame is None for frame in frames):
                raise RuntimeError("取盒示范视频读取失败")
            match = target.update(i/FPS, frames[0])
            if match:
                break
        if (not match or match[0] != row["color"] or
                np.max(abs(np.subtract(match[1],row["goal_xyxy"]))) > 5):
            raise ValueError("取盒示范 27 未能稳定识别目标")
        state = np.r_[setup.q, setup.width/1000].astype(np.float32)
        checks = [infer_once(setup, link, frames, match[1], state) for _ in range(5)]
        logger.info("示范录像 27 · %s · 首拍 TCP XYZ(mm)=%s · 推理和逆解耗时(ms)=%s",
                    match, checks[-1]["first_xyz_mm"], [c["latency_ms"] for c in checks])
        if max(c["latency_ms"] for c in checks[1:]) >= 1000/FPS:
            raise TimeoutError("模型推理和逆解未满足 30 Hz 周期")
    finally:
        for stream in streams:
            stream.release()


@contextmanager
def camera_session(setup):
    import record_real as station
    specs = station.camera_specs("B", None)
    cameras = dict(global_d455=specs["global_d455"], wrist_d435_1=specs["wrist_d435i"])
    setup.verify_camera_ids(cameras)
    station.verify_cameras(cameras)
    with ExitStack() as stack:
        streams = {k:stack.enter_context(color_stream(cameras[k]["serial"], "640x480x30"))
                   for k in CAMERAS}
        cams = Cameras(streams)
        counts = dict.fromkeys(CAMERAS, 0)
        def count(k, *_):
            counts[k] += 1
        cams.on_frame = count
        start = time.monotonic()
        while min(counts.values()) < 45:
            cams.refresh()
            if time.monotonic()-start > 10:
                raise TimeoutError("双相机预热未完成")
            time.sleep(.002)
        cams.on_frame = None
        cams.pair(for_policy=True)
        cams.observation(1, include_frame_stamps=True)
        logger.info("双相机预检通过 · %s · 640×480 BGR8 · 收到 %s", cameras, counts)
        yield cams


class Panel:
    def __init__(self, policy, target_selection=None):
        self.policy = policy
        manual = ROLL_POLICIES.get(policy) in ("e2", "e3-c")
        self.target_selection = target_selection or ("click" if manual else "auto")
        self.lock = Lock()
        self.click = self.clicked_box = self.bound = self.shown_box = None
        self.status = "INITIALIZING | KEEP CLEAR"
        self.box = None
        self.preview = None
        self.displayed = None
        self.confirmed = None
        self.waiting = False
        self.missing_since = None
        self.ui_error = ""

    def _reset(self):
        self.preview = self.confirmed = self.displayed = self.box = None
        self.click = self.clicked_box = self.bound = self.shown_box = None

    def clear_preview(self):
        with self.lock:
            self._reset()

    def mouse(self, event, x, y, flags, target):
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            return
        with self.lock:
            if (self.target_selection != "click" or not self.waiting or self.missing_since is not None
                    or not (0 <= x < 640 and 0 <= y < 480)):
                return
            shown = self.shown_box
            self._reset()
            if event == cv2.EVENT_RBUTTONDOWN:
                self.status = "CLICK BOX OR BLUE AREA"
                return
            if shown is not None:
                left, top, right, bottom = shown[1]
                if left <= x < right and top <= y < bottom:
                    self.clicked_box = shown
            if self.clicked_box is None and cv2.pointPolygonTest(target.hull, (x, y), False) < 0:
                self.status = "CLICK BOX OR BLUE AREA"
                return
            self.click = (x, y)
            self.status = "CHECKING SELECTION"
            logger.info("D455 已选像素 %s，等待实测框和 Enter 确认", self.click)

    def eligible(self, target, match):
        """Only a stable detection can supply the prompt, even for an empty-table click."""
        with self.lock:
            if self.bound is not None and self.bound is not match:
                self._reset()
            if self.clicked_box is not None and not target.same_box(self.clicked_box, match or target.candidate):
                self._reset()
            if match is None:
                self.status = target.reason
                return False
            if self.target_selection == "click" and self.bound is None:
                if self.click is None:
                    self.status = "LEFT CLICK BOX | RIGHT CLICK TO RESET"
                    return False
                center = np.reshape(match[1], (2, 2)).mean(0)
                if self.clicked_box is None and np.max(np.abs(center - self.click)) > 2 * target.jitter:
                    self.status = "ALIGN BOX TO CROSS OR CLICK BOX"
                    return False
            self.bound = match
            return True

    def publish(self, match, prediction):
        # A click during inference must not reinstate the cancelled selection.
        with self.lock:
            if self.bound is not match:
                return False
            color, box = match
            if self.preview is not match:
                self.confirmed = None
                logger.info("已锁定 %s %s，预推理首拍 %s。等待现场按 Enter。", color, box, prediction)
            self.box = box
            self.status = f"{color.upper()} LOCKED | INFERENCE {prediction['latency_ms']:.1f} ms | CLEAR AREA + ENTER TO MOVE"
            self.preview = match
            return self.confirmed is match

    def claim(self, match):
        with self.lock:
            if match is None or self.confirmed is not match or self.preview is not match or self.bound is not match:
                return False
            self.waiting = False
            self.preview = self.confirmed = self.displayed = None
            return True

    def fresh_pair(self, cams):
        """Retry only image timeouts while parked. Never relax inference freshness."""
        try:
            frames = cams.pair(for_policy=True)
        except TimeoutError:
            now = time.monotonic()
            if self.missing_since is None:
                self.missing_since = now
            if self.confirmed is not None:
                logger.warning("画面延迟，已取消本次确认。恢复后请核对绿框并重新按 Enter。")
            self.clear_preview()
            elapsed = now-self.missing_since
            self.status = f"WAITING FOR FRESH CAMERA FRAMES | {elapsed:.1f} / {CAMERA_RECOVERY_S:g} s"
            if elapsed >= CAMERA_RECOVERY_S:
                raise TimeoutError(f"在取盒起点等待新鲜双相机画面超过 {CAMERA_RECOVERY_S:g} 秒") from None
            return None
        self.missing_since = None
        return frames

    def show(self, cams, setup):
        fresh = True
        try:
            left, right = cams.pair()
        except TimeoutError:
            if not self.waiting:
                raise
            fresh = False
            self.clear_preview()
            left = right = np.zeros((480,640,3), np.uint8)
        with self.lock:
            preview, box, click = (self.preview, self.box, self.click) if fresh else (None, None, None)
            waiting = fresh and self.waiting and self.missing_since is None
            candidate = setup.target.candidate if waiting else None
            status = self.status if fresh else "WAITING FOR FRESH CAMERA FRAMES"
        if preview is not None:
            box = preview[1]
        image = draw_goal(left, box) if box is not None else left.copy()
        if waiting and box is None:
            cv2.polylines(image, [np.rint(setup.target.hull).astype(np.int32)], True, (255,165,40), 2)
            if candidate:
                x,y,r,b = candidate[1]
                cv2.rectangle(image,(x,y),(r-1,b-1),(0,180,255),2)
            if click is not None:
                cv2.drawMarker(image, click, (255, 0, 255), cv2.MARKER_CROSS, 23, 2)
            if self.target_selection == "click":
                cv2.putText(image, "CLICK BOX OR BLUE AREA | RIGHT CLICK: RESET", (8,465),
                            cv2.FONT_HERSHEY_SIMPLEX,.53,(255,255,255),2,cv2.LINE_AA)
        pair = np.hstack((image, right))
        bar = np.full((52, pair.shape[1], 3), (36,31,25), np.uint8)
        cv2.putText(bar, self.policy.upper()+"  |  "+status, (16,33),
                    cv2.FONT_HERSHEY_SIMPLEX,.65,(242,242,242),1,cv2.LINE_AA)
        cv2.putText(bar, "ESC / SPACE: STOP", (1020,33), cv2.FONT_HERSHEY_SIMPLEX,
                    .63,(75,150,255),2,cv2.LINE_AA)
        cv2.imshow(WINDOW, np.vstack((pair,bar)))
        with self.lock:
            self.displayed = preview if self.preview is preview else None
            self.shown_box = preview or candidate

    def authorize(self):
        # The worker may have switched locks since the last UI frame.
        with self.lock:
            if self.displayed is not None and self.displayed is self.preview:
                self.confirmed = self.displayed


def wait_for_box(arm, setup, cams, link, panel, control):
    # Only use images received after reaching the start. The box may have
    # been there the entire time, so no empty frame is required.
    last = cams.latest.get(CAMERAS[0], (None, None))[0]
    panel.waiting = True
    if panel.target_selection == "click":
        logger.info("起点已停稳。左图点选稳定的盒子，或先点击蓝区指定盒心，右键撤销。仅实测绿框可放行。")
    else:
        logger.info("起点已停稳。D455 自动识别白桌上的单个盒子。")
    logger.info("等待放盒和按 Enter 不限时。画面延迟时暂停预推理，等候双相机恢复最多 %g 秒。", CAMERA_RECOVERY_S)
    logger.info("手和人员撤出、核对绿框和路径净空后，在预览窗口按 Enter 执行一次。空格、Esc 或 Q 停止。")
    while True:
        control.check()
        arm.poll()
        setup.check_ready(arm)
        stamp, left = cams.latest[CAMERAS[0]]
        frames = panel.fresh_pair(cams)
        if frames is None or stamp == last or frames[0] is not left:
            time.sleep(.005)
            continue
        last = stamp
        match = setup.target.update(stamp, left)
        if not panel.eligible(setup.target, match):
            continue
        color, box = match
        state = np.array([*arm.joints.msg, arm.gripper_width_mm()/1000], dtype=np.float32)
        prediction = infer_once(setup, link, frames, box, state)
        if panel.publish(match, prediction):
            # Confirm the same lock against the newest frame before accepting motion.
            control.check()
            if panel.fresh_pair(cams) is None:
                continue
            latest, image = cams.latest[CAMERAS[0]]
            if setup.target.update(latest, image) is not match:
                panel.clear_preview()
                continue
            return color, box, prediction


def run_pick(setup, cams, link, panel, control, verify, directory):
    task = setup.task
    horizon = pick_horizon(panel.policy)
    report = dict(policy=panel.policy, checkpoint=str(CHECKPOINTS[panel.policy]),
                  can_port=task["can_port"], can_transport=task["can_transport"], cameras=task["selected_cameras"],
                  task="pick_from_table", fps=FPS, prompt="fixed_initial_d455_box",
                  target_selection=panel.target_selection,
                  action_representation="relative_tcp", action_horizon=horizon,
                  ensemble_window_steps=link.pick_ensemble_steps,
                  match_phase_and_corrections=link.pick_phase_filter,
                  joint_limits_rad=setup.guard.bounds.tolist(),
                  p5_position_radius_mm=PickGuard.P5_RADIUS_M * 1000,
                  outcome="interrupted", events=setup.guard.events)
    if panel.policy in ROLL_POLICIES:
        report["model_version"] = ROLL_POLICIES[panel.policy].upper()
        report["feedback_history_steps"] = roll_jepa.HISTORY
    trace = None
    try:
        # Drain the trace only after the stop/hold and CAN session have unwound.
        verify(task)
        session = piper_session(task["can_port"], verify_binding=partial(verify, task))
        with ExitStack() as recording, session as arm, control.attached(arm):
            verify(task)
            control.check()
            arm.before_command = cams.pair
            panel.status = "DIRECT MOVEJ TO START | KEEP CLEAR"
            logger.info("准备从当前位置直接 MoveJ 至取盒起点，请远离运动区域。")
            event(directory, "stage", name="approach")
            approach(arm, setup, report)
            report["start_rad"] = list(arm.joints.msg)
            event(directory, "stage", name="wait_for_box", start_joints_rad=report["start_rad"])
            file = recording.enter_context((directory/"actions.csv").open("x", buffering=1))
            log = csv.writer(file)
            columns = [f"j{i}_rad" for i in range(1,7)] + ["gripper_m"]
            log.writerow(["tick", *(f"{prefix}_{k}" for prefix in ("actual","pred","sent")
                                   for k in columns), "latest_query_tick", "plan_step"])
            trace = recording.enter_context(ActTrace(directory/"act_trace.sqlite3", horizon,
                                                     relative_tcp=True, pick_routes=link.pick_phase_filter))
            while True:
                color, box, preview = wait_for_box(arm, setup, cams, link, panel, control)
                panel.status = "CHECKING TARGET | KEEP CLEAR"
                verify(task)
                arm.poll()
                setup.check_ready(arm)
                control.check()
                if panel.fresh_pair(cams) is None:
                    logger.warning("放行前画面延迟，等待恢复并重新确认。")
                    continue
                stamp, image = cams.latest[CAMERAS[0]]
                if panel.claim(setup.target.update(stamp, image)):
                    break
                panel.clear_preview()
                logger.warning("放行前目标发生变化，等待重新锁框并确认。")
            report.update(color=color, goal_xyxy_px=box, operator_click_xy_px=panel.click, preview=preview)
            event(directory, "stage", name="policy", policy=panel.policy, color=color, goal_xyxy_px=box,
                  target_selection=panel.target_selection, operator_click_xy_px=panel.click)
            if not cv2.imwrite(str(directory/"goal_d455.png"), draw_goal(image,box)):
                raise OSError("保存目标框失败")
            panel.status = "EXECUTING | FIXED START BOX | KEEP CLEAR"
            logger.info("开始单次取盒 · %s · D455 固定起始框 %s · 按空格、Esc 或 Q 停止并请求保持。",
                        panel.policy, box)
            rollout(arm, partial(cams.observation,include_frame_stamps=True), box, link,
                    "roll-jepa" if panel.policy in ROLL_POLICIES else "act-relative",
                    horizon, 90, 115, log, trace, pick_guard=setup.guard)
            if not setup.guard.done:
                raise TimeoutError("取盒 115 秒内未到达 P5")
            report["outcome"] = "p5_reached"
            control.request()
            report["p5_at_trigger"] = setup.guard.p5_at_trigger
    except ExpertStopped:
        if panel.ui_error:
            report["error"] = panel.ui_error
        elif report["outcome"] != "p5_reached":
            report["outcome"] = "operator_stop"
    except BaseException as exc:
        report["error"] = str(exc) or type(exc).__name__
        raise
    finally:
        report["hold"] = control.report
        if trace is not None:
            report["ticks_saved"] = trace.saved
        if report["outcome"] == "p5_reached" and not (control.report or {}).get("confirmed"):
            report["outcome"] = "hold_unconfirmed"
        save(directory/"result.json",report)
        if trigger := report.get("p5_at_trigger"):
            logger.info("P5 到位触发 · 第 %d 拍 · XYZ 距离 %.3f mm · 半径 %g mm · 姿态误差 %.3f°（仅记录）",
                        report["events"]["p5"], trigger["position_error_mm"], report["p5_position_radius_mm"],
                        trigger["orientation_error_deg"])
        log_validation_result(logger, "取盒", report, directory)


def execute(setup, link, policy, target_selection=None):
    panel = Panel(policy, target_selection)
    verify = box_cycle.bind_box_station(setup.task)
    setup.verify_camera_ids(setup.task["selected_cameras"])
    root = PROJECT/"output/pick_from_table"
    root.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(root).free < 8*1024**3:
        raise OSError("逐拍记录需要至少 8 GiB 可用空间")
    directory = run_path(root, policy)
    directory.mkdir()
    config = dict(policy=policy, task_config=setup.task, model=model_info(CHECKPOINTS[policy]),
                  target_selection=panel.target_selection,
                  horizon=pick_horizon(policy), ensemble_steps=link.pick_ensemble_steps,
                  match_phase_and_corrections=link.pick_phase_filter)
    if policy in ROLL_POLICIES:
        config["model_version"] = ROLL_POLICIES[policy].upper()
    with record_run(directory, task="pick_from_table", config=config):
        logger.info("本次验证记录 %s · 取盒 · %s · 选框 %s · %s", directory, policy,
                    panel.target_selection, setup.task["can_port"])
        _execute(setup, link, panel, verify, directory)


def _execute(setup, link, panel, verify, directory):
    control = ExpertStop(check_transport=box_cycle.box_write_guard(setup.task))
    logger.info("启动单次验证。确认空爪和运动路径净空。到位后识别盒子，等待 Enter 确认。")
    with camera_session(setup) as cams, ExitStack() as ui:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        ui.callback(cv2.destroyAllWindows)
        if panel.target_selection == "click":
            cv2.setMouseCallback(WINDOW, panel.mouse, setup.target)
        pool = ui.enter_context(ThreadPoolExecutor(max_workers=1))
        job = None
        next_draw = time.monotonic()
        try:
            while job is None or not job.done():
                cams.refresh(stream_timeout_s=CAMERA_RECOVERY_S if panel.waiting else .5)
                now = time.monotonic()
                if now >= next_draw:
                    panel.show(cams, setup)
                    next_draw = now+1/FPS
                key = cv2.waitKey(2) & 255
                if key in (27,32,ord("q"),ord("Q")) or cv2.getWindowProperty(WINDOW,cv2.WND_PROP_AUTOSIZE) < 0:
                    break
                if key in (10,13):
                    panel.authorize()
                if job is None:
                    job = pool.submit(run_pick, setup,cams,link,panel,control,verify,directory)
        except BaseException as exc:
            panel.ui_error = str(exc) or type(exc).__name__
            raise
        finally:
            control.request()
            if job is not None:
                job.result()
    if (control.report or {}).get("confirmed") and (directory/"act_trace.sqlite3").exists():
        if read(directory/"result.json").get("ticks_saved",0):
            logger.info("双相机视频已保存 %s", export_video(directory))


def main(argv=None):
    configure_logging("tube_box_transfer", color=sys.stdout.isatty())
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--policy", choices=tuple(CHECKPOINTS), default="v8c")
    cli.add_argument("--target-selection", choices=("click", "auto"),
                     help="现场取盒目标选择方式。E2、E3-C 默认点击，其他策略默认自动识别")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check-start", action="store_true", help="只读 B 臂反馈，预检起步路径，不发送指令")
    mode.add_argument("--check-cameras", action="store_true", help="预检双相机、模型和逆解，不连接 CAN")
    mode.add_argument("--execute", action="store_true", help="现场运行，自动前往起点并等候放盒")
    args = cli.parse_args(argv)
    cv2.setNumThreads(1)
    setup = Setup(verify_files(args.policy))
    if args.check_start:
        check_start_feedback(setup)
        return
    checkpoint = CHECKPOINTS[args.policy]
    if args.policy in ROLL_POLICIES:
        logger.info("Roll-JEPA %s 取盒 · 50 条全量模型 · %s", ROLL_POLICIES[args.policy].upper(), checkpoint)
    with policy_process(PROJECT, "pick-"+args.policy, checkpoint) as (link, horizon):
        if (horizon != pick_horizon(args.policy) or link.requires_goal_uv != (args.policy != "act")
                or link.goal_site is not None or link.pick_phase_filter != (args.policy == "v8c-xyz")):
            raise ValueError("取盒策略输入规格不匹配")
        link.action_horizon = horizon
        match = " · 仅同阶段且逐轴纠偏标记一致" if link.pick_phase_filter else ""
        logger.info("取盒预测 %d 步 · 时间集成最近 %d 步%s · 每拍执行 1 步",
                    horizon, link.pick_ensemble_steps, match)
        if not args.execute:
            preflight(setup, link)
        if args.check_cameras:
            with camera_session(setup) as cams:
                found = table_boxes(cams.pair()[0], setup.target.roi)
                logger.info("当前白桌候选 %s · 未连接 CAN", found)
        elif args.execute:
            execute(setup, link, args.policy, args.target_selection)
        else:
            logger.info("取盒离线预检通过，未连接相机和 CAN")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError, EOFError, cv2.error, TaskError) as exc:
        logger.error("取盒验证失败 · %s · %s", type(exc).__name__, str(exc) or "推理进程已断开")
        raise SystemExit(1) from None
