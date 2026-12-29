#!/usr/bin/env python3
"""Piper 真机放盒验证：固定轨迹取盒到 P5，再按 D455 目标框运行 ACT、Roll-JEPA 或 DP。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import csv
import json
from functools import lru_cache, partial
from pathlib import Path
import signal
import sys
from threading import Event
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import box_cycle
from collect_episode import PROJECT, load_task
from common.diagnostics import configure_logging
from common.diagnostics.run_record import event, model_info, record_run, run_path
from export_placement_video import PickupPreview, export_video
from tube_box_transfer.diagnostics import get_logger, log_validation_result
from tube_box_transfer.hardware.expert_recording import color_stream
from tube_box_transfer.hardware.expert_stop import ExpertStop, ExpertStopped
from tube_box_transfer.hardware.piper_can import (
    STANDBY_OR_TEACH_ENDED, connected_piper, driver_lease, fresh, piper_session,
)
from tube_box_transfer.motion.act_actions import ACT_REPRESENTATIONS
from tube_box_transfer.motion.fixture_kinematics import ORIENTATION_TOLERANCE_RAD, POSITION_TOLERANCE_M, fixture_ik
from tube_box_transfer.motion.relative_tcp import PushYAggregation, decode_chunk
from tube_box_transfer.motion.table_timing import PLACEMENT_SDK_SPEED_PERCENT
from tube_box_transfer.placement_vision import inside
from tube_box_transfer.policy import roll_jepa
from tube_box_transfer.policy.act_trace import ActTrace
from tube_box_transfer.policy.placement_finish import PostPushFinish, RollJepaFinish
from tube_box_transfer.policy.release_switch import ReleaseSwitchACT
from tube_box_transfer.policy.live import (
    CAMERAS, CHUNK_REPRESENTATIONS, DP_QUERY_STEPS, FPS, FRAME_SHAPE, P5_BLEND_STEPS,
    draw_goal, policy_process, rollout, tcp_joint_action, valid_box,
)
from tube_box_transfer.skills.fixture_pick import FixturePickup, check_fixture_lines, measured_state, offline_joint_limits, plan_pick

logger = get_logger("tube_box_transfer.validate_placement")
DEFAULT_RUN = PROJECT / "output/placement_policies/20261211_1412"
JOINT_RUN = PROJECT / "output/placement_policies/20261213_joint_goal_act"
RELATIVE_RUN = PROJECT / "output/placement_policies/20261211_194823_act_relative_tcp"
PHASE_GOAL_RUN = PROJECT / "output/placement_policies/20261214_phase_goal_act"
MANUAL_ACT = {
    "act-7d": ("ACT-7D 七层相对 TCP", "ACT-7D relative TCP",
               PROJECT/"output/placement_policies/20261216_act_relative_tcp_7d/act/best.pt"),
    "phase-goal": ("V1 分阶段纠偏", "Phase Goal ACT V1", PHASE_GOAL_RUN/"act/best.pt"),
    "continuous-y-v8a": ("V8-A 连续 Y 纠偏", "Continuous Y ACT V8-A",
                         PROJECT/"output/placement_policies/20261214_continuous_y_v8/A/final.pt"),
    "continuous-y-v8c": ("V8-C TCP Y 误差纠偏", "Continuous Y ACT V8-C",
                         PROJECT/"output/placement_policies/20261216_continuous_y_v8c/C/final.pt"),
}
MULTISTAGE_RUN = PROJECT / "output/placement_policies/20261215_multistage_v1"
MULTISTAGE_V2_RUN = PROJECT / "output/placement_policies/20261215_multistage_v2_retreat"
V1_BOX = (111, 153, 209, 246)  # fixed-size box at the center of held-out trial 1
WINDOW = "Piper placement | D455 (left) + wrist D435 (right)"
ROLL_POLICIES = roll_jepa.POLICY_VERSIONS


# Median annotated width and height in the 50 audited 640 x 480 D455 recordings.
GOAL_WIDTH_PX, GOAL_HEIGHT_PX = 98, 93


def prepare_multistage(vision, goal, version=1):
    from expert_table import RELEASE_RECORD, load_points, prepare_placement, supplement_clearance
    from tube_box_transfer.policy.multistage import StationTrial, StationTrialV2
    run, trial = {1: (MULTISTAGE_RUN, StationTrial), 2: (MULTISTAGE_V2_RUN, StationTrialV2)}[version]
    reference = json.loads((run/"feedback.json").read_text())["reference"]
    if version == 2:
        report = json.loads((run/"results.json").read_text())
        if (report["push_window"], report["push_lookahead"], report["push_lead"]) != (
                trial.push_window, trial.lookahead, trial.lead):
            raise ValueError("推盒控制参数与离线评估不匹配")
    fsm = trial.machine(reference, np.reshape(goal, (2, 2)).mean(0))
    taught, = load_points(RELEASE_RECORD)
    if tuple(goal) != V1_BOX or not (300 < fsm.x < 310 and 375 < fsm.end_y < 390):
        raise ValueError(f"V{version} 本次预检只覆盖第 1 条示范的中部目标")
    contact, = load_points(PROJECT / vision["push_geometry"]["contact_record"])
    _, _, rows, _, _ = prepare_placement("right", fsm.x-1000*taught.xyz_m[0],
                                          fsm.end_y-1000*contact.xyz_m[1], False)
    clearance = supplement_clearance(rows, vision["push_geometry"]["table_z_mm"])
    logger.info("多阶段 V%d · 框 %s · X 参考 %.1f mm · Y 终点参考 %.1f mm · 示教推盒最小模型净空 %.1f mm",
                version, goal, fsm.x, fsm.end_y, min(clearance.values()))
    return trial(reference, goal, vision["table_roi_normalized"], rows)


def fixed_goal_box(x: int, y: int, table_roi: list) -> tuple[int, int, int, int]:
    left, top = x - GOAL_WIDTH_PX // 2, y - GOAL_HEIGHT_PX // 2
    box = (left, top, left + GOAL_WIDTH_PX, top + GOAL_HEIGHT_PX)
    if not valid_box(box) or not inside(box, table_roi, FRAME_SHAPE):
        raise ValueError("请选择白桌上的目标中心，整个固定框须在 D455 原图内")
    return box


class Cameras:
    """Poll both streams on the UI thread; hand immutable images to the control thread."""
    def __init__(self, streams: dict):
        self.streams = streams
        self.on_frame = None
        self.latest = {}
        self.history = {camera: () for camera in CAMERAS}
        self.started = time.monotonic()

    def refresh(self, *, stream_timeout_s: float = .5) -> None:
        import pyrealsense2 as rs

        for camera, pipe in self.streams.items():
            frames = pipe.poll_for_frames()
            if frames:
                rgb = frames.get_color_frame()
                if rgb:
                    image = np.asanyarray(rgb.get_data()).copy()
                    if image.shape != FRAME_SHAPE or image.dtype != np.uint8:
                        raise ValueError(f"{camera} 的图像规格与训练不一致")
                    received = now = time.monotonic()
                    if rgb.get_frame_timestamp_domain() in (rs.timestamp_domain.system_time,
                                                             rs.timestamp_domain.global_time):
                        age = time.time()-rgb.get_timestamp()/1000
                        if age > .5 and stream_timeout_s > .5:
                            # A stationary preview may wait for recovery. Never
                            # put a delayed frame into the observation history.
                            continue
                        if age < -.05 or age > .5:
                            raise RuntimeError(f"{camera} 时间戳与主机不一致或帧已过期")
                        now -= max(0., age)
                    self.history[camera] = (*self.history[camera][-4:], (now, image))
                    self.latest[camera] = (now, image)
                    if self.on_frame is not None:
                        self.on_frame(camera, rgb, image, received)
        if len(self.latest) != 2 and time.monotonic()-self.started > 12:
            raise TimeoutError("等待双相机首帧超时")
        for camera, (stamp, _) in self.latest.copy().items():
            if time.monotonic()-stamp > stream_timeout_s:
                raise TimeoutError(f"{camera} 相机断流超过 {stream_timeout_s:g} 秒")

    def pair(self, *, for_policy: bool = False) -> tuple:
        latest = self.latest.copy()
        stamps, images = zip(*(latest[k] for k in CAMERAS))
        # For 30 Hz inference allow one missed capture period.
        age = 2/FPS if for_policy else .5
        if time.monotonic()-min(stamps) > age:
            raise TimeoutError("双相机观测过期")
        return images

    def observation(self, steps: int, *, include_frame_stamps: bool = False) -> tuple:
        """Select causal frames on the camera clock, as in DP RealEnv.get_obs."""
        history = self.history.copy()
        anchor = max(history[k][-1][0] for k in CAMERAS)
        stamps = anchor - np.arange(steps-1, -1, -1) / FPS
        observations = []
        selected_stamps = []
        for stamp in stamps:
            pair = []
            pair_stamps = []
            for camera in CAMERAS:
                match = next((v for v in reversed(history[camera]) if v[0] <= stamp), None)
                if match is None or stamp - match[0] > 2/FPS:
                    raise TimeoutError("缺少时间对齐的双相机观测")
                pair.append(match[1])
                pair_stamps.append(match[0])
            observations.append(pair)
            selected_stamps.append(tuple(pair_stamps))
        if time.monotonic() - anchor > 2/FPS:
            raise TimeoutError("双相机观测过期")
        if include_frame_stamps:
            return stamps, observations, selected_stamps
        return stamps, observations


def start_issue(arm) -> str:
    """Check live takeover conditions. Joint zero is a postcondition of homing only."""
    if not all(fresh(v) for v in (arm.status, arm.joints, arm.pose, arm.grip)):
        return "等待 CAN 反馈，请检查供电和接口"
    if fault := arm.controller_fault():
        return fault
    mode = (arm.arm_status.ctrl_mode, arm.arm_status.teach_status)
    if mode[1] == 1:
        return "请先结束拖动示教"
    if mode not in STANDBY_OR_TEACH_ENDED and mode[0] != 1:
        return "当前控制模式不支持接管"
    if len(arm.joints.msg) != 6 or not np.isfinite(arm.joints.msg).all():
        return "六轴关节反馈无效"
    if not arm.joints_still():
        return "等待六轴停稳"
    return ""


@lru_cache(maxsize=4)
def batch_bar(trial, kind, side, phase, blocked, count=12):
    from PIL import Image, ImageDraw, ImageFont
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font = ImageFont.truetype(font_path, 20, index=2)
    image = Image.new("RGB", (1280, 84), (26, 29, 33))
    draw = ImageDraw.Draw(image)
    label = "右" if side == "right" else "左"
    title = f"P5 平滑对照 · {P5_BLEND_STEPS} 拍" if trial == "P5" else f"第 {trial} / {count} 轮"
    if isinstance(trial, str) and trial.startswith("TCP-"):
        title = f"相对 TCP · 逐拍重规划 · 集成 {trial[4:]} 拍"
    if trial in ("V1", "V2"):
        title = f"多阶段任务学习 {trial} · FSM + ACT"
    if trial in MANUAL_ACT:
        title = f"{MANUAL_ACT[trial][0]} · 点击左图选框"
    draw.text((14, 6), f"{title}    {ACT_REPRESENTATIONS[kind]}    {label}侧盒座      Esc / Q 停止",
              font=font, fill="white")
    detail = {"ready": blocked or "将从当前位置 MoveJ 到 P0。请确认空爪、盒子就位、路径净空、手已离开。",
              "pick": "正在从盒座取盒，请勿靠近",
              "policy": "ACT 正在运行，请勿靠近。按 S 提前停止",
              "home": "正在检查撤手路径并回零，请勿靠近"}[phase]
    draw.text((14, 42), detail, font=font, fill="#ffc46b" if blocked else "white")
    if phase == "ready":
        draw.rounded_rectangle((940, 6, 1269, 51), radius=6, fill="#454952" if blocked else "#207942")
        draw.text((1105, 28), "未就绪，启动已锁定" if blocked else "盒子已就位，确认并启动",
                  font=font, fill="white", anchor="mm")
    return np.asarray(image)[:, :, ::-1]


class Panel:
    def __init__(self, box: tuple | None, table_roi: list):
        self.phase = "ready"
        self.trial = None
        self.trial_count = 12
        self.side = ""
        self.button_down = False
        self.start_clicked = False
        self.start_blocked = ""
        self.cancelled = False
        self.table_roi = table_roi
        self.box = None
        if box is not None:
            if not valid_box(box):
                raise ValueError("预填框须使用 D455 原图内有效的 xyxy 坐标")
            self.box = fixed_goal_box((box[0]+box[2])//2, (box[1]+box[3])//2, table_roi)
        self.confirm = Event()
        self.finished = False
        self.ui_error = None
        self.directory = None
        self.pickup = PickupPreview()

    def set_block(self, reason):
        if reason:
            self.button_down = self.start_clicked = False
        self.start_blocked = reason

    def start_reason(self):
        if self.trial in MANUAL_ACT and self.box is None and not self.start_blocked:
            return "请点击左侧 D455 白桌上的目标中心，可重新点击调整绿框。"
        return self.start_blocked

    def start_pick(self, kind: str) -> bool:
        if self.phase != "ready" or self.start_reason():
            return False
        if kind != "dp" and self.box is None:
            logger.warning("请先点击左侧 D455 白桌上的目标中心，核对绿框后再按空格。")
            return False
        self.phase = "pick"
        return True

    def mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        selecting = (self.trial in MANUAL_ACT and self.phase == "ready"
                     and event == cv2.EVENT_LBUTTONDOWN and 0 <= x < FRAME_SHAPE[1] and 0 <= y < FRAME_SHAPE[0])
        if selecting:
            self.button_down = self.start_clicked = False
        if self.trial is not None and not selecting:
            inside_button = self.phase == "ready" and not self.start_reason() and 940 <= x < 1270 and 486 <= y < 532
            if event == cv2.EVENT_LBUTTONDOWN:
                self.button_down = inside_button
            elif event == cv2.EVENT_LBUTTONUP:
                self.start_clicked = inside_button and self.button_down
                self.button_down = False
            return
        if self.phase not in ("ready", "goal") or self.confirm.is_set():
            return
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < FRAME_SHAPE[1] and 0 <= y < FRAME_SHAPE[0]:
            try:
                self.box = fixed_goal_box(x, y, self.table_roi)
                logger.info("D455 已选像素 (%d, %d) · 目标框 %s", x, y, self.box)
            except ValueError as exc:
                self.box = None
                logger.warning("D455 选框无效 · %s", exc)

    def confirm_goal(self) -> None:
        if self.phase == "goal" and self.box is not None:
            self.confirm.set()
        else:
            logger.warning("请在 P5 停稳后，点击左侧 D455 白桌上的目标中心。")

    def show(self, frames: tuple, kind: str) -> np.ndarray:
        global_image, wrist = frames
        if self.box:
            global_image = draw_goal(global_image, self.box)
        ready = "Check clear path to P0; SPACE: start pickup" if kind == "dp" else (
            "Click D455 to set goal; check path; SPACE: pickup + auto policy at P5")
        if self.trial is not None:
            preview = np.hstack((global_image, wrist))
            bar = batch_bar(self.trial, kind, self.side, self.phase, self.start_reason(), self.trial_count)
            cv2.imshow(WINDOW, np.vstack((preview, bar)))
            return preview
        status = {"ready": ready, "home": "Withdrawing and homing - KEEP CLEAR", "pick": "Fixture pickup to P5",
                  "goal": "P5: click target center on D455; ENTER: confirm grip + start policy",
                  "policy": "Placement policy running; S: finish trial"}
        image = cv2.copyMakeBorder(np.hstack((global_image, wrist)), 0, 38, 0, 0,
                                   cv2.BORDER_CONSTANT, value=(26, 26, 26))
        cv2.putText(image, f"{kind.upper()}   {status[self.phase]}    ESC/Q: stop", (12, 506),
                    cv2.FONT_HERSHEY_SIMPLEX, .66, (245,245,245), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, image)
        return image[:FRAME_SHAPE[0]]


def manual_act_trial(args):
    if getattr(args, "act_7d", False):
        return "act-7d"
    if getattr(args, "continuous_y_v8c", False):
        return "continuous-y-v8c"
    if getattr(args, "continuous_y_v8a", False):
        return "continuous-y-v8a"
    if getattr(args, "phase_goal_v1", False):
        return "phase-goal"
    return None


def auto_finish_enabled(args, link, horizon: int) -> bool:
    if args.policy in ROLL_POLICIES:
        return horizon == roll_jepa.HORIZON and not getattr(args, "no_auto_finish", False)
    if manual_act_trial(args) or getattr(args, "ensemble_steps", None):
        return args.policy == "act-relative" and horizon == PostPushFinish.horizon
    if getattr(args, "smooth_p5", False):
        return args.policy == "act" and horizon == PostPushFinish.horizon
    if getattr(args, "baseline_trial", None):
        return args.policy in ACT_REPRESENTATIONS and horizon == PostPushFinish.horizon
    return (args.policy == "act-relative" and horizon == PostPushFinish.horizon
            and not getattr(args, "hybrid_act", False) and not getattr(args, "no_auto_finish", False)
            and getattr(link, "goal_site", None) == "encoder")


def verify_placement_binding(task, station):
    box_cycle.verify_box_binding(task)
    if station is not None:
        if station.channel != task["can_port"]:
            raise RuntimeError("录制工位接口与搬运臂 B 的 USB-CAN 绑定不一致")
        station.verify_binding()


def run_trial(args, task: dict, plan, cams: Cameras, panel: Panel, control: ExpertStop,
              link, horizon: int, checkpoint: Path, *, active_arm=None) -> None:
    if args.policy != "dp" and panel.box is None:
        raise ValueError("抓盒前必须确认有效目标框")
    root = getattr(args, "batch_dir", PROJECT/"output/place_on_table")
    directory = run_path(root, args.policy)
    directory.mkdir(parents=True)
    config = dict(policy=args.policy, model=model_info(checkpoint), side=args.side,
                  task_config=task, horizon=horizon, goal=panel.box)
    if args.policy in ROLL_POLICIES:
        config["model_version"] = ROLL_POLICIES[args.policy].upper()
    with record_run(directory, task="place_on_table", config=config):
        panel.directory = directory
        _run_trial(args, task, plan, cams, panel, control, link, horizon, checkpoint, active_arm)


def _run_trial(args, task, plan, cams, panel, control, link, horizon, checkpoint, active_arm):
    directory = panel.directory
    station = getattr(args, "station", None)
    # All Roll-JEPA releases share the relative TCP controller and trace format.
    rollout_kind = "roll-jepa" if args.policy in ROLL_POLICIES else args.policy
    logger.info("本次验证记录 %s · 放盒 · %s · 盒位 %s · %s", directory, args.policy, args.side, task["can_port"])
    report = dict(policy=args.policy, checkpoint=str(checkpoint), side=args.side,
                  trajectory=task["trajectory"], cameras=task["selected_cameras"], fps=FPS,
                  can_port=task["can_port"], can_transport=task.get("can_transport"),
                  outcome="interrupted", action_horizon=horizon,
                  action_representation=CHUNK_REPRESENTATIONS.get(rollout_kind, "absolute_joints"),
                  gripper_control="policy_width", policy_sdk_speed_percent=PLACEMENT_SDK_SPEED_PERCENT,
                  query_interval_steps=DP_QUERY_STEPS if args.policy == "dp" else getattr(args, "execution_steps", 1))
    if report["query_interval_steps"] > 1 and args.policy != "dp":
        report["finish_only_queries_after_advance"] = True
    batch = getattr(args, "baseline_trial", None)
    smooth_p5 = getattr(args, "smooth_p5", False)
    manual = manual_act_trial(args)
    ensemble_steps = getattr(args, "ensemble_steps", None)
    return_home = bool(batch or smooth_p5 or manual or ensemble_steps)
    if ensemble_steps:
        report.update(experiment="relative_tcp_temporal_ensemble", ensemble_window_steps=ensemble_steps)
    if manual:
        report.update(experiment=MANUAL_ACT[manual][1], goal_selection="operator_click")
    if batch:
        report["trial"] = batch
    if smooth_p5:
        report.update(p5_blend_steps=P5_BLEND_STEPS, p5_blend_method="quintic_from_first_measurement")
    if return_home:
        report.update(goal_xyxy_px=panel.box, home={"status": "not_started"})
    trace = None
    push_y = PushYAggregation(restore_position=True) if getattr(args, "incremental_y", False) else None
    hybrid = ReleaseSwitchACT() if getattr(args, "hybrid_act", False) else None
    detector = PostPushFinish
    if rollout_kind == "roll-jepa":
        detector = RollJepaFinish
        report.update(ensemble_window_steps=horizon, feedback_history_steps=roll_jepa.HISTORY,
                      model_version=ROLL_POLICIES[args.policy].upper())
    finish = detector() if auto_finish_enabled(args, link, horizon) else None
    multistage = getattr(args, "multistage", None)
    if multistage is not None:
        report.update(multistage=multistage.report, gripper_control=multistage.gripper_control,
                      experiment=f"多阶段任务学习 {multistage.version}：FSM+ACT")
    if finish is not None:
        report["post_push_finish"] = finish.report
    if hybrid is not None:
        report.update(base_checkpoint=str(RELATIVE_RUN/"act/best.pt"),
                      y_aggregation="release_switch_position_50_withdraw_8",
                      y_phase_ticks=hybrid.events, blend_ticks=hybrid.blend_ticks)
    if push_y is not None:
        report["y_aggregation"] = "position_push_increment_8_withdraw_position"
        report["y_phase_ticks"] = push_y.events
    try:
        # Revalidate under the preview arm's lease, or on both sides of the new SDK connection.
        verify = partial(verify_placement_binding, task, station)
        verify()
        session = (nullcontext(active_arm) if active_arm is not None else
                   piper_session(task["can_port"], verify_binding=verify))
        with ExitStack() as recording, session as arm, control.attached(arm):
            verify()
            if station is not None:
                station.check()
                station.trial_directory = directory
                station.goal = panel.box
                station.stage("fixture_pick")
                arm.on_action = station.action
            if return_home and finish is None:
                raise ValueError("自动回零需要启用结束判定")
            if return_home and not arm.joints_still():
                report.update(outcome="start_not_ready", start_joints_rad=list(arm.joints.msg))
                logger.warning("机械臂未停稳，本轮没有下发指令。")
                return
            arm.before_command = cams.pair
            report["start_joints_rad"] = list(arm.joints.msg)
            event(directory, "stage", name="fixture_pick", start_joints_rad=report["start_joints_rad"])
            pick = FixturePickup(arm, plan)
            pick.pick_from_fixture(measured_state(arm, "empty"), "base")
            if args.policy == "dp":
                panel.phase = "goal"
                logger.info("P5 已停稳。确认夹持可靠，核对 D455 目标框，按 Enter 启动 DP。")
                while not panel.confirm.wait(.03):
                    arm.poll()
                    if fault := arm.motion_block():
                        raise RuntimeError(fault)
                    cams.pair()
            control.check()
            verify()
            arm.poll()
            arm.check_motion()
            actual = arm.observed()
            rotation_error = (Rotation.from_quat(plan.handover.quat_xyzw).inv()
                              * Rotation.from_quat(actual.quat_xyzw)).magnitude()
            if (not arm.joints_still() or rotation_error > ORIENTATION_TOLERANCE_RAD or
                    np.linalg.norm(np.subtract(actual.xyz_m, plan.handover.xyz_m)) > POSITION_TOLERANCE_M):
                raise ValueError("交接时机械臂偏离 P5 或尚未停稳")
            if args.policy != "dp":
                pick.check_gripper()
                width = arm.gripper_width_mm()
                report["p5_gripper_mm"] = width
                # Loaded fixture grasps measured 52.4-52.5 mm at P5, empty command is 50 mm.
                if not 52.0 <= width <= 57.5:
                    raise ValueError(f"P5 夹爪开度 {width:.1f} mm 超出持盒范围，取消策略交接")
                logger.info("P5 已停稳，夹爪开度 %.1f mm，自动切换 %s。", width, args.policy)
            box = panel.box
            report["goal_xyxy_px"] = box
            event(directory, "stage", name="policy", goal_xyxy_px=box,
                  p5_gripper_mm=report.get("p5_gripper_mm"), policy=args.policy)
            images = cams.pair(for_policy=True)
            if not cv2.imwrite(str(directory/"goal_d455.png"), draw_goal(images[0], box)):
                raise OSError("无法写入目标框记录")
            panel.phase = "policy"
            logger.info("开始单次放盒 · %s · D455 目标框 %s · 按 Esc 或 Q 停止并请求保持。", args.policy, box)
            if station is not None:
                station.stage("policy")
            with (directory/"actions.csv").open("x", buffering=1) as file:
                log = csv.writer(file)
                columns = [f"j{i}_rad" for i in range(1,7)] + ["gripper_m"]
                log.writerow(["tick", *(f"{p}_{k}" for p in ("actual","pred","sent") for k in columns),
                              "latest_query_tick", "plan_step"])
                capture = cams.observation
                if rollout_kind in CHUNK_REPRESENTATIONS:
                    trace = recording.enter_context(ActTrace(directory/"act_trace.sqlite3", horizon,
                                                             relative_tcp=report["action_representation"].endswith("_tcp"),
                                                             hybrid=hybrid is not None,
                                                             multistage=multistage is not None))
                    capture = partial(capture, include_frame_stamps=True)
                rollout(arm, capture, box, link, rollout_kind, horizon,
                        task["gripper_max_width_mm"], args.max_seconds, log, trace,
                        push_y=push_y, hybrid=hybrid, finish=finish, smooth_p5=smooth_p5,
                        **({"ensemble_steps": ensemble_steps} if ensemble_steps else {}),
                        **({"execution_steps": args.execution_steps} if getattr(args, "execution_steps", 1) > 1 else {}),
                        **({"multistage": multistage} if multistage is not None else {}))
            if return_home and finish.done:
                from baseline_trials import home_after_finish
                control.check()
                panel.phase = "home"
                if station is not None:
                    station.stage("home")
                logger.info("已确认推盒撤手，正在预检退出路径并回零，请勿靠近。")
                report["home"]["status"] = "in_progress"
                try:
                    home_after_finish(pick, finish, report["home"], args.table_z)
                except BaseException as exc:
                    report["home"]["status"] = "stopped" if isinstance(exc, ExpertStopped) else "failed"
                    raise
            completed = (finish is not None and finish.done) or (multistage is not None and multistage.done)
            report["outcome"] = "withdrawal_complete" if completed else "time_limit"
            control.request()
    except ExpertStopped:
        if panel.ui_error:
            report.update(outcome="interrupted", error=panel.ui_error)
        elif report["outcome"] == "interrupted":
            report["outcome"] = "operator_finished" if panel.finished else "operator_stop"
    except BaseException as exc:
        report.update(outcome="interrupted", error=str(exc))
        raise
    finally:
        if trace is not None:
            report["act_trace"] = dict(file=trace.path.name, ticks_saved=trace.saved, schema_version=trace.schema_version)
        report["hold"] = control.report
        (directory/"result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        if station is not None:
            station.trial_result = report
            station.completed = (report["outcome"] == "withdrawal_complete"
                                 and report["home"]["status"] == "complete"
                                 and bool((control.report or {}).get("confirmed")))
        finish_report = report.get("post_push_finish", {})
        if "advance_mm" in finish_report:
            logger.info("撤手判定触发 · 第 %d 拍 · 实测 TCP 沿 Y 推进 %.1f mm · 撤回 %.1f mm",
                        finish_report["events"]["finish"], finish_report["advance_mm"], finish_report["retreat_mm"])
        log_validation_result(logger, "放盒", report, directory)


def checked_start(monitor, *trial_args):
    if monitor is None:
        return run_trial(*trial_args)
    with ExitStack() as lease:
        try:
            lease.enter_context(driver_lease())
        except RuntimeError as exc:
            return str(exc)
        monitor.poll()
        if reason := start_issue(monitor):
            return reason
        run_trial(*trial_args, active_arm=monitor)


def operate(args, task, plan, link, horizon, checkpoint, panel: Panel) -> None:
    station = getattr(args, "station", None)
    verify = partial(verify_placement_binding, task, station)
    verify()
    control = ExpertStop(check_transport=box_cycle.box_write_guard(task))
    with ExitStack() as stack:
        # Observe without reserving the driver during manual setup. The worker
        # acquires the exclusive lease and rechecks before creating a trial.
        monitor = None
        if panel.trial is not None:
            monitor = stack.enter_context(connected_piper(task["can_port"], wait_for_feedback=False,
                                                          verify_binding=verify))
            verify()
        streams = {k: stack.enter_context(color_stream(task["selected_cameras"][k]["serial"],
                                                       task["rgb_profile"])) for k in CAMERAS}
        cams = Cameras(streams)
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        stack.callback(cv2.destroyAllWindows)
        cv2.setMouseCallback(WINDOW, panel.mouse)
        if station is not None:
            station.attach_policy_cameras(cams)
            stack.enter_context(station)
        executor = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        preview_pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        job = None
        next_draw = 0.
        retry_at = 0.
        if panel.trial is None and args.policy != "dp":
            logger.info("按空格前在左侧 D455 点击或核对目标框。启动后 P5 停稳并通过检查将直接切换 %s。", args.policy)
        if panel.trial is None:
            logger.info("确认空爪、机械臂停稳、盒子就位，抓取及放置全程路径净空，手已离开后按空格。")
        try:
            while True:
                if job is not None and job.done():
                    reason = job.result()
                    if not reason:
                        break
                    panel.phase = "ready"
                    panel.set_block(reason)
                    retry_at = time.monotonic() + 2.
                    job = None
                cams.refresh()
                if station is not None:
                    station.check()
                now = time.monotonic()
                if len(cams.latest) == 2 and now >= next_draw:
                    if monitor is not None and job is None:
                        monitor.poll()
                        if now >= retry_at:
                            panel.set_block(start_issue(monitor))
                    preview = panel.show(cams.pair(), args.policy)
                    if panel.phase == "pick" and args.policy != "dp":
                        panel.pickup.sample(preview_pool, now, preview)
                    next_draw = now + 1/FPS
                key = cv2.waitKey(3) & 0xff
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_AUTOSIZE) < 0 or key in (27, ord("q")):
                    panel.cancelled = True
                    break
                if key == ord("s") and panel.phase == "policy":
                    panel.cancelled = True
                    panel.finished = True
                    break
                start = panel.start_clicked if panel.trial is not None else key == 32
                panel.start_clicked = False
                if start and job is None and len(cams.latest) == 2 and panel.start_pick(args.policy):
                    job = executor.submit(checked_start, monitor, args, task, plan, cams, panel, control,
                                          link, horizon, checkpoint)
                if key in (10,13) and panel.phase == "goal":
                    panel.confirm_goal()
        except Exception as exc:
            panel.ui_error = str(exc)
            raise
        finally:
            control.request()
            if job is not None:
                job.result()


def save_video(panel: Panel) -> None:
    directory = panel.directory
    if directory is None or not (directory/"act_trace.sqlite3").exists():
        return
    try:
        report = json.loads((directory/"result.json").read_text())
        if not (report.get("hold") or {}).get("confirmed"):
            logger.error("未确认停止保持，跳过自动导出，请先检查现场。")
            return
        if not report["act_trace"]["ticks_saved"]:
            return
        if "multistage" in report:
            try:
                from export_multistage_act import export
                summary, chunks = export(directory)
                logger.info("ACT 原始输出已保存 %s · %s", summary.name, chunks.name)
            except Exception as exc:
                logger.error("ACT 逐拍导出失败，原始数据库已保留。%s", exc)
        logger.info("已退出控制，正在合成双相机视频。")
        path = export_video(directory, panel.pickup.frames, FPS)
        logger.info("双相机视频已保存 %s", path)
    except Exception as exc:
        logger.error("视频导出失败，原始策略记录已保留，可稍后重新导出。%s", exc)


def main(argv=None, *, station=None) -> None:
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--policy", required=True, choices=("act", "act-relative", *ROLL_POLICIES, "dp", "act-baselines"),
                     help="roll-jepa、roll-jepa-e2 和 roll-jepa-e3-c 分别加载 E0、E2 和 E3-C 的 50 条放盒权重")
    cli.add_argument("--seed", type=int, help="四基线批测的随机种子，默认自动生成")
    cli.add_argument("--baseline-windows", action="store_true", help="四基线绝对策略每 50 拍、相对策略每 30 拍重规划")
    cli.add_argument("--goal-centers", nargs=6, type=int, help="按顺序复用三个目标中心 x1 y1 x2 y2 x3 y3")
    cli.add_argument("--batch-root", type=Path, help="批测记录的父目录")
    cli.add_argument("--paired", action="store_true", help="绝对关节角和相对 TCP 基线在两个随机目标上交换顺序，各测两次")
    cli.add_argument("--start-trial", type=int, choices=range(1,13), default=1, help="配合同一 seed 恢复批测")
    cli.add_argument("--end-trial", type=int, choices=range(1,13), help="批测到指定轮次为止，包含该轮")
    cli.add_argument("--side", choices=("left","right"), default="right")
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--run", type=Path, help="覆盖所选策略的训练目录")
    source.add_argument("--checkpoint", type=Path, help="直接指定单模型相对末端 ACT 权重")
    cli.add_argument("--wrist-serial", help="仅本次验证使用指定序列号的腕部 D435 或 D435i")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--act-7d", action="store_true", help="七层相对 TCP ACT，左图选框，绿色按钮启动，撤手后回零")
    modes.add_argument("--phase-goal-v1", action="store_true", help="分阶段纠偏 V1，左图选框，绿色按钮启动，撤手后回零")
    modes.add_argument("--continuous-y-v8a", action="store_true", help="V8-A 连续 Y 纠偏，左图选框，绿色按钮启动，撤手后回零")
    modes.add_argument("--continuous-y-v8c", action="store_true", help="V8-C TCP Y 误差纠偏，左图选框，绿色按钮启动，撤手后回零")
    modes.add_argument("--multistage-v1", dest="stage_version", action="store_const", const=1,
                       help="FSM + 三个独立 ACT，右侧盒座、固定中部目标，撤手后保持")
    modes.add_argument("--multistage-v2", dest="stage_version", action="store_const", const=2,
                       help="ACT-1 松爪并退出，ACT-2 收爪调姿，ACT-3 推盒并撤手")
    modes.add_argument("--smooth-p5", action="store_true",
                       help="绝对关节角 ACT 单次平滑对照，固定目标框，推盒撤手后自动回零")
    modes.add_argument("--hybrid-act", action="store_true",
                       help="联合监督 ACT 松爪后过渡到原版相对末端 ACT，撤手时缩短 Y 位置平均窗口")
    modes.add_argument("--ensemble-steps", type=int, choices=range(1, 51), metavar="N",
                       help="原版相对 TCP 单次实验，每拍推理，集成最近 N 拍的绝对目标（1–50）")
    modes.add_argument("--incremental-y", action="store_true",
                     help="相对末端 ACT 仅在推盒时使用 8 拍 Y 增量集成，确认撤手后恢复位置集成")
    cli.add_argument("--goal-box", type=int, nargs=4, metavar=("X0","Y0","X1","Y1"),
                     help="取 D455 原图框中心生成固定目标框，省略时 ACT 和 Roll-JEPA 在抓盒前点击选框，DP 在 P5 选框")
    cli.add_argument("--max-seconds", type=float, default=60., help="策略执行时限（从 P5 交接后计）")
    cli.add_argument("--no-auto-finish", action="store_true", help="关闭 V9-A 或 Roll-JEPA 推盒撤手后的自动结束")
    cli.add_argument("--execute", action="store_true", help="打开真机验证窗口")
    args = cli.parse_args(argv)
    configure_logging("tube_box_transfer", color=sys.stdout.isatty())
    if args.policy in ROLL_POLICIES and args.run:
        cli.error("Roll-JEPA 仅使用已核验的 50 条放盒权重，不能指定 --run")
    if station is not None:
        if not args.execute or not args.continuous_y_v8c:
            cli.error("工位录制只用于 V8-C 单次真机验证")
        args.station = station
        args.batch_dir = station.directory / "validation"
    manual = manual_act_trial(args)
    if manual and (args.policy != "act-relative" or args.run or args.checkpoint
                               or args.no_auto_finish or args.goal_box):
        cli.error(f"{MANUAL_ACT[manual][0]} 使用 act-relative、专用权重、手选框和自动结束")
    if args.stage_version:
        if (args.policy != "act-relative" or args.side != "right" or args.checkpoint or args.run
                or args.goal_box or args.no_auto_finish):
            cli.error("多阶段实验仅支持 act-relative、右侧盒座、固定目标与三份专用权重")
        args.goal_box = V1_BOX
    if args.ensemble_steps and (args.policy != "act-relative" or not args.goal_box or args.no_auto_finish
                                or args.run or args.checkpoint):
        cli.error("--ensemble-steps 需要原版 act-relative、固定 --goal-box 和自动结束")
    if args.smooth_p5 and (args.policy != "act" or not args.goal_box or args.no_auto_finish):
        cli.error("--smooth-p5 需要 --policy act、--goal-box 和自动结束")
    if args.goal_centers and not args.baseline_windows:
        cli.error("--goal-centers 仅用于 --baseline-windows")
    if args.baseline_windows and args.paired:
        cli.error("四策略共用三个位置，不能同时选两策略配对批测")
    if args.baseline_windows and args.start_trial != 1 and not args.goal_centers:
        cli.error("恢复窗口批测需要 --goal-centers 复用原三个中心")
    if (args.baseline_windows or args.batch_root) and args.policy != "act-baselines":
        cli.error("--baseline-windows 和 --batch-root 仅适用于 act-baselines")
    if args.policy == "act-baselines":
        if args.paired and max(args.start_trial,args.end_trial or 0)>4:
            cli.error("配对测试只有 4 轮")
        if args.goal_box or args.run or args.checkpoint or args.no_auto_finish:
            cli.error("批测固定使用四组基线权重、随机框和自动结束")
        if args.start_trial != 1 and args.seed is None:
            cli.error("指定起始轮次需要同时提供原批次 --seed")
        if args.end_trial is not None and args.end_trial < args.start_trial:
            cli.error("--end-trial 不能小于 --start-trial")
    elif args.paired or args.seed is not None or args.start_trial != 1 or args.end_trial is not None:
        cli.error("--paired、--seed、--start-trial 和 --end-trial 仅用于 act-baselines")
    if args.checkpoint and (args.policy != "act-relative" or args.hybrid_act):
        cli.error("--checkpoint 仅适用于单模型 act-relative")
    if args.hybrid_act and args.policy != "act-relative":
        cli.error("--hybrid-act 仅适用于 --policy act-relative")
    if args.incremental_y and args.policy != "act-relative":
        cli.error("--incremental-y 仅适用于 --policy act-relative")
    cv2.setNumThreads(1)
    if not np.isfinite(args.max_seconds) or args.max_seconds <= 0:
        cli.error("--max-seconds 应为有限正数")
    vision = json.loads((PROJECT/"config/expert_table.json").read_text())
    try:
        panel = Panel(tuple(args.goal_box) if args.goal_box else None, vision["table_roi_normalized"])
    except ValueError as exc:
        cli.error(str(exc))
    if args.stage_version:
        panel.trial = f"V{args.stage_version}"
        panel.side = args.side
        panel.set_block("正在读取机械臂反馈")
        args.multistage = prepare_multistage(vision, panel.box, args.stage_version)
    if args.smooth_p5 or manual or args.ensemble_steps:
        panel.trial = f"TCP-{args.ensemble_steps}" if args.ensemble_steps else (manual or "P5")
        panel.side = args.side
        panel.set_block("正在读取机械臂反馈")
        args.table_z = vision["push_geometry"]["table_z_mm"] / 1000
    if args.hybrid_act:
        logger.info("双 ACT · 联合监督搬运，实测张开后 8 拍切至原版，推盒 50 拍位置平均，撤手 Y 缩至 8 拍")
    if args.incremental_y:
        logger.info("Y 轴分阶段集成 · 搬运放置使用位置平均，推送使用 8 拍增量平均，确认撤手后恢复位置平均")
    task = load_task("place_on_table")
    if args.execute:
        # The teleop profile's can_port is not a live device identity. Freeze one
        # snapshot per invocation, including all trials of a baseline batch.
        box_cycle.bind_box_station(task, cameras=False)
        if station is not None:
            verify_placement_binding(task, station)
    if args.wrist_serial:
        import pyrealsense2 as rs
        devices = {d.get_info(rs.camera_info.serial_number): d.get_info(rs.camera_info.name)
                   for d in rs.context().query_devices()}
        model = devices.get(args.wrist_serial, "").split()[-1:]
        if not model or model[0].lower() not in ("d435", "d435i"):
            raise ValueError("找不到指定的腕部 D435 或 D435i")
        task["selected_cameras"]["wrist_d435_1"] = dict(
            task["selected_cameras"]["wrist_d435_1"], serial=args.wrist_serial, model=model[0].lower())
        logger.info("本次腕部相机 %s · %s", model[0], args.wrist_serial)
    if set(task["selected_cameras"]) != set(CAMERAS) or task["rgb_profile"] != "640x480x30":
        raise ValueError("相机配置与训练不一致")
    if station is not None:
        for name, spec in task["selected_cameras"].items():
            if station.cameras[station.policy_names[name]]["serial"] != spec["serial"]:
                raise ValueError(f"录制与 V8-C 的相机序列号不一致 {name}")
    plan = plan_pick(PROJECT/task["trajectory"], side=args.side)
    checked = check_fixture_lines(plan)
    if args.policy in ("act-relative", "act-baselines", *ROLL_POLICIES):
        # Check both TCP offsets and legal continuous IK at the planned P5 before hardware.
        q = np.asarray(checked[-1].joints_rad[-1])
        target, = decode_chunk(np.zeros((1, 7)), q)
        joints = tcp_joint_action(target, fixture_ik(offline_joint_limits()), q)[:6]
        if not np.allclose(joints, q, rtol=0, atol=1e-5):
            raise ValueError("P5 末端坐标解码与连续逆解回环校验失败")
    if args.policy == "act-baselines":
        from baseline_trials import run_batch
        run_batch(args, task, plan, vision, Panel, fixed_goal_box, operate, save_video)
        return
    if args.stage_version:
        checkpoint = MULTISTAGE_V2_RUN if args.stage_version == 2 else MULTISTAGE_RUN
    elif manual:
        checkpoint = MANUAL_ACT[manual][2]
    elif args.policy in ROLL_POLICIES:
        checkpoint = roll_jepa.checkpoint(PROJECT, "place", ROLL_POLICIES[args.policy])
    elif args.policy == "act-relative":
        run = (args.run or (JOINT_RUN if args.hybrid_act else RELATIVE_RUN)).resolve()
        checkpoint = args.checkpoint.resolve() if args.checkpoint else run / "act/best.pt"
    else:
        run = (args.run or DEFAULT_RUN).resolve()
        checkpoint = run/json.loads((run/"results.json").read_text())["policy"][args.policy]["checkpoint"]
    base = RELATIVE_RUN/"act/best.pt" if args.hybrid_act else None
    with ExitStack() as stack:
        if args.execute and args.policy != "dp":
            stack.callback(save_video, panel)
        kind = {1: "act-multistage", 2: "act-multistage-v2"}.get(args.stage_version, args.policy)
        link, horizon = stack.enter_context(policy_process(PROJECT, kind, checkpoint, base_checkpoint=base))
        if args.stage_version and (horizon != 50 or link.requires_goal_uv or link.goal_site is not None):
            raise ValueError("多阶段模型的动作块或输入规格不匹配")
        if args.policy in ROLL_POLICIES:
            logger.info("Roll-JEPA %s 放盒 · 50 条全量模型 · %d 拍相对 TCP · 每拍重规划 · 撤手自动结束 %s",
                        ROLL_POLICIES[args.policy].upper(), horizon,
                        "启用" if auto_finish_enabled(args, link, horizon) else "关闭")
        elif manual:
            if horizon != PostPushFinish.horizon or link.requires_goal_uv != args.continuous_y_v8c or link.goal_site is not None:
                raise ValueError(f"{MANUAL_ACT[manual][0]} 输入或动作块不匹配")
            logger.info("%s · 左图点击目标中心，核对绿框后点击右下角启动。撤手后检查路径并回零。", MANUAL_ACT[manual][0])
        elif args.ensemble_steps:
            if not auto_finish_enabled(args, link, horizon) or link.requires_goal_uv or link.goal_site is not None:
                raise ValueError("时间集成实验需要 50 步原版相对 TCP ACT")
            logger.info("相对 TCP · 预测 50 步 · 每拍重规划 · 集成 %d 拍 · 目标框 %s", args.ensemble_steps, panel.box)
        elif args.smooth_p5:
            if not auto_finish_enabled(args, link, horizon):
                raise ValueError("P5 平滑对照需要 50 步绝对关节角 ACT")
            logger.info("P5 平滑对照 · %d 拍 · %s · 推盒撤手后检查路径并回零", P5_BLEND_STEPS, panel.box)
        elif auto_finish_enabled(args, link, horizon):
            logger.info("V9-A 已启用推盒撤手后的自动结束，仍保留人工停止和执行时限。")
        if args.execute:
            operate(args, task, plan, link, horizon, checkpoint, panel)
        else:
            logger.info("放盒离线预检通过 · %s 盒位 P0–P5 · %s · 双相机输入与 CUDA 推理。", args.side, checkpoint)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyError, EOFError, cv2.error) as exc:
        logger.error("放盒验证失败 · %s · %s", type(exc).__name__, str(exc) or "策略进程已断开，请检查上方错误")
        raise SystemExit(1) from None
