"""Live observation preparation, model process and time-aligned placement commands."""
from collections import deque
from contextlib import contextmanager
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from common.geometry import euler_xyz

from ..diagnostics import get_logger
from ..hardware.piper_can import ARM_JOINTS
from ..motion.fixture_kinematics import fixture_ik
from ..motion.act_actions import ACT_REPRESENTATIONS, absolute_plan, ensemble_at, pick_ensemble_at
from ..motion.relative_tcp import PushYAggregation, decode_chunk, tcp_poses
from ..motion.tool import TCP_TRANSLATION_M
from ..motion.table_timing import HOME_JOINT_SPEED_RAD_S, PLACEMENT_SDK_SPEED_PERCENT
from ..skills.fixture_pick import FixturePickup
from . import roll_jepa
from .act_trace import ActTick, ActTrace, TickTiming
from .placement_finish import PostPushFinish
from .release_switch import ReleaseSwitchACT

logger = get_logger(__name__)
CAMERAS = ("global_d455", "wrist_d435_1")
FPS = 30
PICK_HORIZON = 50
PICK_ENSEMBLE_STEPS = dict.fromkeys(("pick-act", "pick-v8c", "pick-v8c-xyz"), PICK_HORIZON)
PICK_ENSEMBLE_STEPS.update({kind: roll_jepa.HORIZON for kind, task in roll_jepa.TASKS.items() if task == "pick"})
CHUNK_REPRESENTATIONS = {**ACT_REPRESENTATIONS, "roll-jepa": "relative_tcp"}
P5_BLEND_STEPS = 36
# Authors' eval_real_robot.py defaults for policy control.
DP_QUERY_STEPS = 6
DP_EXEC_LATENCY_S = 0.01
FRAME_SHAPE = (480, 640, 3)


def valid_box(box: tuple[int, ...]) -> bool:
    return len(box) == 4 and 0 <= box[0] < box[2] <= 640 and 0 <= box[1] < box[3] <= 480


def draw_goal(image: np.ndarray, box: tuple[int, ...]) -> np.ndarray:
    if not valid_box(box):
        raise ValueError("D455 目标框超出 640 × 480 图像")
    x, y, r, b = box
    return cv2.rectangle(image.copy(), (x, y), (r-1, b-1), (0, 255, 0), 3)


def policy_images(frames: tuple, box: tuple[int, ...]) -> np.ndarray:
    return _rgb_inputs((draw_goal(frames[0], box), frames[1]))


def _rgb_inputs(frames: tuple, *, direct=False) -> np.ndarray:
    if any(frame.shape != FRAME_SHAPE or frame.dtype != np.uint8 for frame in frames):
        raise ValueError("需要双路 640 × 480 BGR8 图像")
    images = []
    for image in frames:
        if not direct:
            image = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        images.append(cv2.resize(image, (160, 120), interpolation=cv2.INTER_AREA))
    return np.stack(images)


@contextmanager
def policy_process(project: Path, kind: str, checkpoint: Path, *, base_checkpoint: Path | None = None):
    python = Path.home() / "miniforge3/envs/umi_blackwell/bin/python"
    upstream = Path.home() / ".cache/box_transfer"
    paths = [upstream / p for p in ("act", "act/detr", "diffusion_policy")]
    paths.extend([project / "src", project.parents[1] / "pyAgxArm"])
    if kind in roll_jepa.TASKS:
        paths.append(project.parent)  # common.diagnostics in the training environment
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)))
    parent, child = socket.socketpair()
    with Connection(parent.detach()) as link:
        with child:
            fd = child.fileno()
            command = [python, project/"training/placement_inference_worker.py", str(fd), kind, checkpoint]
            if base_checkpoint is not None:
                command.extend(["--base-checkpoint", base_checkpoint])
            process = subprocess.Popen(command, env=env, pass_fds=(fd,))
        try:
            if not link.poll(90):
                raise TimeoutError("CUDA 权重加载和预热超时")
            horizon, latency, link.requires_goal_uv, link.goal_site = link.recv()
            if kind in roll_jepa.TASKS:
                if horizon != roll_jepa.HORIZON or not link.requires_goal_uv or link.goal_site is not None:
                    raise ValueError("Roll-JEPA 推理进程规格不匹配")
                link.roll_history = roll_jepa.FeedbackHistory()
            link.pick_inputs = kind in PICK_ENSEMBLE_STEPS
            link.pick_ensemble_steps = PICK_ENSEMBLE_STEPS.get(kind)
            link.pick_phase_filter = kind == "pick-v8c-xyz"
            budget = (DP_QUERY_STEPS if kind == "dp" else 1) / FPS
            if latency >= budget:
                raise TimeoutError(f"CUDA 预热耗时 {latency*1000:.0f} ms，超过推理周期 {budget*1000:.0f} ms")
            logger.info("%s 已就绪，动作块 %d 步，预热推理 %.1f ms", kind.upper(), horizon, latency*1000)
            yield link, horizon
        finally:
            link.close()
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class CommandLimits:
    def __init__(self, arm, max_width_mm: float):
        self.bounds = np.array([arm.joint_limits[key] for key in ARM_JOINTS])
        self.last = np.array(arm.joints.msg, dtype=float)
        self.max_width_mm = max_width_mm

    def apply(self, action: np.ndarray, measured: np.ndarray) -> tuple:
        if action.shape != (7,) or not np.isfinite(action).all() or not np.isfinite(measured).all():
            raise ValueError("无效的动作或实测关节")
        q = action[:6]
        if (q < self.bounds[:, 0]).any() or (q > self.bounds[:, 1]).any():
            raise ValueError("策略目标超出 Piper X 关节限位")
        # Apply the expert feedback guard to both the proposed and last sent targets.
        for name, proposed in (("策略输出", q), ("上一下发目标", self.last)):
            axis = int(np.argmax(abs(proposed-measured)))
            error_rad = proposed[axis] - measured[axis]
            if abs(error_rad) > .15:
                raise ValueError(f"{name} J{axis+1} 偏差 {error_rad:+.3f} rad 超过 0.15 rad，"
                                 f"目标 {proposed[axis]:.3f}，实测 {measured[axis]:.3f}")
        step = HOME_JOINT_SPEED_RAD_S / FPS
        target = self.last + np.clip(q-self.last, -step, step)
        width = float(np.clip(1000 * action[6], 0, self.max_width_mm))
        return target, width


def _receive_chunk(link: Connection, query_tick: int, horizon: int, *, dual=False):
    tag, chunk = link.recv()
    routes = None
    if getattr(link, "pick_phase_filter", False) is True:
        if not isinstance(chunk, tuple) or len(chunk) != 2:
            raise ValueError("V8-C-XYZ 缺少阶段和纠偏标记")
        chunk, routes = chunk
        # One phase ID followed by X, Y, Z, Rx, Ry, Rz and jaw correction flags.
        if (not isinstance(routes, np.ndarray) or routes.dtype != np.uint8
                or routes.shape != (horizon, 8) or (routes[:, 0] >= 11).any()
                or (routes[:, 1:] > 1).any()):
            raise ValueError("V8-C-XYZ 阶段或纠偏标记无效")
    expected = (2, horizon, 7) if dual else (horizon, 7)
    if (tag != query_tick or not isinstance(chunk, np.ndarray) or chunk.shape != expected
            or not np.isfinite(chunk).all()):
        raise ValueError("推理返回的动作块无效")
    return chunk if routes is None else (chunk, routes)


def tcp_joint_action(target, solver, measured):
    rotation = Rotation.from_quat(target[3:7])
    flange_xyz = target[:3] - rotation.apply(TCP_TRANSLATION_M)
    joints = solver.solve([*flange_xyz, *euler_xyz(rotation)], [measured], continuity_seed=measured)
    return np.r_[joints, target[7]]


def _query_act(link, tag, deadline, marked_pair, state, box, horizon, hybrid, timing):
    # export_picks resizes the marked source directly, unlike the placement data.
    if getattr(link, "pick_inputs", False) is True:
        images = _rgb_inputs(marked_pair, direct=True)[None]
    else:
        images = _rgb_inputs(marked_pair)[None]
    # Use exactly the final rectangle drawn on this frame, including a P5 re-selection.
    history = getattr(link, "roll_history", None)
    states = history.append(tag, state, box) if isinstance(history, roll_jepa.FeedbackHistory) else state[None]
    request = (tag, images, states)
    if getattr(link, "requires_goal_uv", False) is True:
        request += (tuple(box),)
    if timing is not None:
        timing.starts["ipc_send"] = time.monotonic()
    link.send(request)
    sent_at = time.monotonic()
    if timing is not None:
        timing.starts["inference_wait"] = sent_at
    remaining = deadline - sent_at
    if remaining <= 0 or not link.poll(remaining):
        raise TimeoutError("策略当前拍推理过期")
    chunk = _receive_chunk(link, tag, horizon, dual=hybrid is not None)
    if timing is not None:
        timing.starts["decode_ensemble"] = time.monotonic()
    return chunk


def _act_step(link, tick, deadline, frames, state, box, plans, horizon, record=None, solver=None,
              push_y=None, hybrid=None, finish=None, representation=None, multistage=None, timing=None,
              execution_steps=1, ensemble_steps=None):
    # imitate_episodes.py --temporal_agg queries at t and includes chunk[t, 0].
    marked_pair = (draw_goal(frames[0], box), frames[1])
    if record is not None:
        record.frames = marked_pair
    tag = tick
    if multistage is not None:
        xyz, quat = tcp_poses(state[None, :6])
        measured = np.r_[xyz[0], quat[0], state[6]]
        stage = multistage.update(tick, measured, frames[0], record.camera_stamps_s[0], plans)
        record.policy_stage = stage
        if stage in ("open", "clear", "done"):
            record.ensemble_tcp = multistage.scripted(tick)
            record.ensemble = tcp_joint_action(record.ensemble_tcp, solver, state[:6])
            return record.ensemble, tick, -1
        tag = multistage.query_tag(tick, measured)
    # After advance, keep predicting at 30 Hz for the original quiet-window
    # detector. Only scheduled queries are admitted to the control ensemble.
    replan = not plans or tick - plans[-1][0] >= execution_steps
    routes = None
    if replan or (finish is not None and "advance" in finish.events):
        chunk = _query_act(link, tag, deadline, marked_pair, state, box, horizon, hybrid, timing)
        if getattr(link, "pick_phase_filter", False) is True:
            chunk, routes = chunk
    else:
        chunk = None
        if finish is not None:
            xyz, _ = tcp_poses(state[None, :6])
            finish.update(tick, xyz[0], state[6], None)
    if hybrid is not None:
        chunk, base_chunk = chunk
        if record is not None:
            record.base_chunk = base_chunk
    if record is not None:
        record.chunk = chunk
        record.pick_routes = routes
    if hybrid is not None:
        tcp = hybrid.step(tick, state, chunk, base_chunk)
    else:
        if chunk is not None:
            if representation is None:
                representation = "absolute_joints" if solver is None else "relative_tcp"
            if representation == "relative_tcp":
                plan = decode_chunk(chunk, state[:6])
                anchor = plan[0, :3] - chunk[0, :3]
                if finish is not None:
                    finish.update(tick, anchor, state[6], chunk)
            else:
                plan = absolute_plan(representation, chunk, state[:6])
                if finish is not None:
                    # Use measured-to-predicted TCP offsets in metres for all four models.
                    if solver is None:
                        xyz, _ = tcp_poses(np.vstack((state[:6], plan[:, :6])))
                        anchor, targets = xyz[0], xyz[1:]
                    else:
                        anchor = tcp_poses(state[None, :6])[0][0]
                        targets = plan[:, :3]
                    finish.update(tick, anchor, state[6], targets - anchor)
            if replan:
                plans.append((tick, plan) if routes is None else (tick, plan, routes))
        if ensemble_steps is not None:
            while plans and tick - plans[0][0] >= ensemble_steps:
                plans.popleft()
        if routes is None:
            target = ensemble_at(plans, tick)
        else:
            target, count = pick_ensemble_at(plans, tick)
            if record is not None:
                record.ensemble_count = count
        if solver is None:
            prediction = target
        else:
            tcp = target
            if multistage is not None:
                # Keep the native ACT ensemble even if the proposed command is rejected.
                record.native_tcp = tcp.copy()
            if multistage is not None and stage == "push":
                tcp = multistage.aggregate_push(tick, plans, measured, tcp)
            if push_y is not None:
                push_y.apply(tcp, plans, tick, anchor, state[6])
    if solver is not None:
        if multistage is not None:
            tcp = multistage.policy_target(tick, tcp, measured, chunk)
        if record is not None:
            record.ensemble_tcp = tcp
        if timing is not None:
            timing.starts["ik"] = time.monotonic()
        prediction = tcp_joint_action(tcp, solver, state[:6])
    if record is not None:
        record.ensemble = prediction
    origin = tick if hybrid is not None else plans[-1][0]
    return prediction, origin, tick - origin


class _DiffusionSchedule:
    """Time-stamped future joint waypoints for the Piper CAN adapter."""

    def __init__(self):
        self.joint_history, self.grip_history = deque(maxlen=8), deque(maxlen=8)
        self.plans = deque()
        self.pending = None
        self.next_query = 0
        self.has_sent = False

    def step(self, link, tick, stamps, frames, box, horizon):
        if self.pending is not None and link.poll():
            tag, anchor = self.pending
            chunk = _receive_chunk(link, tag, horizon)
            targets = anchor + np.arange(horizon) / FPS
            first = targets.searchsorted(time.monotonic() + DP_EXEC_LATENCY_S, side="right")
            if first == horizon:
                raise TimeoutError("DP 动作块已过期")
            # Replace only future waypoints. Keep older commands until cutover.
            while self.plans and self.plans[-1][0] >= targets[first]:
                self.plans.pop()
            self.plans.extend((targets[i], tag, i, chunk[i]) for i in range(first, horizon))
            self.pending = None
        if self.pending is not None and time.monotonic() >= self.pending[1] + horizon/FPS:
            raise TimeoutError("DP 推理超时，动作块已过期")
        if self.pending is None and tick >= self.next_query:
            states = []
            for stamp in stamps:
                q = next((v for t, v in reversed(self.joint_history) if 0 <= stamp - t <= 2/FPS), None)
                grip = next((v for t, v in reversed(self.grip_history) if 0 <= stamp - t <= 2/FPS), None)
                if q is None or grip is None:
                    break  # Accumulate feedback history at P5 before the first query.
                states.append([*q, grip])
            if len(states) == len(stamps):
                link.send((tick, np.stack([policy_images(pair, box) for pair in frames]),
                           np.asarray(states, dtype=np.float32)))
                self.pending = (tick, stamps[-1])
                self.next_query = tick + DP_QUERY_STEPS
        due = None
        now = time.monotonic()
        while self.plans and self.plans[0][0] <= now:
            due = self.plans.popleft()
        if due is None:
            if self.has_sent and not self.plans:
                raise TimeoutError("新的 DP 动作未在旧动作块结束前就绪")
            return None
        target_time, source_tick, plan_step, prediction = due
        if now - target_time >= 1/FPS:
            raise TimeoutError("DP 当前动作已过期")
        self.has_sent = True
        return prediction, source_tick, plan_step


def rollout(arm, capture, box: tuple, link: Connection, kind: str, horizon: int,
            max_width_mm: float, seconds: float, log, trace: ActTrace | None = None, *,
            push_y: PushYAggregation | None = None, hybrid: ReleaseSwitchACT | None = None,
            finish: PostPushFinish | None = None, smooth_p5: bool = False, multistage=None,
            execution_steps: int = 1, ensemble_steps: int | None = None, pick_guard=None) -> None:
    if (getattr(link, "pick_inputs", False) is True) != (pick_guard is not None):
        raise ValueError("取盒推理必须使用独立的取盒控制检查")
    is_roll = kind == "roll-jepa"
    if is_roll != isinstance(getattr(link, "roll_history", None), roll_jepa.FeedbackHistory):
        raise ValueError("Roll-JEPA 策略和推理进程不匹配")
    if is_roll and (horizon != roll_jepa.HORIZON or trace is None or trace.horizon != horizon
                    or execution_steps != 1 or not link.requires_goal_uv or ensemble_steps is not None
                    or any((push_y, hybrid, multistage, smooth_p5))):
        raise ValueError("Roll-JEPA 需要 16 步单模型逐拍推理和完整记录")
    relative = kind in ("act-relative", "roll-jepa")
    pick_horizon = roll_jepa.HORIZON if is_roll else PICK_HORIZON
    if pick_guard is not None and (not relative or horizon != pick_horizon or trace is None
                                   or any((push_y, hybrid, finish, multistage, smooth_p5))
                                   or ensemble_steps is not None
                                   or execution_steps != 1):
        raise ValueError("取盒需要匹配的相对 TCP 逐拍推理和完整记录")
    if pick_guard is not None:
        ensemble_steps = link.pick_ensemble_steps
    if ensemble_steps is not None and (not relative or not 1 <= ensemble_steps <= horizon
                                       or execution_steps != 1 or any((hybrid, multistage, push_y))):
        raise ValueError("短时间集成要求逐拍重规划的相对 TCP 单模型，集成长度不能超过预测长度")
    if execution_steps != 1 and (kind not in ACT_REPRESENTATIONS or not 1 < execution_steps <= horizon
                                 or any((hybrid, multistage, push_y, smooth_p5))):
        raise ValueError("执行窗口必须在单模型 ACT 的预测范围内")
    if multistage is not None and (kind != "act-relative" or horizon != multistage.horizon
                                   or any((finish, hybrid, smooth_p5, push_y)) or trace is None):
        raise ValueError("多阶段策略需要独立的 50 步相对 TCP 调度和完整记录")
    if smooth_p5 and (kind != "act" or horizon != 50):
        raise ValueError("P5 平滑仅适用于 50 步绝对关节角 ACT")
    if finish is not None and (kind not in CHUNK_REPRESENTATIONS or hybrid is not None or horizon != finish.horizon):
        raise ValueError("撤手自动结束要求匹配预测长度的单模型")
    if hybrid is not None and (kind != "act-relative" or push_y is not None or horizon != hybrid.horizon):
        raise ValueError("双模型要求 50 拍相对末端 ACT，不能与增量 Y 同时使用")
    if push_y is not None and kind != "act-relative":
        raise ValueError("增量 Y 集成仅适用于相对末端 ACT")
    if is_roll:
        # Discard the last stationary preview even if tick zero is missed.
        link.roll_history = roll_jepa.FeedbackHistory()
    history_steps = 2 if kind == "dp" else 1
    dp = _DiffusionSchedule() if kind == "dp" else None
    plans = deque()
    representation = CHUNK_REPRESENTATIONS.get(kind, "absolute_joints")
    solver = fixture_ik(arm.joint_limits) if representation.endswith("_tcp") else None
    limits = CommandLimits(arm, max_width_mm)
    p5_anchor = None
    blend_step = 0
    pick = FixturePickup(arm, None)
    arm.write_command(arm.robot.set_speed_percent, PLACEMENT_SDK_SPEED_PERCENT)
    start = time.monotonic()
    last_tick = -1
    while time.monotonic() - start < seconds:
        now = time.monotonic()
        tick = int((now-start)*FPS)
        if tick <= last_tick:
            time.sleep(max(0, start + (last_tick+1)/FPS - now))
            continue
        deadline = start + (tick+1)/FPS
        timing = None
        record = None
        if trace is not None:
            timing = TickTiming(tick, start + tick/FPS, now, deadline)
            trace.timings.append(timing)
        try:
            arm.poll()
            fault = arm.motion_block()
            if fault:
                raise RuntimeError(fault)
            pick.check_gripper()
            if time.time()-min(arm.joints.timestamp, arm.grip.timestamp) > 2/FPS:
                raise TimeoutError("策略观测的关节或夹爪反馈过期")
            measured = np.asarray(arm.joints.msg)
            state = np.asarray([*measured, arm.gripper_width_mm()/1000], dtype=np.float32)
            if not np.isfinite(state).all():
                raise ValueError("机械臂状态无效")
            if trace is not None:
                timing.starts["capture"] = time.monotonic()
                trace.check_ready()
                stamps, frames, camera_stamps = capture(history_steps)
                record = ActTick(tick, now, camera_stamps[-1], arm.joints.timestamp, arm.grip.timestamp,
                                 tuple(frames[-1]), state)
            else:
                stamps, frames = capture(history_steps)
            last_tick = tick
            if timing is not None:
                timing.starts["preprocess"] = time.monotonic()
            if dp is None:
                prediction, source_tick, plan_step = _act_step(
                    link, tick, deadline, frames[-1], state, box, plans, horizon, record, solver,
                    push_y=push_y, hybrid=hybrid, finish=finish, representation=representation,
                    multistage=multistage, timing=timing, execution_steps=execution_steps,
                    ensemble_steps=ensemble_steps)
            else:
                # Map both SDK feedback timestamps to the monotonic camera clock.
                offset = time.monotonic() - time.time()
                dp.joint_history.append((arm.joints.timestamp + offset, state[:6]))
                dp.grip_history.append((arm.grip.timestamp + offset, state[6]))
                action = dp.step(link, tick, stamps, frames, box, horizon)
                if action is None:
                    continue
                prediction, source_tick, plan_step = action
            if timing is not None:
                timing.starts["limits"] = time.monotonic()
            # Validate the raw ensemble even when its weight is close to zero.
            q, width = limits.apply(prediction, measured)
            if pick_guard is not None:
                width = pick_guard.check(arm, tick, q, width)
                if pick_guard.done:
                    return
            if smooth_p5 and blend_step < P5_BLEND_STEPS:
                if p5_anchor is None:
                    p5_anchor = measured.copy()
                # Count commands, not wall-clock ticks. Leave the jaw and raw log intact.
                blend_step += 1
                if blend_step < P5_BLEND_STEPS:
                    u = blend_step / P5_BLEND_STEPS
                    w = u**3 * (10 + u * (-15 + 6*u))
                    blended = prediction.copy()
                    blended[:6] = p5_anchor + w * (prediction[:6] - p5_anchor)
                    q, width = limits.apply(blended, measured)
            checked = time.monotonic()
            if timing is not None:
                timing.checked = checked
            if checked >= deadline:
                raise TimeoutError("策略下发时已超出当前控制拍")
            if timing is not None:
                timing.starts["send_joints"] = checked
            arm.send_joints(q)
            if record is not None:
                timing.starts["send_gripper"] = time.monotonic()
                record.sent_joints = q
            arm.set_gripper_width(width)
            if record is not None:
                timing.starts["action_log"] = time.monotonic()
                record.sent_width_m = width/1000
            limits.last = q
            log.writerow([tick, *state, *prediction, *q, width/1000, source_tick, plan_step])
            if (finish is not None and finish.done) or (multistage is not None and multistage.done):
                return
        except BaseException as exc:
            if timing is not None:
                timing.error = str(exc) or type(exc).__name__
            if record is not None:
                record.error = str(exc) or type(exc).__name__
            raise
        finally:
            if record is not None:
                trace.submit(record)
            if timing is not None:
                timing.done = time.monotonic()
