"""Timestamped robot telemetry and bounded, operator-labelled descent experiments."""

import csv
import json
import select
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

from .motor_telemetry import (MOTOR_FIELDS, GRIPPER_MOTOR_FIELDS,
                              MOTOR_TELEMETRY_CONTRACT, unavailable_gripper_motor,
                              GRIPPER_STATUS_FIELDS, GRIPPER_STATUS_FLAGS, gripper_status_fields)
from .self_torque_features import FEATURE_FIELDS, FEATURE_METADATA, J3ChangeFeatures
from .obstruction_monitor import MONITOR_FIELDS, ObstructionMonitor, ZDescentGate
from .insertion_signal_test import InsertionSignalTest, SIGNAL_TEST_FIELDS
from .storage import atomic_json
from ..workflow.types import RobotSnapshot

STATE_FIELDS = ["joint_source_unix_s", "tcp_source_unix_s", "gripper_source_unix_s",
                "gripper_width_m", "gripper_force_n", "gripper_mode"]
STATE_FIELDS += GRIPPER_STATUS_FIELDS
STATE_FIELDS += GRIPPER_MOTOR_FIELDS
STATE_FIELDS += [f"joint{i}_position_rad" for i in range(1, 7)]
STATE_FIELDS += [f"flange_{axis}" for axis in ("x_m", "y_m", "z_m", "roll_rad", "pitch_rad", "yaw_rad")]
STATE_FIELDS += ["target_z_m", "phase", "contact_state", "event_id"]
STATE_FIELDS += ["descent_progress_age_s", "descent_progress_timeout_s"]
FIELDS = ["elapsed_s", "host_unix_s"] + MOTOR_FIELDS + STATE_FIELDS + FEATURE_FIELDS


def motor_sample(robot, previous=None, now=None):
    """Copy SI-unit SDK values; preserve each joint's asynchronous source stamp."""
    now = time.time() if now is None else now
    previous = previous or {}
    row, stamps = {"host_unix_s": now}, {}
    for index in range(1, 7):
        message = robot.get_motor_states(index)
        if message is None:
            raise RuntimeError(f"关节{index}缺少高速反馈")
        stamp = float(message.timestamp)
        current, torque = float(message.msg.current), float(message.msg.torque)
        if not np.isfinite([stamp, current, torque]).all():
            raise RuntimeError(f"关节{index}反馈包含无效数值")
        if not -.02 <= now - stamp <= .25:
            raise RuntimeError(f"关节{index}高速反馈过期")
        if stamp < previous.get(index, stamp):
            raise RuntimeError(f"关节{index}时间戳倒退")
        stamps[index] = stamp
        prefix = f"joint{index}_"
        velocity = float(message.msg.velocity)
        if not np.isfinite(velocity):
            raise RuntimeError(f"关节{index}速度反馈无效")
        position = getattr(message.msg, "position", None)
        if position is not None:
            position = float(position)
            if not np.isfinite(position):
                raise RuntimeError(f"关节{index}电机位置反馈无效")
        row.update({prefix + "motor_position_rad": position,
                    prefix + "velocity_rad_s": velocity, prefix + "source_unix_s": stamp,
                    prefix + "new_feedback": int(stamp > previous.get(index, -float("inf"))),
                    prefix + "current_a": current, prefix + "torque_nm": torque})
    return row, stamps


class FeedbackNotReady(RuntimeError):
    """A feedback stream has no fresh frame yet."""


def fresh(message, label, previous=None):
    if message is None:
        raise FeedbackNotReady(f"缺少{label}反馈")
    stamp = float(message.timestamp)
    if not np.isfinite(stamp) or not -.02 <= time.time() - stamp <= .25:
        raise FeedbackNotReady(f"{label}反馈过期")
    if previous is not None and stamp < previous:
        raise RuntimeError(f"{label}时间戳倒退")
    return stamp


def gripper_state(gripper):
    message = gripper.get_gripper_status()
    stamp = fresh(message, "夹爪")
    msg = message.msg
    if msg.mode != "width":
        raise RuntimeError(f"夹爪反馈模式为{msg.mode}，不能作为米制开度；请检查控制模式")
    flags = msg.foc_status
    faults = [name for name in ("voltage_too_low", "motor_overheating", "driver_overcurrent",
                                "driver_overheating", "sensor_status", "driver_error_status")
              if getattr(flags, name)]
    if faults:
        raise RuntimeError(f"夹爪故障：{faults}")
    values = [float(msg.value), float(msg.force)]
    if not np.isfinite(values).all():
        raise RuntimeError("夹爪开度/力反馈无效")
    return {**unavailable_gripper_motor(), "gripper_source_unix_s": stamp, "gripper_width_m": values[0],
            "gripper_force_n": values[1],
            **gripper_status_fields({"status_code": getattr(msg, "status_code", None),
                "foc_status": {name: getattr(flags, name, None)
                               for name in GRIPPER_STATUS_FLAGS.values()}}),
            "gripper_mode": msg.mode}


def feedback_sample(robot, gripper, previous):
    joint, tcp = robot.get_joint_angles(), robot.get_tcp_pose()
    js = fresh(joint, "关节", previous.get("joint"))
    ts = fresh(tcp, "法兰", previous.get("tcp"))
    q, pose = np.array(joint.msg, float), np.array(tcp.msg, float)
    if q.shape != (6,) or pose.shape != (6,) or not np.isfinite(np.r_[q, pose]).all():
        raise RuntimeError("关节或法兰反馈不是六个有限数值")
    grip = gripper_state(gripper)
    if grip["gripper_source_unix_s"] < previous.get("gripper", -float("inf")):
        raise RuntimeError("夹爪时间戳倒退")
    previous.update(joint=js, tcp=ts, gripper=grip["gripper_source_unix_s"])
    row = dict(grip, joint_source_unix_s=js, tcp_source_unix_s=ts)
    row.update({f"joint{i+1}_position_rad": float(value) for i, value in enumerate(q)})
    row.update({f"flange_{key}": float(value) for key, value in zip(
        ("x_m", "y_m", "z_m", "roll_rad", "pitch_rad", "yaw_rad"), pose)})
    return row, pose, q


def keyboard_command():
    """Canonical terminal input: contact on/off, free marker, or stop."""
    if not select.select([sys.stdin], [], [], 0)[0]:
        return None
    line = sys.stdin.readline()
    if not line:
        raise RuntimeError("终端关闭，停止实验")
    return line.strip().lower()


class EventLog:
    """Manual labels are annotations, never a force sensor or safety gate."""

    def __init__(self, stream, started, on_event=None):
        self.stream, self.started = stream, started
        self.on_event = on_event
        self.contact, self.index = "unknown", 0

    def emit(self, kind, detail=None):
        self.index += 1
        monotonic = time.monotonic()
        row = {"event_id": self.index, "elapsed_s": monotonic-self.started,
               "host_monotonic_s": monotonic, "host_unix_s": time.time(),
               "kind": kind, "contact_state": self.contact, "detail": detail}
        self.stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.stream.flush()
        if self.on_event is not None:
            self.on_event(row)

    def command(self, command):
        if command is None:
            return False
        if command == "":
            self.emit("operator_stop")
            return True
        if command in ("c", "r"):
            self.contact = "contact" if command == "c" else "no_contact"
            self.emit("manual_contact_on" if command == "c" else "manual_contact_off")
            print(f"接触标记：{self.contact}", flush=True)
        elif command == "m" or command.startswith("m "):
            self.emit("manual_marker", command[2:] or None)
        else:
            print("输入 c+Enter 标记接触，r+Enter 标记释放，m 备注+Enter 标记事件，空Enter停止。", flush=True)
        return False


def descent_goal(start, distance_mm):
    from tube_sorting.common.kinematics.kinematics import vertical_pose, vertical_tilt_rad
    pose = np.array(start, float)
    if (pose.shape != (6,) or not np.isfinite(pose).all()
            or not np.isfinite(distance_mm) or not 0 < distance_mm <= 50):
        raise ValueError("下降距离须在0..50mm内，起点须为有效六维法兰位姿")
    if vertical_tilt_rad(pose) > .02:
        raise ValueError("下降起点工具不是竖直向下姿态")
    pose = vertical_pose(pose)
    pose[2] -= distance_mm / 1000
    return pose


def check_motion_bounds(pose, anchor, goal, config, width, grip_width):
    from tube_sorting.common.calibration.camera.transforms import from_pose, pose_distance
    tolerance = config["arm"]["motion_position_tolerance_m"]
    if np.linalg.norm(pose[:2]-anchor[:2]) > tolerance:
        raise RuntimeError("实验中XY偏离竖直路径")
    if not goal[2]-tolerance <= pose[2] <= anchor[2]+tolerance:
        raise RuntimeError("实验中法兰Z超出限定行程")
    if pose_distance(from_pose(pose), from_pose(anchor))[1] > config["arm"]["motion_orientation_tolerance_rad"]:
        raise RuntimeError("实验中工具姿态偏离起点")
    if abs(width-grip_width) > .001:
        raise RuntimeError("实验中夹爪开度改变")


class OperatorStoppedDescent(RuntimeError):
    """Request the existing driver's callback-abort hold during MoveL."""


class GuiPlacementDescent:
    """Run the GUI placement executor independently of telemetry and disk I/O."""

    def __init__(self, transport, segment, speed, timeout):
        self.transport, self.segment = transport, segment
        self.speed, self.timeout = speed, timeout
        self.stop_requested = threading.Event()
        self.done = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name="torque-gui-descent", daemon=False)

    def _progress(self):
        if self.stop_requested.is_set():
            raise OperatorStoppedDescent("Operator stopped the descent")

    def _run(self):
        try:
            if not self.stop_requested.is_set():
                self.transport.execute_prepared(
                    self.segment, self.speed, timeout_s=self.timeout,
                    progress_callback=self._progress)
        except BaseException as error:
            cause = error
            while cause is not None and not isinstance(cause, OperatorStoppedDescent):
                cause = cause.__cause__
            if cause is None:
                self.error = error
        finally:
            self.done.set()

    def start(self):
        self.thread.start()

    def stop_and_join(self):
        self.stop_requested.set()
        self.thread.join()


def _feedback_snapshot(extra, pose, joints):
    """Copy the already validated recording feedback for the motion worker."""
    return RobotSnapshot(np.array(joints, copy=True), np.array(pose, copy=True),
                         extra["gripper_width_m"], time.monotonic(),
                         {k: extra[f"{k}_source_unix_s"] for k in ("joint", "tcp", "gripper")},
                         extra.get("gripper_force_n"))


def run_experiment(arm, guard, config, args, anchor, output, motor_sample, report):
    """Record the selected MoveJ or GUI placement executor with operator stop."""
    from ..hardware.slot_approach import hold_current_joints
    from tube_sorting.common.motion.service import Transport
    anchor = np.array(anchor, float)
    goal = anchor.copy()
    segment, transport = None, None
    movej_options = getattr(args, "vertical_movej_config", None)
    movej_control = getattr(args, "vertical_movej_control", None)
    motion_arm, latest_feedback = arm, [None]
    if movej_control is not None:
        from tube_sorting.common.motion.insertion_movej import METHOD2_CONTROL
        if movej_options is None or movej_control != METHOD2_CONTROL:
            raise ValueError("Unknown loaded MoveJ collection control profile")
        extra, pose, joints = feedback_sample(arm.driver.robot, arm.driver.gripper, {})
        latest_feedback[0] = _feedback_snapshot(extra, pose, joints)
        # Match the comparison's fast feedback facade. Never perform the
        # adapter's multi-frame blocking snapshot inside the 50Hz worker.
        motion_arm = SimpleNamespace(driver=arm.driver, fk=arm.fk,
                                     snapshot=lambda: latest_feedback[0])
    if args.record_mode == "descent":
        if getattr(args, "target_z_m", None) is not None:
            from tube_sorting.common.kinematics.kinematics import vertical_pose
            goal = vertical_pose(anchor)
            goal[2] = float(args.target_z_m)
            if not np.isfinite(goal[2]) or not 0 < anchor[2]-goal[2] <= .050:
                raise ValueError("固定Z下降目标必须低于当前高位且行程不超过50mm")
        else:
            goal = descent_goal(anchor, args.descent_mm)
        if movej_options is not None:
            from tube_sorting.common.motion.insertion_movej import prepare
            goal[3:] = anchor[3:]
            if movej_control is not None:
                from tube_sorting.common.motion.insertion_movej import response_target_indices
                segment = prepare(motion_arm, config, anchor, goal, movej_options,
                                  maximum_speed_mm_s=5., time_profile=movej_control["time_profile"])
                segment.update(response_step_mm=movej_control["response_step_mm"],
                               command_policy=movej_control["command_policy"])
                segment["response_command_indices"] = response_target_indices(segment)
            else:
                segment = prepare(arm, config, anchor, goal, movej_options)
        else:
            transport = Transport(arm, config)
            q = np.array(arm.driver.robot.get_joint_angles().msg, float)
            poses, joints = transport.ik.path(anchor, goal, q)
            segment = {"start_tcp": anchor, "tcp_path": poses, "joint_path": joints,
                       "motion": "movel", "keep_vertical": True}
        from .storage import json_value
        (output / "descent_plan.json").write_text(json.dumps(json_value({
            "executor": "InsertionMoveJ" if movej_options is not None else "Transport.execute_prepared -> PiperAdapter.move_tcp",
            "segment": segment, "speed_percent": args.descent_speed_percent,
            "collision_certified": False}), indent=2) + "\n")
    report["descent_execution_method"] = (movej_options["method"] if movej_options is not None
                                          else "gui_placement_transport_execute_prepared")
    if movej_options is not None:
        report["obstruction_protocol"] = getattr(args, "obstruction_protocol", None)
    if movej_control is not None:
        report["movej_control"] = dict(movej_control)
        report["motion_feedback_source"] = "recording_loop_cached_fresh_feedback"
    report["descent_target_flange_pose_m_rad"] = goal.tolist()
    report["motor_telemetry_contract"] = MOTOR_TELEMETRY_CONTRACT
    report["recording_schema_version"] = 3
    report["self_torque_features"] = FEATURE_METADATA.copy()
    report["contact_events_source"] = "manual_keyboard_annotation"
    started = next_tick = time.monotonic()
    previous, motor_stamps = {}, {}
    phase = "baseline" if args.record_mode == "descent" else "static_hold"
    target_z, count = anchor[2], 0
    published_phase = None
    motion = None
    change_features = J3ChangeFeatures()
    report["record_end_reason"] = None
    report["descent_command_sent"] = False
    monitor_config = getattr(args, "obstruction_monitor_config", None)
    monitor = ObstructionMonitor(monitor_config) if monitor_config is not None else None
    signal_mode = getattr(args, "signal_test_mode", None)
    signal_test = InsertionSignalTest(signal_mode) if signal_mode is not None else None
    if signal_test and (args.record_mode != "descent" or monitor is None or movej_control is None):
        raise ValueError("信号测试模式需要连续MoveJ力矩采集和原有运动保护")
    frozen_thresholds = getattr(args, "frozen_obstruction_thresholds", None)
    warm_baseline = getattr(args, "warm_features_during_baseline", False)
    moving_reference = getattr(args, "j3_moving_reference_nm", None)
    reference_started = False
    reference_gate = None
    if moving_reference is not None:
        if not np.isfinite(moving_reference) or frozen_thresholds is None or monitor is None:
            raise ValueError("Moving reference requires finite torque and frozen approach thresholds")
        reference_gate = ZDescentGate(monitor.config["motion_window_ms"]/1000,
                                     monitor.config["motion_min_drop_mm"])
        warm_baseline = False
        report["self_torque_features"].update(
            version=2, initialization="free-moving torque prior at first measured descent; stationary history excluded",
            input="distinct actual J3 SDK frames plus same-loading free-motion mean filter prior",
            moving_reference_nm=float(moving_reference),
            prior_window_s=.8, warmup_s={"window_mean_diff": 0., "fast_slow_diff": 0.},
            prior_is_sensor_data=False)
    if frozen_thresholds is not None:
        if monitor is None:
            raise ValueError("Frozen thresholds require an obstruction monitor")
        monitor.use_frozen_thresholds(frozen_thresholds)
        report["obstruction_calibration_source"] = getattr(args, "obstruction_calibration_source", None)
    if warm_baseline:
        report["self_torque_features"]["initialization"] = "stationary pre-trial baseline; continued into descent"
    stop_on_obstruction = getattr(args, "stop_on_obstruction", False)
    if stop_on_obstruction and (monitor is None or args.record_mode != "descent"):
        raise ValueError("自动受阻停止必须启用下降模式和实时遮挡检测器")
    report["automatic_obstruction_stop_enabled"] = stop_on_obstruction
    if stop_on_obstruction:
        report["self_torque_features"]["use"] = "real-time experimental obstruction monitor; stop and hold on alert"
    if monitor:
        report["recording_schema_version"] = 6 if warm_baseline or frozen_thresholds is not None else 5
        if moving_reference is not None:
            report["recording_schema_version"] = 7
    if movej_options is not None:
        report["recording_schema_version"] = 9 if movej_control is not None else 8
    if signal_test:
        report["recording_schema_version"] = 10
        report["signal_test_mode"] = signal_mode
    holding_width = report["actual_gripper_width_m"]
    progress_timeout = getattr(args, "descent_progress_timeout_s", None)
    if progress_timeout is not None and (
            args.record_mode != "descent" or monitor is None
            or not np.isfinite(progress_timeout) or progress_timeout <= 0):
        raise ValueError("Descent progress guard requires a monitor and positive timeout")
    progress_z, progress_at, command_requested_at = float(anchor[2]), None, None
    if progress_timeout is not None:
        report["descent_progress_guard"] = {
            "timeout_s": float(progress_timeout), "source": "arm.place_approach_timeout_s",
            "minimum_drop_mm": monitor.config["motion_min_drop_mm"],
            "meaning": "no-progress stop; not a physical obstruction label"}
    simple_keyboard = getattr(args, "simple_keyboard", False)
    terminal_keyboard = getattr(args, "terminal_keyboard", True)
    if simple_keyboard:
        report["contact_events_source"] = "not_annotated"
    automatic_stop = stop_on_obstruction or signal_mode == "stop"
    simple_prompt = ("下降记录中：Enter或q+Enter停止并保持；受阻自动停止。" if automatic_stop else
                     "下降记录中：Enter停止当前试插；q+Enter结束。力矩报警仅记录，请观察接触并及时停止。")
    if signal_test:
        print("信号测试模式：夹爪累计偏移h=5；J2斜率0.5483 A/s；"
              + ("任一通道触发停止保持，并报告来源。" if signal_mode == "stop" else "两通道触发均只记录，请及时人工停止。"), flush=True)
    if terminal_keyboard:
        print(simple_prompt if simple_keyboard else
              "记录中：c+Enter=接触，r+Enter=释放，m 备注+Enter=事件，空Enter=停止并保持。", flush=True)
    with (output / "events.jsonl").open("x") as event_stream, (output / "samples.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS + (MONITOR_FIELDS if monitor else [])
                                + (SIGNAL_TEST_FIELDS if signal_test else []))
        writer.writeheader()
        events = EventLog(event_stream, started, on_event=getattr(args, "on_event", None))
        events.emit("recording_start", {"mode": args.record_mode,
                                       "obstruction_label": getattr(args, "obstruction", None),
                                       "label_source": "operator_run_label"})
        try:
            while True:
                guard.raise_if_failed()
                arm.driver._check_cancelled()
                if motion is not None and motion.error is not None:
                    raise motion.error
                command = keyboard_command() if terminal_keyboard else None
                if simple_keyboard:
                    stop = command in ("", "q")
                    if stop:
                        events.emit("operator_stop")
                else:
                    stop = events.command(command)
                row, motor_stamps = motor_sample(arm.driver.robot, motor_stamps)
                extra, actual, joints = feedback_sample(arm.driver.robot, arm.driver.gripper, previous)
                limits = np.asarray(config["arm"]["joint_limits_rad"])
                if np.any(joints < limits[:, 0]) or np.any(joints > limits[:, 1]):
                    raise RuntimeError("实验中关节反馈超限")
                check_motion_bounds(actual, anchor, goal, config, extra["gripper_width_m"], holding_width)
                if movej_control is not None:
                    latest_feedback[0] = _feedback_snapshot(extra, actual, joints)
                now = time.monotonic()
                auto_end = False
                if stop:
                    report["record_end_reason"] = "operator_stop"
                    report["operator_stop_command"] = command
                    if motion is not None:
                        motion.stop_and_join()
                        if motion.error is not None:
                            raise motion.error
                    hold = hold_current_joints(arm.driver.robot)
                    report["record_stop_hold"] = hold
                    if not hold["requested"]:
                        raise RuntimeError(f"无法确认停止保持：{hold}")
                    events.emit("descent_stop_hold_returned", {"reason": "operator_stop", "hold": hold})
                    if getattr(args, "on_hold", None) is not None:
                        args.on_hold(hold)
                    phase, target_z = "operator_stop_hold", actual[2]
                elif phase == "baseline" and now-started >= args.baseline_seconds:
                    if warm_baseline and not all(change_features.values[key]
                            for key in ("j3_window_ready", "j3_fast_slow_ready")):
                        raise RuntimeError("试插前力矩特征未完成预热，禁止下降")
                    if movej_options is not None:
                        from tube_sorting.common.motion.insertion_movej import InsertionMoveJ
                        if movej_control is not None:
                            motion = InsertionMoveJ(motion_arm, config, segment, args.descent_speed_percent,
                                                   config["arm"]["joint_timeout_s"], response_driven=True)
                        else:
                            motion = InsertionMoveJ(arm, config, segment, args.descent_speed_percent,
                                                   config["arm"]["joint_timeout_s"])
                    else:
                        motion = GuiPlacementDescent(transport, segment, args.descent_speed_percent,
                                                     config["arm"]["joint_timeout_s"])
                    phase, target_z = "descending", goal[2]
                    progress_z = float(actual[2])
                    command_requested_at = now
                    progress_at = now if movej_options is None else None
                    events.emit("movej_command" if movej_options is not None else "movel_command", {"flange_pose_m_rad": goal.tolist(),
                                                "speed_percent": args.descent_speed_percent,
                                                "executor": report["descent_execution_method"]})
                    motion.start()
                    report["descent_command_sent"] = True
                elif phase == "descending" and motion.done.is_set():
                    if motion.error is not None:
                        raise motion.error
                    phase = "endpoint_hold"
                    events.emit("descent_arrived")
                    if getattr(args, "auto_stop_at_goal", False):
                        auto_end = True
                        report["record_end_reason"] = "goal_reached"
                row.update(extra, elapsed_s=now-started, target_z_m=float(target_z), phase=phase,
                           contact_state=events.contact, event_id=events.index)
                no_progress = False
                if progress_timeout is not None:
                    if phase == "descending" and movej_options is not None and progress_at is None:
                        first_command = getattr(motion, "command_started_monotonic_s", None)
                        if first_command is not None:
                            progress_at = first_command
                            report["descent_progress_guard"]["clock"] = "first_actual_movej_send"
                            events.emit("movej_first_command_sent", {"host_monotonic_s": first_command})
                        elif command_requested_at is not None and now-command_requested_at >= progress_timeout:
                            report["record_end_reason"] = "descent_command_not_sent"
                            raise RuntimeError(f"MoveJ初始化超时：{progress_timeout:g}秒内未实际发出下降目标，停止本轮")
                    if phase == "descending" and progress_at is not None:
                        if progress_z-float(actual[2]) >= monitor.config["motion_min_drop_mm"]/1000:
                            progress_z, progress_at = float(actual[2]), now
                        age = now-progress_at
                        no_progress = age >= progress_timeout
                    else:
                        age = 0.
                    row.update(descent_progress_age_s=age, descent_progress_timeout_s=progress_timeout)
                if moving_reference is not None:
                    if phase == "descending" and not reference_started:
                        moving, _, _ = reference_gate.update(
                            row["tcp_source_unix_s"], row["flange_z_m"], row["joint3_source_unix_s"])
                        if moving:
                            change_features.prime_moving_reference(
                                row["joint3_source_unix_s"], moving_reference, args.rate_hz)
                            reference_started = True
                            events.emit("moving_reference_initialized", {"torque_nm": moving_reference})
                    if reference_started:
                        row.update(change_features.update(row["joint3_source_unix_s"], row["joint3_torque_nm"]))
                    else:
                        row.update(change_features.values)
                elif phase in ("descending", "endpoint_hold") or (warm_baseline and phase == "baseline"):
                    row.update(change_features.update(row["joint3_source_unix_s"],
                                                       row["joint3_torque_nm"]))
                else:
                    change_features.reset()
                    row.update(change_features.values)
                if signal_test:
                    command_start = getattr(motion, "command_started_monotonic_s", None)
                    signal_t = now-command_start if command_start is not None else None
                    row.update(signal_test.process(row, signal_t, events.emit))
                if monitor:
                    row.update(monitor.process(row, events.emit))
                    unavailable = row["obstruction_monitor_state"] == "insufficient_calibration"
                    if (phase == "descending" and (
                            stop_on_obstruction and monitor.first_alert is not None
                            or (stop_on_obstruction or progress_timeout is not None) and unavailable
                            or no_progress
                            or signal_test is not None and signal_test.should_stop)):
                        reason = ("signal_test_detected" if signal_test is not None and signal_test.should_stop else
                                  "obstruction_detected" if stop_on_obstruction and monitor.first_alert else
                                  "monitor_unavailable" if unavailable else "descent_no_progress")
                        if no_progress:
                            events.emit("descent_no_progress", report["descent_progress_guard"])
                            print(f"下降{progress_timeout:g}秒无有效Z进展，停止并保持；请检查运动与接触情况。", flush=True)
                        stop_detail = {"reason": reason}
                        if reason == "signal_test_detected":
                            stop_detail["signal_test_sources"] = signal_test.first_trigger_sources
                        events.emit("automatic_descent_stop_requested", stop_detail)
                        # Abort the outstanding MoveL through its existing guarded
                        # callback, join it, then explicitly hold before returning.
                        motion.stop_and_join()
                        if motion.error is not None:
                            raise motion.error
                        hold = hold_current_joints(arm.driver.robot)
                        report["automatic_stop_hold"] = hold
                        if not hold.get("requested"):
                            raise RuntimeError(f"无法确认自动停止保持：{hold}")
                        events.emit("descent_stop_hold_returned", {**stop_detail, "hold": hold})
                        if reason == "signal_test_detected":
                            sources = signal_test.first_trigger_sources
                            report["signal_test_stop_sources"] = sources
                            names = {"j2": "J2电流上升斜率", "gripper": "夹爪反馈累计向下偏移"}
                            print("本次已停止保持，触发来源："+" + ".join(names[s] for s in sources)
                                  + ("（同一采样时刻触发）。" if len(sources) > 1 else "。"), flush=True)
                        if getattr(args, "on_hold", None) is not None:
                            args.on_hold(hold)
                        report["record_end_reason"] = reason
                        row["phase"] = reason+"_hold"
                        auto_end = True
                on_phase = getattr(args, "on_phase", None)
                if on_phase is not None and row["phase"] != published_phase:
                    on_phase(row["phase"], float(row["flange_z_m"]))
                    published_phase = row["phase"]
                writer.writerow(row)
                stream.flush()
                count += 1
                if stop or auto_end:
                    break
                next_tick += 1/args.rate_hz
                if next_tick < time.monotonic():
                    next_tick = time.monotonic()
                time.sleep(max(0, next_tick-time.monotonic()))
        except BaseException as error:
            try:
                if motion is not None:
                    motion.stop_and_join()
                report["record_abort_hold"] = hold_current_joints(arm.driver.robot)
            finally:
                events.emit("recording_aborted", f"{type(error).__name__}: {error}")
            raise
        finally:
            if motion is not None:
                motion.stop_and_join()
                if movej_options is not None:
                    report["movej_execution"] = motion.diagnostics
                    if movej_control is not None:
                        atomic_json(output / "responses.json", getattr(motion, "response_events", []))
            events.emit("recording_end", {"samples": count})
            if signal_test:
                signal_test.finish(output, report)
            if monitor:
                if getattr(args, "freeze_calibration_at_goal", False) and report["record_end_reason"] == "goal_reached":
                    monitor.freeze_calibration(events.emit, float(goal[2]))
                monitor.finish(output, report)
    return count
