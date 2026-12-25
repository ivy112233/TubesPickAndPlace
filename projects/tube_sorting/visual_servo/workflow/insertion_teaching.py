"""Manual insertion corrections with monitored descents and multimodal evidence."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import time
from types import SimpleNamespace

import numpy as np
import yaml

from tube_sorting.common.calibration.camera.records import file_reference
from tube_sorting.common.recording.obstruction_monitor import config_from_args
from tube_sorting.common.recording.placement import PlacementRecorder
from tube_sorting.common.recording.storage import atomic_json, dumps, json_value
from tube_sorting.common.recording.torque_experiment import motor_sample, run_experiment
from tube_sorting.common.motion.insertion_movej import METHOD2_CONTROL, method2_options
from tube_sorting.common.kinematics.kinematics import vertical_pose
from tube_sorting.common.motion.service import Transport
from . import torque_collection as collection
from tube_sorting.common.workflow import slot_approach_common as destination
from tube_sorting.common.workflow.types import slot_indices
from tube_sorting.common.workflow.errors import ExecutionCancelled


def interrupted(error):
    return isinstance(error, (KeyboardInterrupt, ExecutionCancelled))


def descent_motion(options):
    """Use the signal test's motion protocol for paired collection."""
    if options["batch"]["enabled"]:
        return method2_options(options["vertical_movej"]), METHOD2_CONTROL.copy(), 1
    return (options["vertical_movej"], options.get("torque_collection", {}).get("movej_control"),
            options["descent_speed_percent"])


def obstruction_protocol(config, options):
    """Bind future threshold fitting to this motion and feature configuration."""
    movej, control, speed = descent_motion(options)
    protocol = {"method": movej["method"],
            "vertical_movej": movej,
            "speed_percent": speed,
            "config_fingerprint": config.fingerprint,
            "grip_width_m": options["grip_width_m"],
            "trial_start_z_m": options["xy_adjust_flange_z_m"],
            "trial_end_z_m": options["end_flange_z_m"],
            "baseline_seconds": options["baseline_seconds"],
            "telemetry_hz": options["telemetry_hz"], "feature_version": 2,
            "monitor_config": {k: v for k, v in options["obstruction_monitor"].items()
                               if not k.endswith("threshold_nm")}}
    if control is not None:
        protocol["movej_control"] = deepcopy(control)
    return protocol


def load_settings(config, path):
    """Validate all teaching options before camera/CAN allocation."""
    options = yaml.safe_load(Path(path).read_text())
    if options.get("schema_version") != 1:
        raise ValueError("Expected insertion teaching schema 1")
    options.setdefault("observation_window_s", .8)
    options.setdefault("confirm_each_xy_step", False)
    options.setdefault("xy_adjust_flange_z_m", .220)
    options.setdefault("placement_servo_speed_percent", 20)
    options.setdefault("initial_xy_noise", {"enabled": False, "min_radius_mm": 3., "max_radius_mm": 4., "seed": None})
    options.setdefault("batch", {"enabled": False, "rounds": 5})
    from tube_sorting.common.motion.insertion_movej import DEFAULTS, validate
    options.setdefault("vertical_movej", DEFAULTS.copy())
    options["vertical_movej"] = validate(options["vertical_movej"])
    batch = options["batch"]
    if type(batch["enabled"]) is not bool or type(batch["rounds"]) is not int or batch["rounds"] < 1:
        raise ValueError("batch.enabled必须为布尔值，batch.rounds必须为正整数")
    if type(options["confirm_each_xy_step"]) is not bool:
        raise ValueError("confirm_each_xy_step must be boolean")
    numeric = [options[k] for k in (
        "safe_flange_z_m", "xy_adjust_flange_z_m", "end_flange_z_m", "xy_step_mm", "xy_max_step_mm",
        "xy_tolerance_mm", "loading_width_m", "grip_width_m", "release_width_m",
        "gripper_force_n", "baseline_seconds", "telemetry_hz", "session_timeout_s", "observation_window_s")]
    if not np.isfinite(numeric).all() or min(numeric) <= 0:
        raise ValueError("Teaching parameters must be positive finite numbers")
    if (options["safe_flange_z_m"] != collection.HIGH_Z_M
            or options["xy_tolerance_mm"] != collection.CROSS_XY_TOLERANCE_M*1000):
        raise ValueError("Transport requires 250mm high Z and commanded XY steps retain 0.1mm tolerance")
    if not 0 < options["safe_flange_z_m"]-options["end_flange_z_m"] <= .050:
        raise ValueError("Descent must be downward and no longer than 50mm")
    if not .1 <= options["xy_step_mm"] <= options["xy_max_step_mm"] <= 1.:
        raise ValueError("XY step must satisfy 0.1 <= initial <= maximum <= 1mm")
    if (not options["grip_width_m"] < options["loading_width_m"] <= .07
            or not options["grip_width_m"] < options["release_width_m"] <= .07
            or options["telemetry_hz"] > 100):
        raise ValueError("Invalid jaw widths or telemetry rate (maximum 100Hz)")
    for key in ("transit_speed_percent", "placement_servo_speed_percent", "xy_speed_percent", "descent_speed_percent", "lift_speed_percent"):
        if type(options[key]) is not int or not 1 <= options[key] <= (10 if key == "xy_speed_percent" else 100):
            raise ValueError(f"Invalid {key}")
    monitor = options["obstruction_monitor"]
    config_from_args(SimpleNamespace(
        calibration_high_mm=monitor["calibration_high_mm"], calibration_low_mm=monitor["calibration_low_mm"],
        threshold_mad_scale=monitor["mad_scale"], detection_hold_ms=monitor["hold_ms"],
        window_threshold_nm=monitor["window_threshold_nm"], fast_slow_threshold_nm=monitor["fast_slow_threshold_nm"],
        motion_window_ms=monitor["motion_window_ms"], motion_min_drop_mm=monitor["motion_min_drop_mm"]))
    if not (options["end_flange_z_m"]*1000 < monitor["calibration_low_mm"]
            < monitor["calibration_high_mm"] < options["safe_flange_z_m"]*1000):
        raise ValueError("Calibration section must lie strictly within the descent")
    if not monitor["calibration_low_mm"]/1000 <= options["xy_adjust_flange_z_m"] <= options["safe_flange_z_m"]:
        raise ValueError("XY微调高度必须位于无接触校准段下沿至250mm之间")
    if options["xy_adjust_flange_z_m"] >= monitor["calibration_high_mm"]/1000:
        raise ValueError("直接试插的微调高度必须低于校准段上沿，以先完成接近校准")
    if options["baseline_seconds"] < .8:
        raise ValueError("直接试插前基线必须至少0.8秒，以记录训练所需的力矩窗口")
    noise = options["initial_xy_noise"]
    if (type(noise["enabled"]) is not bool
            or not np.isfinite([noise["min_radius_mm"], noise["max_radius_mm"]]).all()
            or not 0 < noise["min_radius_mm"] <= noise["max_radius_mm"] <= 4.
            or noise.get("seed") is not None and (type(noise["seed"]) is not int or noise["seed"] < 0)):
        raise ValueError("随机初始偏移需要正的有界半径、布尔开关和非负整数或空seed；最大半径≤4mm")
    if batch["enabled"] and not noise["enabled"]:
        raise ValueError("批量随机/恢复采集需要启用initial_xy_noise.enabled")
    settings = destination.load_settings(config.path(options["placement_settings_path"]))
    settings.update(speed_percent=options["transit_speed_percent"],
                    coarse_speed_percent=options["transit_speed_percent"],
                    placement_servo_speed_percent=options["placement_servo_speed_percent"],
                    run_timeout_s=options["session_timeout_s"],
                    placement_demo={"enabled": False})
    settings["cycle"] = {"placement_settings_path": options["placement_settings_path"]}
    return settings, options


def noisy_initial_target(center, options):
    """Choose one reproducible, bounded initial XY offset without altering the goal label."""
    noise = options["initial_xy_noise"]
    target = np.array(center, float).copy()
    record = {"enabled": noise["enabled"], "applied_once_per_loading": True,
              "reference_flange_pose_m_rad": target.copy(), "coordinate_frame": "base"}
    if noise["enabled"]:
        seed = noise.get("seed")
        seed = secrets.randbits(64) if seed is None else seed
        rng = np.random.default_rng(seed)
        angle = rng.uniform(0, 2*np.pi)
        radius = np.sqrt(rng.uniform(noise["min_radius_mm"]**2, noise["max_radius_mm"]**2))
        offset = radius*np.array([np.cos(angle), np.sin(angle)])/1000
        target[:2] += offset
        record.update(seed=seed, sampling="uniform_area_annulus", radius_mm=float(radius),
                      requested_offset_xy_m=offset.tolist())
    else:
        record["requested_offset_xy_m"] = [0., 0.]
    record["target_flange_pose_m_rad"] = target.copy()
    return target, record


def preflight(config, settings, options):
    """Check accepted hand-eye and current placement reference without hardware."""
    from .placement_servo import load_reference
    from tube_sorting.common.kinematics.eaik_servo import preflight as ik_preflight
    from tube_sorting.common.recording.insertion_signal_test import SETTINGS as SIGNAL_SETTINGS
    progress_timeout = float(config["arm"]["place_approach_timeout_s"])
    if not np.isfinite(progress_timeout) or progress_timeout <= 0:
        raise ValueError("arm.place_approach_timeout_s必须为正的有限秒数")
    calibration_path = config.path(settings["handeye_path"])
    calibration = json.loads(calibration_path.read_text())
    if calibration.get("accepted") is not True:
        raise ValueError("Accepted hand-eye calibration is required")
    reference = load_reference(config, settings)
    if options.get("obstruction_calibration"):
        from tube_sorting.common.recording.insertion_calibration import load_profile
        load_profile(options["obstruction_calibration"], obstruction_protocol(config, options))
    if reference["camera_signature"] != calibration["camera_signature"]:
        raise ValueError("Placement reference and hand-eye camera signatures differ")
    movej, control, speed = descent_motion(options)
    signal_mode = "stop" if options["batch"]["enabled"] else options.get("signal_test_mode")
    return {"handeye": file_reference(calibration_path), "servo_reference": reference,
            "ik": ik_preflight(vertical_motion=movej["method"]),
            "insertion_descent": {"vertical_movej": movej, "movej_control": control, "speed_percent": speed,
                                  "signal_test_mode": signal_mode,
                                  "signal_settings": SIGNAL_SETTINGS.copy() if signal_mode else None},
            "options": options, "config_fingerprint": config.fingerprint,
            "descent_progress_timeout_s": progress_timeout,
            "camera_serial": str(config["camera"]["serial"]), "hardware_operated": False}


def prepare_target(config, settings, devices, slot, output):
    """Reuse the current empty-gripper placement servo and actual-pose saving."""
    from .observation2_cycle import prepare_destination
    output.mkdir()
    return prepare_destination(config, settings, devices, slot, output)


def load_alignment(config, settings, slot, path):
    """Reuse only a matching, visually aligned flange record; never an insertion label."""
    from tube_sorting.common.kinematics.kinematics import rotation_error_rad
    saved = json.loads(Path(path).read_text())
    if (saved.get("kind") != "visually_aligned_pose" or saved.get("servo_status") != "aligned"
            or saved.get("slot") != slot.upper() or saved.get("box_id") != 2
            or saved.get("command_reference") != "piper_flange"
            or saved.get("position_frame") != "base"
            or saved.get("sdk_tcp_offset_m_rad") != [0.]*6
            or saved.get("config_fingerprint") != config.fingerprint
            or saved.get("joint_order") != [f"joint{i}" for i in range(1, 7)]):
        raise ValueError("复用位姿必须是同配置、同槽位、零SDK偏移的视觉对准记录")
    pose, joints = np.asarray(saved["flange_pose_m_rad"], float), np.asarray(saved["joint_rad"], float)
    width = float(saved["gripper_width_m"])
    limits = np.asarray(config["arm"]["joint_limits_rad"])
    if (pose.shape != (6,) or joints.shape != (6,) or not np.isfinite(np.r_[pose, joints]).all()
            or np.any(joints < limits[:, 0]) or np.any(joints > limits[:, 1])
            or abs(pose[2]-settings["target_flange_z_m"]) > config["arm"]["motion_position_tolerance_m"]
            or rotation_error_rad(pose[3:], np.asarray(settings["target_flange_rpy_rad"]))
            > config["arm"]["motion_orientation_tolerance_rad"]
            or not np.isfinite(width)
            or abs(width-settings["gripper_width_m"])
            > settings["gripper_tolerance_m"]):
        raise ValueError("复用视觉对准记录的姿态、关节或夹爪条件不匹配")
    return saved


def set_phase(devices, emit, name):
    recorder = getattr(devices, "placement_recorder", None)
    if recorder is not None:
        recorder.phase(name, float(devices.snapshot().tcp_pose[2]))
    emit("phase", {"name": name})
    if devices.on_status:
        devices.on_status(phase=name)


def to_high(devices, options, emit):
    """Wait for a stopped arm, then lift at the measured XY without opening."""
    devices.arm.driver.wait_for_tcp_still(stable_duration_s=.3, timeout_s=5.)
    emit("stopped_feedback", json_value(devices.snapshot()))
    set_phase(devices, emit, "vertical_retreat")
    result = collection.move_vertical(devices, options["safe_flange_z_m"], options["lift_speed_percent"])
    devices.arm.driver.wait_for_tcp_still(stable_duration_s=.3, timeout_s=5.)
    emit("retreat_arrived", json_value(devices.snapshot()))
    return result


def to_retry(devices, options, emit):
    """Stop first, then retreat vertically to the suspended adjustment plane."""
    devices.arm.driver.wait_for_tcp_still(stable_duration_s=.3, timeout_s=5.)
    set_phase(devices, emit, "vertical_retry_retreat")
    actual = devices.snapshot()
    z_m = options["xy_adjust_flange_z_m"]
    # Already above the requested plane: hold there rather than descend after
    # an alert. The usual pose verification still bounds the allowable residual.
    if actual.tcp_pose[2] < z_m:
        collection.move_vertical(devices, z_m, options["lift_speed_percent"])
    devices.arm.driver.wait_for_tcp_still(stable_duration_s=.3, timeout_s=5.)
    goal = vertical_pose(actual.tcp_pose)
    goal[2] = z_m
    actual = devices.verify_pose(goal, options["grip_width_m"])
    emit("retry_arrived", json_value(actual))
    print(f"已退回悬空调整位，实测法兰Z={actual.tcp_pose[2]*1000:.3f}mm。", flush=True)
    return actual


def reuse_approach_calibration(devices, options, center, previous, trial, emit):
    """Reuse only this loading's free-motion calibration for a local XY retry."""
    checked_xy(devices, options, center)
    trial["approach_calibration"] = deepcopy(previous["approach_calibration"])
    trial["approach_calibration_path"] = previous.get("approach_calibration_path", str(
        Path(previous["output"]) / "approach_calibration/obstruction_detection.json"))
    trial["calibration_reused_from_attempt"] = previous["index"]
    emit("approach_calibration_reused", {"attempt_index": previous["index"],
                                       "path": trial["approach_calibration_path"]})


def command_gripper(devices, options, width_m, emit):
    """Keep explicit gripper action times alongside arm target hooks."""
    emit("gripper_command_requested", {"width_m": width_m, "force_n": options["gripper_force_n"]})
    devices.arm.move_gripper(width_m, options["gripper_force_n"], tolerance_m=.001)
    emit("gripper_command_returned", json_value(devices.snapshot()))


def to_observation(devices, config, options, emit):
    """Return from the high position while preserving current jaw width."""
    set_phase(devices, emit, "return_observation")
    width = devices.snapshot().gripper_m
    devices.arm.move_joint(config["survey_seed"]["joint_rad"], options["transit_speed_percent"])
    actual = devices.verify_pose(config["survey_seed"]["tcp_pose"], width)
    emit("observation_arrived", json_value(actual))
    return actual


def transfer_high(devices, config, options, center, output):
    """Preflight a direct high MoveJ and the nominal vertical descent."""
    from .observation2_cycle import plan_loaded_transfer
    goal = center.copy()
    goal[2] = options["end_flange_z_m"]
    transport = Transport(devices.arm, config)
    plan = plan_loaded_transfer(transport, devices.snapshot(), goal, options["safe_flange_z_m"])
    atomic_json(output / "loaded_transfer_plan.json", plan)
    transport.execute_prepared(plan["segments"][0], options["transit_speed_percent"])
    return devices.verify_pose(center, options["grip_width_m"])


def to_xy_adjustment(devices, config, options, output, trial, emit):
    """Record the high approach and freeze thresholds before the short trial."""
    devices.arm.driver.wait_for_tcp_still(
        stable_duration_s=1., translation_span_m=.0001, timeout_s=5.)
    before = devices.snapshot()
    high = vertical_pose(before.tcp_pose)
    high[2] = options["safe_flange_z_m"]
    devices.verify_pose(high, options["grip_width_m"])
    z_m = options["xy_adjust_flange_z_m"]
    if z_m != options["safe_flange_z_m"]:
        if options.get("terminal_keyboard", True):
            collection.discard_pending_keys()
            print(f"自动接近校准到法兰Z={z_m*1000:g}mm，无需按Enter；Enter/q仅用于停止。"
                  "该高度管底须悬空。", flush=True)
        else:
            print(f"自动接近校准到法兰Z={z_m*1000:g}mm。该高度管底须悬空。", flush=True)
        set_phase(devices, emit, "approach_xy_adjustment")
        path = output / "approach_calibration"
        path.mkdir()
        calibration = {"actual_gripper_width_m": before.gripper_m,
                       "purpose": "same_attempt_250_to_manual_plane_calibration", "calibration_only": True}
        trial["approach_calibration"] = calibration
        movej, control, speed = descent_motion(options)
        args = SimpleNamespace(record_mode="descent", target_z_m=z_m,
            baseline_seconds=options["baseline_seconds"], rate_hz=options["telemetry_hz"],
            descent_speed_percent=speed,
            obstruction_monitor_config=options["obstruction_monitor"],
            auto_stop_at_goal=True, stop_on_obstruction=not options["batch"]["enabled"], obstruction=None,
            freeze_calibration_at_goal=True, simple_keyboard=True,
            descent_progress_timeout_s=config["arm"]["place_approach_timeout_s"])
        args.vertical_movej_config = movej
        args.terminal_keyboard = options.get("terminal_keyboard", True)
        args.vertical_movej_control = control
        args.obstruction_protocol = obstruction_protocol(config, options)
        recorder = getattr(devices, "placement_recorder", None)
        if recorder is not None:
            args.on_phase = recorder.phase
            args.on_hold = lambda held: recorder.target("joint_endpoint", held["joint_rad"])
        try:
            calibration["samples"] = run_experiment(devices.arm, devices.guard, config, args,
                                                    before.tcp_pose, path, motor_sample, calibration)
        finally:
            atomic_json(path / "metadata.json", calibration)
        detection = calibration.get("obstruction_detection", {})
        thresholds = detection.get("thresholds_nm", {})
        reason = calibration.get("record_end_reason")
        if reason == "operator_stop":
            raise ExecutionCancelled("接近校准被人工停止，保持当前位置；尚未开始试插采集")
        if reason == "descent_no_progress":
            raise RuntimeError("接近校准触发3秒无有效Z进展，已停止保持；详见approach_calibration记录")
        if (calibration.get("record_end_reason") != "goal_reached"
                or detection.get("first_alert") is not None
                or detection.get("j3_moving_reference_nm") is None
                or not np.isfinite(detection["j3_moving_reference_nm"])
                or any(thresholds.get(name) is None or not np.isfinite(thresholds[name]) or thresholds[name] <= 0
                       for name in ("window", "fast_slow"))):
            raise RuntimeError("接近220mm时未完成有效无接触校准或已停止，禁止微调和试插")
        trial["approach_calibration_path"] = str(path / "obstruction_detection.json")
        devices.arm.driver.wait_for_tcp_still(stable_duration_s=.3, timeout_s=5.)
    actual = devices.snapshot()
    emit("xy_adjustment_arrived", json_value(actual))
    return actual


def next_key(check):
    """Read exactly one raw key, restoring canonical mode before line prompts."""
    with collection.keyboard_mode() as fd:
        while True:
            check()
            key = collection.read_key(fd)
            if key is not None:
                return key


def checked_xy(devices, options, center):
    """Verify attitude and grip against fresh feedback and bound the actual XY."""
    actual = devices.snapshot()
    guard = vertical_pose(center)
    guard[:3] = actual.tcp_pose[:3]
    actual = devices.verify_pose(guard, options["grip_width_m"])
    if np.linalg.norm(actual.tcp_pose[:2]-center[:2]) > collection.CROSS_XY_ENVELOPE_M:
        raise RuntimeError("实际XY超出微调中心30mm范围")
    return actual


def accept_current_xy(devices, options, center, output, emit, *, automatic=False, previous_goal=None,
                      automatic_basis="automatic_noisy_initial_xy", offset_band=None):
    """Save measured XY without issuing another positioning command."""
    checked_xy(devices, options, center)
    devices.arm.driver.wait_for_tcp_still(stable_duration_s=.3, timeout_s=5.)
    actual = checked_xy(devices, options, center)
    if offset_band is not None and not collection.inside_xy_offset_band(actual.tcp_pose, offset_band):
        raise RuntimeError("随机偏移试插前复核越出实测半径范围，保持当前位置并结束采集")
    accepted = vertical_pose(center)
    accepted[:3] = actual.tcp_pose[:3]
    atomic_json(output / "accepted_xy.json", {
        "basis": automatic_basis if automatic else "operator_accepted_actual_xy",
        "target_flange_pose_m_rad": accepted, "actual_feedback": actual,
        "approach_reference_flange_pose_m_rad": center,
        "previous_trial_goal": previous_goal, "command_sent": False})
    print(f"已接受当前实际XY(mm)={np.round(actual.tcp_pose[:2]*1000, 4).tolist()}，直接下降试插。", flush=True)
    emit("trial_xy_accepted", {"actual_feedback": actual, "automatic": automatic})
    return actual


def manual_xy_once(devices, options, center, delta_xy_m, output, emit):
    """Send one bounded jog; measured displacement is the result, not a retry target."""
    before = checked_xy(devices, options, center)
    delta_xy_m = np.asarray(delta_xy_m, float)
    if delta_xy_m.shape != (2,) or not np.isfinite(delta_xy_m).all():
        raise ValueError("手动XY位移必须包含两个有限数值")
    # Keep the taught attitude and use the measured height for a lateral jog.
    command = vertical_pose(center)
    command[:3] = before.tcp_pose[:3]
    command[:2] += delta_xy_m
    distance = float(np.linalg.norm(delta_xy_m))
    maximum = min(options["xy_max_step_mm"]/1000, collection.CROSS_XY_MAX_STEP_M)
    if not 0 < distance <= maximum+1e-12:
        raise ValueError("手动XY单次指令须为正位移且不超过1mm上限")
    if np.linalg.norm(command[:2]-center[:2]) > collection.CROSS_XY_ENVELOPE_M:
        raise RuntimeError("手动XY目标超出中心30mm范围，未发送命令")
    started = time.monotonic()
    timeout = devices.config["arm"]["motion_timeout_s"]
    result = {"kind": "manual_xy_single_step", "status": "running", "motion": "movej",
              "before": before, "requested_delta_xy_m": delta_xy_m,
              "command_flange_pose_m_rad": command, "command_sent": False,
              "response_timeout_s": collection.CROSS_XY_RESPONSE_WAIT_S,
              "stable_duration_s": collection.CROSS_XY_STABLE_S,
              "nominal_xy_tolerance_m": collection.CROSS_XY_TOLERANCE_M,
              "nominal_xy_tolerance_enforced": False, "automatic_corrections": 0}

    def checked():
        return checked_xy(devices, options, center)

    def before_send():
        checked()
        if timeout-(time.monotonic()-started) <= collection.CROSS_XY_RESPONSE_WAIT_S+collection.CROSS_XY_STABLE_S:
            raise RuntimeError("手动XY预算不足响应与稳定检查，未发送命令")

    def wait_still(response=False):
        remaining = timeout-(time.monotonic()-started)
        if remaining <= collection.CROSS_XY_STABLE_S:
            raise RuntimeError("手动XY稳定检查超时，禁止继续")
        gate = {"response_before_tcp": before.tcp_pose,
                "response_minimum_m": collection.CROSS_XY_RESPONSE_M,
                "response_timeout_s": collection.CROSS_XY_RESPONSE_WAIT_S} if response else {}
        devices.arm.driver.wait_for_tcp_still(
            stable_duration_s=collection.CROSS_XY_STABLE_S,
            translation_span_m=collection.CROSS_XY_TOLERANCE_M,
            timeout_s=min(5., remaining), **gate)
        return checked()

    try:
        result["ik_motion"] = collection.send_cross_xy(
            devices, command, options["xy_speed_percent"], preserve_current_plane=False,
            before_send=before_send)
        result["command_sent"] = True
        actual = wait_still(response=True)
        responded = np.linalg.norm(actual.tcp_pose[:2]-before.tcp_pose[:2]) >= collection.CROSS_XY_RESPONSE_M
        result.update(response_detected=bool(responded), after_command=actual)
        if not responded:
            # Replace an ignored/pending endpoint before accepting another key.
            checked()
            held = devices.hold()
            result["no_response_hold"] = held
            if not held or not held.get("requested"):
                raise RuntimeError("手动XY无响应且未确认停止保持，禁止继续")
            recorder = getattr(devices, "placement_recorder", None)
            if recorder is not None:
                recorder.target("joint_endpoint", held["joint_rad"])
            emit("manual_xy_no_response_hold", held)
            actual = wait_still()
        error = float(np.linalg.norm(actual.tcp_pose[:2]-command[:2]))
        result.update(status="completed", outcome="moved" if responded else "no_response_held",
                      actual=actual, actual_delta_xy_m=actual.tcp_pose[:2]-before.tcp_pose[:2],
                      nominal_xy_error_m=error, nominal_target_reached=error <= collection.CROSS_XY_TOLERANCE_M,
                      stopped_verified=True)
        return actual, result
    except BaseException as error:
        result.update(status="interrupted" if interrupted(error) else "failed",
                      error=f"{type(error).__name__}: {error}")
        raise
    finally:
        result["elapsed_s"] = time.monotonic()-started
        atomic_json(output, result)


def jog_high(devices, options, center, output, emit, step_mm, *, start_goal=None, read_key=None):
    """Record optional command diagnostics; learn final XY offsets, not key sequences."""
    # The visual reference is an approach seed, not an operator-selected trial
    # target. Start from measured XY; Enter must not chase approach residuals.
    current = devices.snapshot().tcp_pose
    events = []
    read_key = next_key if read_key is None else read_key
    input_location = "在终端" if options.get("terminal_keyboard", True) else "在抓放GUI窗口"
    print(f"XY微调（管底须悬空）：{input_location}按 W/S=X+/−，A/D=Y+/−；一次按键只移动一次，停稳后再按键；"
          "+/-步长；Enter接受当前实际XY并试插；Q保持结束。", flush=True)
    print(f"步长={step_mm:g}mm，实测Z={current[2]*1000:.3f}mm；"
          f"反馈XY(mm)={np.round(current[:2]*1000, 4).tolist()}", flush=True)

    def save():
        atomic_json(output / "xy_steps.json", {"events": events, "step_mm": step_mm})

    def checked():
        return checked_xy(devices, options, center)

    while True:
        checked()
        key = read_key(checked)
        if key in ("q", "\x1b"):
            emit("operator_cancelled_at_xy_adjustment")
            return None, step_mm
        if key in ("\n", "\r"):
            actual = accept_current_xy(devices, options, center, output, emit, previous_goal=start_goal)
            return actual, step_mm
        changed = min(options["xy_max_step_mm"], collection.changed_step_mm(step_mm, key))
        if changed != step_mm:
            step_mm = changed
            emit("step_changed", {"step_mm": step_mm})
            print(f"步长={step_mm:g}mm", flush=True)
            continue
        direction = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1)}.get(key)
        if direction is None:
            continue
        before = devices.snapshot()
        delta_xy_m = np.zeros(2)
        delta_xy_m[direction[0]] = direction[1]*step_mm/1000
        wanted = vertical_pose(center)
        wanted[:3] = before.tcp_pose[:3]
        wanted[:2] += delta_xy_m
        event = {"index": len(events)+1, "key": key,
                 "step_mm": step_mm, "before": before, "requested_delta_xy_m": delta_xy_m,
                 "target_flange_pose_m_rad": wanted,
                 "host_monotonic_s": time.monotonic(), "host_unix_s": time.time()}
        events.append(event)
        save()
        emit("manual_xy_requested", event)
        try:
            actual, movement = manual_xy_once(
                devices, options, center, delta_xy_m, output / f"xy_position_{len(events):03d}.json", emit)
        finally:
            if options.get("terminal_keyboard", True):
                collection.discard_pending_keys()
        event.update(actual=actual, actual_delta_xy_m=actual.tcp_pose[:2]-before.tcp_pose[:2],
                     completed_monotonic_s=time.monotonic(), stopped_verified=True,
                     arrival_verified=movement["nominal_target_reached"],
                     nominal_xy_error_m=movement["nominal_xy_error_m"], outcome=movement["outcome"])
        save()
        emit("manual_xy_completed", event)
        print(f"XY单步：请求ΔXY(mm)={np.round((wanted[:2]-before.tcp_pose[:2])*1000, 3).tolist()}，"
              f"实测ΔXY(mm)={np.round(event['actual_delta_xy_m']*1000, 3).tolist()}，"
              f"目标残差={movement['nominal_xy_error_m']*1000:.3f}mm（仅提示）。", flush=True)
        if movement["outcome"] == "no_response_held":
            print("本次未检测到有效响应，已停止保持；可用+调整步长后再试，最大1mm。", flush=True)
        print(f"当前实际XY(mm)={np.round(actual.tcp_pose[:2]*1000, 3).tolist()}；"
              "已停稳，WASD继续微调，Enter接受当前XY并试插，Q结束。", flush=True)


def ask_result(devices, emit):
    """Only confirm seating, retry, or quit; retry is not a physical-failure label."""
    pose, width = devices.snapshot().tcp_pose, devices.snapshot().gripper_m
    while True:
        answer = collection.read_line(
            "已到200mm：Enter=确认落座并松爪返回；r+Enter=退回220mm重试；q+Enter=保持结束：",
            lambda: devices.verify_pose(pose, width))
        if answer in ("", "r", "q"):
            answer = "s" if answer == "" else answer
            break
    result = {"s": "success", "r": "retry", "q": "unlabeled"}[answer]
    emit("operator_result", {"result": result, "release_authorized": answer == "s"})
    return answer, result


def descend(devices, config, options, actual, output, report, *, stop_on_obstruction=True):
    calibration = report["approach_calibration"]["obstruction_detection"]
    reference = calibration.get("j3_moving_reference_nm")
    if reference is None or not np.isfinite(reference):
        raise RuntimeError("缺少本次装管的无接触运动力矩参考，禁止试插")
    batch = options["batch"]["enabled"]
    movej, control, speed = descent_motion(options)
    args = SimpleNamespace(record_mode="descent", target_z_m=options["end_flange_z_m"],
                           baseline_seconds=options["baseline_seconds"], rate_hz=options["telemetry_hz"],
                           descent_speed_percent=speed,
                           obstruction_monitor_config=options["obstruction_monitor"],
                           auto_stop_at_goal=True, stop_on_obstruction=stop_on_obstruction and not batch, obstruction=None,
                           j3_moving_reference_nm=reference, simple_keyboard=True,
                           descent_progress_timeout_s=config["arm"]["place_approach_timeout_s"],
                           frozen_obstruction_thresholds=calibration["thresholds_nm"],
                           obstruction_calibration_source=file_reference(Path(report.get("approach_calibration_path",
                               output / "approach_calibration/obstruction_detection.json"))))
    if devices.placement_recorder is not None:
        recorder = devices.placement_recorder
        args.on_phase = recorder.phase
        if getattr(recorder, "group_metadata", None) is not None:
            args.on_event = lambda row: recorder.event("descent_event", {"attempt_index": report["index"], **row})
        args.on_hold = lambda held: recorder.target("joint_endpoint", held["joint_rad"])
    report["actual_gripper_width_m"] = actual.gripper_m
    args.signal_test_mode = "stop" if batch else options.get("signal_test_mode")
    args.terminal_keyboard = options.get("terminal_keyboard", True)
    args.vertical_movej_config = movej
    args.vertical_movej_control = control
    args.obstruction_protocol = obstruction_protocol(config, options)
    if options.get("obstruction_calibration"):
        from tube_sorting.common.recording.insertion_calibration import load_profile
        args.frozen_obstruction_thresholds = load_profile(
            options["obstruction_calibration"], args.obstruction_protocol)
        args.obstruction_calibration_source = file_reference(Path(options["obstruction_calibration"]))
    report["samples"] = run_experiment(devices.arm, devices.guard, config, args,
                                       actual.tcp_pose, output, motor_sample, report)


@contextmanager
def evidence(config, settings, options, devices, path, slot):
    """Use the group recorder when active or open a standalone segment."""
    previous = getattr(devices, "placement_recorder", None)
    if previous is not None:
        yield previous
        return
    with PlacementRecorder(config, devices, path, window="insertion_teaching", source_slot=None,
                           target_slot=slot, hz=options["telemetry_hz"], run_settings=settings,
                           keyframe_phases=("manual_loading", "reference_confirmation")) as recorder:
        devices.placement_recorder = recorder
        try:
            yield recorder
        finally:
            devices.placement_recorder = None


def collect(config, settings, options, devices, slot, output, report, emit, *, aligned_record=None):
    """One loading session; retain failed tries and human corrections until success."""
    with evidence(config, settings, options, devices, output / "preparation_recording", slot):
        set_phase(devices, emit, "empty_gripper_alignment")
        if aligned_record is None:
            saved = prepare_target(config, settings, devices, slot, output / "preparation")
            to_high(devices, options, emit)
        else:
            saved = aligned_record
            atomic_json(output / "preparation/aligned_pose.json", saved)
            emit("visual_alignment_reused", report["reused_alignment"])
        report["aligned_pose"] = file_reference(output / "preparation/aligned_pose.json")
        center = vertical_pose(saved["flange_pose_m_rad"])
        center[2] = options["safe_flange_z_m"]
        atomic_json(output / "center_reference.json", {"center_flange_pose_m_rad": center,
                    "alignment_record": report["aligned_pose"], "alignment_joint_rad": saved["joint_rad"]})
        loading = to_observation(devices, config, options, emit)
        set_phase(devices, emit, "manual_loading")
        command_gripper(devices, options, options["loading_width_m"], emit)
        while True:
            next_action = "闭爪并自动前往目标开始参考试插" if options["batch"]["enabled"] else "闭爪并前往目标"
            answer = collection.read_line(f"观察位已张爪。装入试管并将手移开，Enter{next_action}；q+Enter结束：",
                lambda: devices.verify_pose(loading.tcp_pose, options["loading_width_m"]))
            if answer in ("", "q"):
                break
        if answer:
            report.update(status="interrupted", end_reason="cancelled_before_loading")
            return
        command_gripper(devices, options, options["grip_width_m"], emit)
        emit("loaded", json_value(devices.verify_pose(loading.tcp_pose, options["grip_width_m"])))
        set_phase(devices, emit, "loaded_transfer_high")
        if options["batch"]["enabled"] or options.get("torque_collection"):
            transfer_high(devices, config, options, center, output)
        else:
            initialize_single_noise(devices, config, options, center, output, report, emit)

    if options.get("torque_collection"):
        from .insertion_torque_collection import collect_torque
        collect_torque(config, settings, options, devices, slot, output, report, emit, center)
        return
    if options["batch"]["enabled"]:
        from .insertion_batch import collect_batch
        collect_batch(config, settings, options, devices, slot, output, report, emit, center)
        return

    collect_single(config, settings, options, devices, slot, output, report, emit, center)


def initialize_single_noise(devices, config, options, center, output, report, emit):
    """Transport above the nominal XY; defer optional noise to the 220mm plane."""
    _, noise = noisy_initial_target(center, options)
    arrived = transfer_high(devices, config, options, center, output)
    noise.update(transport_feedback=json_value(arrived), applied_at_flange_z_m=options["xy_adjust_flange_z_m"])
    report["initial_xy_noise"] = json_value(noise)
    atomic_json(output / "initial_xy_noise.json", noise)
    emit("initial_xy_noise_planned", noise)
    if noise["enabled"]:
        print(f"首次偏移计划XY(mm)={np.round(np.array(noise['requested_offset_xy_m'])*1000, 3).tolist()}；"
              "到220mm后再执行XY偏移并试插。", flush=True)


def collect_single(config, settings, options, devices, slot, output, report, emit, center):
    """Collect a single noisy trial followed by operator corrections until release."""
    step_mm, previous, last_goal = options["xy_step_mm"], None, center.copy()
    while True:
        directory = output / "attempts" / f"attempt_{len(report['attempts'])+1:03d}"
        directory.mkdir(parents=True, exist_ok=False)
        trial = {"status": "running", "index": len(report["attempts"])+1, "output": str(directory),
                 "previous_attempt": previous, "predecessor_attempt_index": previous,
                 "started_monotonic_s": time.monotonic(), "operator_result": "unlabeled", "physical_success": None,
                 "training_objective": "xy_offset_regression", "coordinate_frame": "base", "action_unit": "metres"}
        report["attempts"].append(trial)
        print(f"开始第{trial['index']}次调整与试插；原始试错数据全部保留。", flush=True)
        emit("attempt_started", {"index": trial["index"]})
        atomic_json(output / "session.json", report)
        try:
            with evidence(config, settings, options, devices, directory / "recording", slot):
                if previous is None:
                    to_xy_adjustment(devices, config, options, directory, trial, emit)
                else:
                    reuse_approach_calibration(devices, options, center, report["attempts"][-2], trial, emit)
                automatic = trial["index"] == 1 and options["initial_xy_noise"]["enabled"]
                if report.get("group_id"):
                    trial["group_id"] = report["group_id"]
                trial["automatic_initial_trial"] = automatic
                trial["trial_origin"] = ("induced_offset" if options["initial_xy_noise"]["enabled"] else
                                         "natural_miss" if previous is not None else "routine")
                set_phase(devices, emit, "initial_noisy_xy" if automatic else "manual_xy")
                if automatic:
                    from .insertion_batch import move_adjustment_xy
                    noise = report["initial_xy_noise"]
                    switched = move_adjustment_xy(devices, config, options, center,
                        np.asarray(noise["target_flange_pose_m_rad"]), directory, random_offset=True)
                    noise.update(actual_adjustment_feedback=json_value(switched),
                        actual_offset_xy_m=(switched.tcp_pose[:2]-center[:2]).tolist())
                    atomic_json(output / "initial_xy_noise.json", noise)
                    emit("initial_xy_noise_applied", noise)
                    actual = accept_current_xy(devices, options, center, directory, emit, automatic=True)
                else:
                    actual, step_mm = jog_high(devices, options, center, directory, emit, step_mm, start_goal=last_goal)
                if actual is None:
                    trial.update(status="interrupted", end_reason="cancelled_at_xy_adjustment")
                    report.update(status="interrupted", end_reason="cancelled_at_xy_adjustment")
                    return
                trial["accepted_xy_feedback"] = json_value(actual)
                trial.update(start_feedback=json_value(actual),
                             offset_xy_mm=((actual.tcp_pose[:2]-center[:2])*1000).tolist())
                last_goal = actual.tcp_pose.copy()
                set_phase(devices, emit, "baseline_and_monitored_descent")
                descend(devices, config, options, actual, directory, trial)
                reason = trial.get("record_end_reason")
                if reason == "obstruction_detected":
                    if not trial.get("automatic_stop_hold", {}).get("requested"):
                        raise RuntimeError("未确认停止保持，禁止抬升及继续示教")
                    to_retry(devices, options, emit)
                elif reason == "goal_reached":
                    if trial.get("obstruction_detection", {}).get("result") != "no_trigger":
                        raise RuntimeError("检测不可用，禁止松爪和自动继续")
                    goal = actual.tcp_pose.copy()
                    goal[2] = options["end_flange_z_m"]
                    devices.verify_pose(goal, options["grip_width_m"])
                else:
                    trial.update(status="interrupted" if reason == "operator_stop" else "failed",
                                 end_reason=reason or "unknown_descent_end")
                    report.update(status=trial["status"], end_reason=trial["end_reason"])
                    return
                set_phase(devices, emit, "operator_result_confirmation")
                if reason == "obstruction_detected":
                    # A detector alert requests a retreat; it does not annotate
                    # physical failure and needs no extra operator classification.
                    answer, result = "r", "not_requested"
                    print("检测已触发；直接调整XY，Enter再次插入，Q结束。", flush=True)
                else:
                    answer, result = ask_result(devices, emit)
                trial.update(operator_result=result, physical_success=True if answer == "s" else None)
                if answer == "q":
                    trial.update(status="interrupted", end_reason="operator_end")
                    report.update(status="interrupted", end_reason="operator_end")
                    return
                if answer == "s":
                    success = devices.verify_pose(goal, options["grip_width_m"])
                    atomic_json(output / "successful_pose.json", {"actual_feedback": success,
                        "attempt_index": trial["index"], "basis": "operator_confirmed_seated_before_release"})
                    set_phase(devices, emit, "release")
                    command_gripper(devices, options, options["release_width_m"], emit)
                    devices.verify_pose(goal, options["release_width_m"])
                    emit("release_verified", json_value(devices.snapshot()))
                    to_high(devices, options, emit)
                    to_observation(devices, config, options, emit)
                    report.update(status="completed", end_reason="released_and_returned_to_observation",
                                  successful_attempt=trial["index"], physical_success=True)
                elif reason == "goal_reached":
                    # Human-observed blockage/missed alert or uncertain outcome:
                    # keep the tube and retire vertically before any lateral input.
                    to_retry(devices, options, emit)
                trial.update(status="completed", end_reason="success" if answer == "s" else "retry_at_220")
        except BaseException as error:
            trial.update(status="interrupted" if interrupted(error) else "failed",
                         error=f"{type(error).__name__}: {error}")
            raise
        finally:
            trial["ended_monotonic_s"] = time.monotonic()
            atomic_json(directory / "metadata.json", trial)
            labels = {"physical_success": trial["physical_success"],
                        "operator_result": trial["operator_result"],
                        "training_objective": "xy_offset_regression",
                        "derived_labels": "training/samples.jsonl",
                        "note": "Retry/alert does not prove physical failure; offset targets require a confirmed goal"}
            atomic_json(directory / "labels.json", labels)
            if (directory / "recording/labels.json").exists():
                atomic_json(directory / "recording/labels.json", labels)
            atomic_json(output / "session.json", report)
        if report["status"] == "completed":
            return
        previous = trial["index"]


def run(config, settings, options, slot, output, *, tube_note="", devices_factory=None, aligned_pose=None):
    """Own one camera/CAN pair; preserve evidence and hold on every abnormal exit."""
    slot = slot.upper()
    slot_indices(slot)
    checked = preflight(config, settings, options)
    reused = load_alignment(config, settings, slot, aligned_pose) if aligned_pose is not None else None
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 3 if options["batch"]["enabled"] else 2, "program": "insertion_teaching",
              "collection_mode": "batch_noise_recovery" if options["batch"]["enabled"] else "single_recovery",
              "training_objective": "xy_offset_regression", "slot": slot,
              "status": "running", "output": str(output), "options": options, "tube_note": tube_note,
              "attempts": [], "preflight": checked, "hardware_operated": False,
              "physical_success": None, "created_at_utc": datetime.now(timezone.utc).isoformat()}
    if options.get("torque_collection"):
        report.update(program="insertion_torque_collection", collection_mode="torque_diagnostic",
                      training_objective=None)
        if options.get("signal_test_mode"):
            report.update(program="insertion_signal_test", collection_mode="insertion_signal_test")
    if aligned_pose is not None:
        report["reused_alignment"] = file_reference(aligned_pose)
    devices = None
    with (output / "events.jsonl").open("x", encoding="utf-8") as stream:
        def emit(kind, detail=None):
            stream.write(dumps({"host_monotonic_s": time.monotonic(), "host_unix_s": time.time(),
                                "kind": kind, "attempt_index": len(report["attempts"]) or None,
                                "detail": detail})+"\n")
            stream.flush()
            recorder = getattr(devices, "placement_recorder", None)
            if recorder is not None and getattr(recorder, "group_metadata", None) is not None:
                recorder.event(kind, {"attempt_index": len(report["attempts"]) or None, "detail": detail})

        try:
            if devices_factory is None:
                from tube_sorting.common.hardware.insertion_teaching import InsertionDevices
                devices_factory = InsertionDevices
            devices = devices_factory(config, settings)
            report["hardware_operated"] = True
            calibration = json.loads(config.path(settings["handeye_path"]).read_text())
            devices.open(calibration)
            with devices.monitor(), ExitStack() as capture:
                if not options.get("torque_collection"):
                    from tube_sorting.common.recording.insertion_capture import record_group
                    recorder = capture.enter_context(record_group(
                        config, settings, devices, output / "raw_capture", calibration,
                        source_slot=None, target_slot=slot, hz=options["telemetry_hz"],
                        origin="induced_offset" if options["initial_xy_noise"]["enabled"] else "routine"))
                    if recorder is not None:
                        report.update(raw_recording="raw_capture", group_id=recorder.manifest["group_id"],
                                      session_id=recorder.manifest["session_id"])
                from tube_sorting.common.hardware.feedback_diagnostics import capture
                atomic_json(output / "feedback_start.json", capture(devices))
                reuse_options = {"aligned_record": reused} if reused is not None else {}
                collect(config, settings, options, devices, slot, output, report, emit, **reuse_options)
        except BaseException as error:
            report.update(status="interrupted" if interrupted(error) else "failed",
                          error=f"{type(error).__name__}: {error}")
            if devices is not None:
                try:
                    from tube_sorting.common.hardware.feedback_diagnostics import capture
                    report["feedback_diagnostics"] = (
                        getattr(getattr(devices, "guard", None), "failure_diagnostics", None)
                        or capture(devices))
                    atomic_json(output / "feedback_diagnostics.json", report["feedback_diagnostics"])
                except Exception as diagnostic_error:
                    report["feedback_diagnostic_error"] = str(diagnostic_error)
                try:
                    report["failure_hold"] = devices.hold()
                except Exception as hold_error:
                    report["hold_error"] = str(hold_error)
        finally:
            if devices is not None:
                try:
                    report["cleanup"] = devices.close()
                except Exception as error:
                    report["cleanup"] = [{"error": str(error)}]
                if report["cleanup"]:
                    report.update(status="failed", cleanup_failed=True)
            report["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
            atomic_json(output / "session.json", report)
    # Export only after all RGB and telemetry writers and devices are closed.
    # Partial/unsuccessful sessions remain useful, with null regression targets.
    diagnostic = bool(options.get("torque_collection"))
    export_key, export_dir = ("slot_image_export", "slot_images") if diagnostic else ("dataset_export", "training")
    try:
        from tube_sorting.common.recording.insertion_dataset import export_session
        report[export_key] = export_session(output, output / export_dir)
    except Exception as error:
        report[export_key] = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    atomic_json(output / "session.json", report)
    return report
