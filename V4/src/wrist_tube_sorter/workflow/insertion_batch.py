"""Repeated noisy/reference insertion pairs with one loading and explicit review."""

from copy import deepcopy
from pathlib import Path
import secrets
import time

import numpy as np

from ..recording.storage import atomic_json, json_value
from ..transport.kinematics import vertical_pose
from . import insertion_teaching as flow


def save_progress(output, report, trial=None):
    """Persist partial progress even if an operator or a device stops the batch."""
    if trial is not None:
        folder = Path(trial["output"])
        atomic_json(folder / "metadata.json", trial)
        labels = {key: trial.get(key) for key in ("physical_success", "operator_result", "trial_role", "round_index")}
        labels.update(training_objective="xy_offset_regression", derived_labels="training/samples.jsonl",
                      note="Automatic alarms and reference arrivals remain unconfirmed until human review")
        atomic_json(folder / "labels.json", labels)
        if (folder / "recording/labels.json").exists():
            atomic_json(folder / "recording/labels.json", labels)
    atomic_json(output / "batch_plan.json", report["batch"])
    atomic_json(output / "session.json", report)


def move_adjustment_xy(devices, config, options, center, target, output):
    """Move in the suspended 220mm plane with strict feedback acceptance."""
    flow.checked_xy(devices, options, center)
    goal = vertical_pose(target)
    goal[2] = options["xy_adjust_flange_z_m"]
    actual = flow.collection.reach_cross_xy(
        devices, goal, center, output / "xy_positioning.json", options["xy_speed_percent"],
        options["grip_width_m"], fixed_z_m=options["xy_adjust_flange_z_m"])
    atomic_json(output / "xy_arrival.json", {"actual_feedback": actual,
                "actual_minus_target_xy_m": actual.tcp_pose[:2]-goal[:2]})
    return actual


def ask_reference(devices, *, final=False):
    """Confirm this endpoint while it is visible, stating the exact next action."""
    actual = devices.snapshot()
    next_action = "松爪并返回观察位" if final else "保持夹持，继续下一轮"
    while True:
        answer = flow.collection.read_line(
            f"试插到终点，反馈Z={actual.tcp_pose[2]*1000:.3f}mm。Enter=确认落座，{next_action}；"
            "r+Enter=退回220mm重试；q+Enter=保持结束：",
            lambda: devices.verify_pose(actual.tcp_pose, actual.gripper_m))
        if answer in ("", "r", "q"):
            return "s" if answer == "" else answer


def confirm_pose(output, trial, source):
    """Promote only a human-confirmed recorded endpoint to a reference label."""
    path = f"references/attempt_{trial['index']:03d}.json"
    atomic_json(output / path, {"attempt_index": trial["index"],
                "basis": "operator_confirmed_seated_before_release",
                "confirmation_source": source, "actual_feedback": trial["endpoint_feedback"]})
    trial.update(operator_result="success", physical_success=True, reference_pose_path=path,
                 confirmation_source=source)
    return path


def trial_once(config, settings, options, devices, slot, output, report, emit, center,
               role, attempt_indices, step_mm, *, target=None, round_index=None,
               hold_endpoint=False, reuse_calibration=None):
    """Record one approach, optional correction, trial and vertical exit together."""
    index = len(report["attempts"])+1
    folder = output / "attempts" / f"attempt_{index:03d}"
    folder.mkdir(parents=True, exist_ok=False)
    trial = {"index": index, "output": str(folder), "status": "running", "trial_role": role,
             "round_index": round_index, "operator_result": "unlabeled", "physical_success": None,
             "training_objective": "xy_offset_regression", "coordinate_frame": "base", "action_unit": "metres"}
    report["attempts"].append(trial)
    attempt_indices.append(index)
    save_progress(output, report, trial)
    emit("attempt_started", {"index": index, "trial_role": role, "round_index": round_index})
    manual = role.endswith("_manual")
    role_text = {"baseline": "验证参考位置", "baseline_manual": "手调参考位置",
                 "noise": "随机偏移试插", "recovery": "回参考位置试插", "recovery_manual": "手调恢复位置"}[role]
    print(f"第{index}次试插：{role_text}，轮次={round_index or '首次验证'}", flush=True)
    try:
        with flow.evidence(config, settings, options, devices, folder / "recording", slot):
            if reuse_calibration is None:
                flow.to_xy_adjustment(devices, config, options, folder, trial, emit)
            else:
                flow.reuse_approach_calibration(devices, options, center, reuse_calibration, trial, emit)
            if target is not None:
                flow.set_phase(devices, emit, "batch_xy_switch_220")
                arrived = move_adjustment_xy(devices, config, options, center, target, folder)
                trial["xy_switch_feedback"] = json_value(arrived)
            phase = "manual_xy" if manual else "automatic_batch_noisy_xy" if role == "noise" else "automatic_reference_xy"
            flow.set_phase(devices, emit, phase)
            if manual:
                actual, step_mm = flow.jog_high(devices, options, center, folder, emit, step_mm)
            else:
                actual = flow.accept_current_xy(devices, options, center, folder, emit,
                                                automatic=True, automatic_basis=phase)
            if actual is None:
                trial.update(status="interrupted", end_reason="cancelled_at_xy_adjustment")
                report.update(status="interrupted", end_reason=trial["end_reason"])
                return "quit", trial, step_mm
            trial.update(accepted_xy_feedback=json_value(actual), start_feedback=json_value(actual),
                         offset_xy_mm=((actual.tcp_pose[:2]-center[:2])*1000).tolist())
            flow.set_phase(devices, emit, "baseline_and_monitored_descent")
            flow.descend(devices, config, options, actual, folder, trial)
            reason = trial.get("record_end_reason")
            if reason == "obstruction_detected":
                if not trial.get("automatic_stop_hold", {}).get("requested"):
                    raise RuntimeError("未确认停止保持，禁止批量抬升或切换XY")
                flow.to_retry(devices, options, emit)
                trial.update(status="completed", end_reason="detector_requested_retreat", operator_result="not_requested")
                return "blocked", trial, step_mm
            if reason != "goal_reached":
                trial.update(status="interrupted" if reason == "operator_stop" else "failed", end_reason=reason)
                report.update(status=trial["status"], end_reason=reason)
                return "stopped", trial, step_mm
            if trial.get("obstruction_detection", {}).get("result") != "no_trigger":
                raise RuntimeError("检测不可用，禁止批量继续或松爪")
            goal = actual.tcp_pose.copy()
            goal[2] = options["end_flange_z_m"]
            endpoint = devices.verify_pose(goal, options["grip_width_m"])
            trial["endpoint_feedback"] = json_value(endpoint)
            state = "candidate"
            if role != "noise":
                flow.set_phase(devices, emit, "reference_confirmation")
                answer = ask_reference(devices, final=hold_endpoint)
                if answer == "q":
                    trial.update(status="interrupted", end_reason="operator_end")
                    report.update(status="interrupted", end_reason="operator_end")
                    return "quit", trial, step_mm
                if answer == "s":
                    path = confirm_pose(output, trial, "operator_endpoint_confirmation")
                    if round_index is None:
                        report["batch"]["baseline_reference_pose_path"] = path
                    else:
                        report["batch"]["rounds"][-1].update(
                            reference_attempt_index=index, reference_pose_path=path, status="confirmed")
                    # Preserve the human-confirmed pair even if a subsequent
                    # retreat or return fails; movement is not part of its label.
                    save_progress(output, report, trial)
                    state = "confirmed"
                else:
                    trial["operator_result"] = "retry"
                    state = "retry"
            else:
                trial["operator_result"] = "automatic_endpoint_unconfirmed"
            if state == "retry":
                flow.to_retry(devices, options, emit)
            elif not hold_endpoint:
                flow.to_retry(devices, options, emit)
            trial.update(status="completed", end_reason=state)
            return state, trial, step_mm
    except BaseException as error:
        trial.update(status="interrupted" if flow.interrupted(error) else "failed",
                     error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_progress(output, report, trial)


def collect_batch(config, settings, options, devices, slot, output, report, emit, center):
    """Verify one baseline and each recovery in place; release after the last."""
    report["collection_mode"] = "batch_noise_recovery"
    batch = {"rounds_requested": options["batch"]["rounds"], "baseline_attempt_indices": [],
             "baseline_reference_pose_path": None, "reference_history": [], "rounds": [],
             "review": "in_progress", "confirmation_mode": "each_recovery_endpoint",
             "same_grasp_required": True}
    report["batch"] = batch
    print(f"开始{batch['rounds_requested']}轮采集：偏移试插自动执行；每轮恢复到终点时Enter确认落座。"
          "所有XY调整都在220mm，最后一轮确认后松爪、升250mm返回。", flush=True)
    step_mm = options["xy_step_mm"]
    state, trial, step_mm = trial_once(config, settings, options, devices, slot, output, report, emit,
        center, "baseline", batch["baseline_attempt_indices"], step_mm)
    while state in ("blocked", "retry"):
        state, trial, step_mm = trial_once(config, settings, options, devices, slot, output, report, emit,
            center, "baseline_manual", batch["baseline_attempt_indices"], step_mm,
            reuse_calibration=trial)
    if state != "confirmed":
        return
    batch["baseline_reference_pose_path"] = trial["reference_pose_path"]
    batch["reference_history"].append(trial["reference_pose_path"])
    reference = np.asarray(trial["endpoint_feedback"]["tcp_pose"], float)
    base_seed = options["initial_xy_noise"].get("seed")
    batch["noise_base_seed"] = secrets.randbits(64) if base_seed is None else base_seed
    for number in range(1, batch["rounds_requested"]+1):
        round_ = {"round_index": number, "attempt_indices": [], "noise_attempt_index": None,
                  "reference_attempt_index": None, "reference_pose_path": None, "status": "running"}
        batch["rounds"].append(round_)
        noise_options = deepcopy(options)
        noise_options["initial_xy_noise"]["seed"] = int(np.random.SeedSequence(
            [batch["noise_base_seed"], number]).generate_state(1, dtype=np.uint64)[0])
        target, noise = flow.noisy_initial_target(reference, noise_options)
        noise.update(applied_once_per_loading=False, round_index=number)
        round_["noise"] = json_value(noise)
        save_progress(output, report)
        state, noisy_trial, step_mm = trial_once(config, settings, options, devices, slot, output, report, emit,
            center, "noise", round_["attempt_indices"], step_mm, target=target, round_index=number,
            reuse_calibration=trial)
        round_["noise_attempt_index"] = noisy_trial["index"]
        if noisy_trial.get("start_feedback") is not None:
            round_["noise"]["actual_trial_offset_xy_m"] = (
                np.asarray(noisy_trial["start_feedback"]["tcp_pose"])[:2]-reference[:2]).tolist()
        if noisy_trial.get("xy_switch_feedback") is not None:
            round_["noise"]["actual_adjustment_feedback"] = noisy_trial["xy_switch_feedback"]
        save_progress(output, report)
        if state not in ("blocked", "candidate"):
            return
        state, trial, step_mm = trial_once(config, settings, options, devices, slot, output, report, emit,
            center, "recovery", round_["attempt_indices"], step_mm, target=reference,
            round_index=number, hold_endpoint=number == batch["rounds_requested"],
            reuse_calibration=noisy_trial)
        while state in ("blocked", "retry"):
            print("参考位恢复仍受阻或未确认成功，进入220mm人工XY纠正。", flush=True)
            state, trial, step_mm = trial_once(config, settings, options, devices, slot, output, report, emit,
                center, "recovery_manual", round_["attempt_indices"], step_mm, round_index=number,
                hold_endpoint=number == batch["rounds_requested"],
                reuse_calibration=trial)
        if state != "confirmed":
            return
        round_.update(reference_attempt_index=trial["index"], reference_pose_path=trial.get("reference_pose_path"),
                      status="confirmed")
        # Confirming an automatic recovery labels that round's actual endpoint;
        # only intentional manual correction updates the next nominal target.
        if trial["trial_role"] == "recovery_manual":
            reference = np.asarray(trial["endpoint_feedback"]["tcp_pose"], float)
            batch["reference_history"].append(trial["reference_pose_path"])
        save_progress(output, report)

    with flow.evidence(config, settings, options, devices, output / "finalization_recording", slot):
        # The immediately preceding prompt explicitly authorized release after
        # confirming the last endpoint. There is no retrospective batch menu.
        last = report["attempts"][batch["rounds"][-1]["reference_attempt_index"]-1]
        final = devices.verify_pose(np.asarray(last["endpoint_feedback"]["tcp_pose"]), options["grip_width_m"])
        batch["review"] = "confirmed"
        batch["reviewed_at_unix_s"] = time.time()
        atomic_json(output / "successful_pose.json", {
            "basis": "operator_confirmed_seated_before_release", "attempt_index": last["index"],
            "actual_feedback": last["endpoint_feedback"], "confirmation_source": "operator_endpoint_confirmation"})
        flow.set_phase(devices, emit, "release")
        flow.command_gripper(devices, options, options["release_width_m"], emit)
        devices.verify_pose(final.tcp_pose, options["release_width_m"])
        flow.to_high(devices, options, emit)
        flow.to_observation(devices, config, options, emit)
        report.update(status="completed", end_reason="last_endpoint_confirmed_released_and_returned",
                      physical_success=True, successful_attempt=last["index"])
        save_progress(output, report)
