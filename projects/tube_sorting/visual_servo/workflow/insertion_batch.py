"""Repeated noisy/reference insertion pairs with one loading and explicit review."""

from copy import deepcopy
from pathlib import Path
import secrets
import time

import numpy as np

from tube_sorting.common.recording.storage import atomic_json, json_value
from tube_sorting.common.recording.insertion_labels import DETECTOR_SEATING, OPERATOR_SEATING, detector_accepts_endpoint
from tube_sorting.common.kinematics.kinematics import vertical_pose
from . import insertion_teaching as flow


REFERENCE_XY_ARRIVAL_TOLERANCE_M = .0005


def save_progress(output, report, trial=None):
    """Persist partial progress even if an operator or a device stops the batch."""
    if trial is not None:
        folder = Path(trial["output"])
        atomic_json(folder / "metadata.json", trial)
        labels = {key: trial.get(key) for key in ("physical_success", "operator_result", "trial_role", "round_index",
                                                  "seating_basis")}
        labels.update(training_objective="xy_offset_regression", derived_labels="training/samples.jsonl",
                      note="Detector-inferred seating has no human physical-success label")
        atomic_json(folder / "labels.json", labels)
        if (folder / "recording/labels.json").exists():
            atomic_json(folder / "recording/labels.json", labels)
    atomic_json(output / "batch_plan.json", report["batch"])
    atomic_json(output / "session.json", report)


def move_adjustment_xy(devices, config, options, center, target, output, *, random_offset=False, offset_band=None):
    """Move at the measured adjustment height and accept settled XY feedback."""
    flow.checked_xy(devices, options, center)
    goal = vertical_pose(target)
    goal[2] = options["xy_adjust_flange_z_m"]
    # A random target specifies the perturbation. The measured pose defines the sample.
    tolerance_m = (flow.collection.CROSS_XY_MAX_STEP_M if random_offset
                   else REFERENCE_XY_ARRIVAL_TOLERANCE_M)
    actual = flow.collection.reach_cross_xy(
        devices, goal, center, output / "xy_positioning.json", options["xy_speed_percent"],
        options["grip_width_m"], fixed_z_m=options["xy_adjust_flange_z_m"], arrival_tolerance_m=tolerance_m,
        offset_band=offset_band, enforce_nominal_z=False)
    atomic_json(output / "xy_arrival.json", {"actual_feedback": actual,
                "xy_tolerance_m": tolerance_m,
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


def confirm_pose(output, trial, source, *, automatic=False):
    """Record the verified endpoint and the provenance of its seating decision."""
    path = f"references/attempt_{trial['index']:03d}.json"
    basis = DETECTOR_SEATING if automatic else OPERATOR_SEATING
    atomic_json(output / path, {"attempt_index": trial["index"],
                "basis": basis,
                "confirmation_source": source, "actual_feedback": trial["endpoint_feedback"]})
    trial.update(operator_result="not_requested" if automatic else "success",
                 physical_success=None if automatic else True, reference_pose_path=path,
                 confirmation_source=source, seating_basis=basis)
    return path


def trial_once(config, settings, options, devices, slot, output, report, emit, center,
               role, attempt_indices, step_mm, *, target=None, round_index=None,
               hold_endpoint=False, reuse_calibration=None, offset_band=None, operator=None):
    """Record one approach, optional correction, trial and vertical exit together."""
    index = len(report["attempts"])+1
    folder = output / "attempts" / f"attempt_{index:03d}"
    folder.mkdir(parents=True, exist_ok=False)
    trial = {"index": index, "output": str(folder), "status": "running", "trial_role": role,
             "round_index": round_index, "operator_result": "unlabeled", "physical_success": None,
             "training_objective": "xy_offset_regression", "coordinate_frame": "base", "action_unit": "metres"}
    trial.update(predecessor_attempt_index=attempt_indices[-1] if attempt_indices else None,
                 trial_origin="induced_offset" if role == "noise" else
                 "natural_miss" if role.endswith("_manual") and round_index is None else
                 "routine" if round_index is None else "induced_offset",
                 started_monotonic_s=time.monotonic())
    if report.get("group_id"):
        trial["group_id"] = report["group_id"]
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
                before = devices.snapshot()
                trial["xy_correction"] = {
                    "method": "automatic", "before": json_value(before),
                    "commanded_xy_m": json_value(target[:2]),
                    "commanded_delta_xy_m": json_value(np.asarray(target[:2]) - before.tcp_pose[:2]),
                    "requested_monotonic_s": time.monotonic(),
                }
                emit("automatic_xy_requested", trial["xy_correction"])
                arrived = move_adjustment_xy(devices, config, options, center, target, folder,
                                             random_offset=role == "noise", offset_band=offset_band)
                trial["xy_switch_feedback"] = json_value(arrived)
                trial["xy_correction"].update(
                    after=json_value(arrived), measured_delta_xy_m=json_value(arrived.tcp_pose[:2] - before.tcp_pose[:2]))
                emit("automatic_xy_arrived", trial["xy_correction"])
            phase = "manual_xy" if manual else "automatic_batch_noisy_xy" if role == "noise" else "automatic_reference_xy"
            flow.set_phase(devices, emit, phase)
            if manual:
                key_reader = {} if operator is None else {"read_key": lambda check: operator("xy", check)}
                actual, step_mm = flow.jog_high(devices, options, center, folder, emit, step_mm, **key_reader)
            else:
                actual = flow.accept_current_xy(devices, options, center, folder, emit,
                                                automatic=True, automatic_basis=phase, offset_band=offset_band)
            if actual is None:
                trial.update(status="interrupted", end_reason="cancelled_at_xy_adjustment")
                report.update(status="interrupted", end_reason=trial["end_reason"])
                return "quit", trial, step_mm
            trial.update(accepted_xy_feedback=json_value(actual), start_feedback=json_value(actual),
                         offset_xy_mm=((actual.tcp_pose[:2]-center[:2])*1000).tolist())
            flow.set_phase(devices, emit, "baseline_and_monitored_descent")
            flow.descend(devices, config, options, actual, folder, trial)
            reason = trial.get("record_end_reason")
            if reason == "signal_test_detected":
                if not trial.get("automatic_stop_hold", {}).get("requested"):
                    raise RuntimeError("未确认停止保持，禁止批量抬升或切换XY")
                retry = flow.to_retry(devices, options, emit)
                if options.get("training_adjustment_plane"):
                    trial["retry_plane_feedback"] = json_value(retry)
                trial.update(status="completed", end_reason="detector_requested_retreat", operator_result="not_requested")
                return "blocked", trial, step_mm
            if reason != "goal_reached":
                trial.update(status="interrupted" if reason == "operator_stop" else "failed", end_reason=reason)
                report.update(status=trial["status"], end_reason=reason)
                return "stopped", trial, step_mm
            ready = trial.get("insertion_signal_test", {}).get("ready_counts", {})
            if any(ready.get(channel, 0) <= 0 for channel in ("j2", "gripper")):
                raise RuntimeError("双通道受阻检测未完成预热，禁止批量继续或松爪")
            goal = actual.tcp_pose.copy()
            goal[2] = options["end_flange_z_m"]
            endpoint = devices.verify_pose(goal, options["grip_width_m"])
            trial["endpoint_feedback"] = json_value(endpoint)
            state = "candidate"
            if role != "noise":
                automatic = options.get("auto_seat", False)
                if automatic:
                    if not detector_accepts_endpoint(trial):
                        raise RuntimeError("试插到终点，但检测通道未就绪或存在受阻报警，禁止自动判定落座")
                    flow.set_phase(devices, emit, "seating_inferred_from_detectors")
                    answer = "s"
                else:
                    flow.set_phase(devices, emit, "reference_confirmation")
                    if operator is None:
                        answer = ask_reference(devices, final=hold_endpoint)
                    else:
                        answer = operator("seat_and_release" if hold_endpoint else "seat",
                                          lambda: devices.verify_pose(endpoint.tcp_pose, options["grip_width_m"]))
                if answer == "q":
                    trial.update(status="interrupted", end_reason="operator_end")
                    report.update(status="interrupted", end_reason="operator_end")
                    return "quit", trial, step_mm
                if answer == "s":
                    source = "insertion_signal_test" if automatic else "operator_endpoint_confirmation"
                    path = confirm_pose(output, trial, source, automatic=automatic)
                    if automatic:
                        emit("seating_inferred_from_detectors", {"index": index, "basis": DETECTOR_SEATING})
                        print("到达试插终点且双通道未报警，按已落座继续。", flush=True)
                    if round_index is None:
                        report["batch"]["baseline_reference_pose_path"] = path
                    else:
                        report["batch"]["rounds"][-1].update(
                            reference_attempt_index=index, reference_pose_path=path, status="confirmed")
                    # Preserve the reference pair even if a subsequent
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
        trial["ended_monotonic_s"] = time.monotonic()
        emit("attempt_finished", {"index": index, "status": trial["status"],
                                  "descent_result": trial.get("record_end_reason")})
        save_progress(output, report, trial)


def collect_batch(config, settings, options, devices, slot, output, report, emit, center, *,
                  operator=None, handoff=False):
    """Verify a baseline and each recovery, then finalize or hand off the held tube."""
    report["collection_mode"] = "batch_noise_recovery"
    batch = {"rounds_requested": options["batch"]["rounds"], "baseline_attempt_indices": [],
             "baseline_reference_pose_path": None, "reference_history": [], "rounds": [],
             "review": "in_progress", "confirmation_mode": (
                 DETECTOR_SEATING if options.get("auto_seat") else "each_recovery_endpoint"),
             "same_grasp_required": True}
    report["batch"] = batch
    visual_seed_first = options.get("visual_seed_first", False)
    confirm = "在界面确认落座" if operator is not None else "按Enter确认落座"
    if options.get("auto_seat"):
        confirm = "双通道未报警时自动判定落座"
    finish = "松爪、按压并回观察位" if handoff else "松爪、升250mm返回"
    routine = handoff and options.get("trial_origin") == "routine"
    if routine:
        print("本轮采集正常插入。受阻时保留记录并进入人工微调。", flush=True)
    elif visual_seed_first:
        print("先在视觉伺服位置上叠加一次随机 XY 偏移试插，再回视觉位置试插。"
              "视觉位置受阻时进入人工微调，落座后松爪、按压并回观察位。", flush=True)
    else:
        print(f"开始{batch['rounds_requested']}轮采集：偏移试插自动执行；每轮恢复到终点时{confirm}。"
              f"接近或退回220mm后在实测高度调整XY，最后一轮确认后{finish}。", flush=True)
    step_mm = options["xy_step_mm"]
    operator_input = {} if operator is None else {"operator": operator}
    trial = None
    reference = center
    if routine:
        flow.transfer_high(devices, config, options, center, output)
        indices = batch["baseline_attempt_indices"]
        state, trial, step_mm = trial_once(config, settings, options, devices, slot, output, report, emit,
            center, "baseline", indices, step_mm, hold_endpoint=True, **operator_input)
        while state in ("blocked", "retry"):
            report["trial_origin"] = "natural_miss"
            state, trial, step_mm = trial_once(config, settings, options, devices, slot, output, report, emit,
                center, "baseline_manual", indices, step_mm, hold_endpoint=True,
                reuse_calibration=trial, **operator_input)
        if state != "confirmed":
            return
        return handoff_endpoint(devices, options, output, report, trial)
    if not visual_seed_first:
        state, trial, step_mm = trial_once(config, settings, options, devices, slot, output, report, emit,
            center, "baseline", batch["baseline_attempt_indices"], step_mm, **operator_input)
        while state in ("blocked", "retry"):
            state, trial, step_mm = trial_once(config, settings, options, devices, slot, output, report, emit,
                center, "baseline_manual", batch["baseline_attempt_indices"], step_mm,
                reuse_calibration=trial, **operator_input)
        if state != "confirmed":
            return
        batch["baseline_reference_pose_path"] = trial["reference_pose_path"]
        batch["reference_history"].append(trial["reference_pose_path"])
        reference = np.asarray(trial["endpoint_feedback"]["tcp_pose"], float)
    noise_profile = options["initial_xy_noise"]
    minimum_m = noise_profile["min_radius_mm"]/1000
    maximum_m = noise_profile["max_radius_mm"]/1000
    base_seed = noise_profile.get("seed")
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
        if visual_seed_first and number == 1:
            flow.transfer_high(devices, config, options, target, output)
        offset_band = (reference[:2], minimum_m, maximum_m) if minimum_m < maximum_m else None
        state, noisy_trial, step_mm = trial_once(config, settings, options, devices, slot, output, report, emit,
            center, "noise", round_["attempt_indices"], step_mm, target=target, round_index=number,
            reuse_calibration=trial, offset_band=offset_band, **operator_input)
        round_["noise_attempt_index"] = noisy_trial["index"]
        if noisy_trial.get("start_feedback") is not None:
            actual_offset = np.asarray(noisy_trial["start_feedback"]["tcp_pose"])[:2]-reference[:2]
            round_["noise"].update(actual_trial_offset_xy_m=actual_offset.tolist(),
                                  actual_trial_radius_mm=float(np.linalg.norm(actual_offset)*1000))
        if noisy_trial.get("xy_switch_feedback") is not None:
            round_["noise"]["actual_adjustment_feedback"] = noisy_trial["xy_switch_feedback"]
        save_progress(output, report)
        if state not in ("blocked", "candidate"):
            return
        state, trial, step_mm = trial_once(config, settings, options, devices, slot, output, report, emit,
            center, "recovery", round_["attempt_indices"], step_mm, target=reference,
            round_index=number, hold_endpoint=number == batch["rounds_requested"],
            reuse_calibration=noisy_trial, **operator_input)
        while state in ("blocked", "retry"):
            print("参考位恢复仍受阻或未确认成功，进入220mm人工XY纠正。", flush=True)
            state, trial, step_mm = trial_once(config, settings, options, devices, slot, output, report, emit,
                center, "recovery_manual", round_["attempt_indices"], step_mm, round_index=number,
                hold_endpoint=number == batch["rounds_requested"],
                reuse_calibration=trial, **operator_input)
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

    if handoff:
        last = report["attempts"][batch["rounds"][-1]["reference_attempt_index"]-1]
        return handoff_endpoint(devices, options, output, report, last)

    with flow.evidence(config, settings, options, devices, output / "finalization_recording", slot):
        last = report["attempts"][batch["rounds"][-1]["reference_attempt_index"]-1]
        final = confirmed_endpoint(devices, options, output, report, last)
        flow.set_phase(devices, emit, "release")
        flow.command_gripper(devices, options, options["release_width_m"], emit)
        devices.verify_pose(final.tcp_pose, options["release_width_m"])
        flow.to_high(devices, options, emit)
        flow.to_observation(devices, config, options, emit)
        report.update(status="completed", end_reason="last_endpoint_confirmed_released_and_returned",
                      physical_success=True, successful_attempt=last["index"])
        save_progress(output, report)


def confirmed_endpoint(devices, options, output, report, trial):
    """Verify and save the pre-release endpoint."""
    final = devices.verify_pose(np.asarray(trial["endpoint_feedback"]["tcp_pose"]), options["grip_width_m"])
    report["batch"].update(review="confirmed", reviewed_at_unix_s=time.time())
    atomic_json(output / "successful_pose.json", {
        "basis": trial.get("seating_basis", OPERATOR_SEATING), "attempt_index": trial["index"],
        "actual_feedback": trial["endpoint_feedback"],
        "confirmation_source": trial.get("confirmation_source", "operator_endpoint_confirmation")})
    return final


def handoff_endpoint(devices, options, output, report, trial):
    final = confirmed_endpoint(devices, options, output, report, trial)
    report.update(status="seated", end_reason="last_endpoint_confirmed_for_placement",
                  physical_success=None if options.get("auto_seat") else True,
                  seating_basis=trial.get("seating_basis"), successful_attempt=trial["index"])
    save_progress(output, report)
    return final
