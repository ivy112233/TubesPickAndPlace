"""Human-labelled repeat insertions; torque alarms never provide class labels."""

from pathlib import Path

from tube_sorting.common.recording.storage import atomic_json, json_value
from . import insertion_teaching as flow


def configure(options: dict, condition: str, trials: int = 10, speed_percent: int = 1) -> None:
    """Select bounded diagnostic collection without changing the saved profile."""
    if condition not in ("normal", "blocked", "both") or type(trials) is not int or trials < 1:
        raise ValueError("力矩采集类别须为normal/blocked/both，每类次数须为正整数")
    if type(speed_percent) is not int or not 1 <= speed_percent <= 10:
        raise ValueError("力矩采集下降速度须为1..10%的整数")
    options["batch"]["enabled"] = False
    options["initial_xy_noise"]["enabled"] = False
    options["descent_speed_percent"] = speed_percent
    from tube_sorting.common.motion.insertion_movej import METHOD2_CONTROL, method2_options
    options["vertical_movej"] = method2_options(options["vertical_movej"])
    options["torque_collection"] = {"condition": condition, "trials": trials,
                                   "total_trials": trials * (2 if condition == "both" else 1),
                                   "alarm_action": "record_only", "label_source": "operator_confirmation",
                                   "movej_control": METHOD2_CONTROL.copy()}


def collect_torque(config, settings, options, devices, slot, output, report, emit, center):
    """Collect N trials per condition with one loading; retain rejected fragments."""
    mode = options["torque_collection"]["condition"]
    trials_per_condition = options["torque_collection"]["trials"]
    conditions = ("normal", "blocked") if mode == "both" else (mode,)
    requested = trials_per_condition * len(conditions)
    counts = {condition: 0 for condition in conditions}
    state = {"condition": mode, "requested": requested, "trials_per_condition": trials_per_condition,
             "confirmed_counts": counts, "confirmed_trials": []}
    report["torque_collection"] = state
    state["signal_test_mode"] = options.get("signal_test_mode")
    descriptions = {"normal": "正常插入", "blocked": "实际受阻"}
    plan = (f"一次装管：先采{trials_per_condition}次正常插入，再采{trials_per_condition}次实际受阻，共{requested}次。"
            if mode == "both" else f"采集{requested}次{descriptions[mode]}。")
    print(plan + f"XY均在220mm调整，EAIK+连续MoveJ下降轨迹{options['vertical_movej']['speed_mm_s']:g}mm/s，"
          f"目标步距{options['torque_collection']['movej_control']['response_step_mm']:g}mm，实际响应后推进，"
          f"控制器限速{options['descent_speed_percent']}%。"
          "力矩报警只记录；受阻时按Enter停止。确认类别后才计入次数，全程不松爪。", flush=True)
    if not options["vertical_movej"].get("enforce_xy_feedback_limit", True):
        print("诊断采集：XY偏差门限只记录、不停止；反馈时效、姿态、高度及关节限位保护仍启用。", flush=True)
    previous, step_mm, condition = None, options["xy_step_mm"], None

    def save(trial=None):
        if trial is not None:
            folder = Path(trial["output"])
            atomic_json(folder / "metadata.json", trial)
            labels = {k: trial.get(k) for k in ("operator_label", "physical_success", "condition_confirmed")}
            atomic_json(folder / "labels.json", labels)
            if (folder / "recording/labels.json").exists():
                atomic_json(folder / "recording/labels.json", labels)
        atomic_json(output / "confirmed_trials.json", state)
        atomic_json(output / "session.json", report)

    while len(state["confirmed_trials"]) < requested:
        next_condition = next(kind for kind in conditions if counts[kind] < trials_per_condition)
        if condition is not None and next_condition != condition:
            print("正常组已采满，保持夹持并在220mm进入受阻组；用WASD调偏XY，Enter开始，无需取下或重新装管。", flush=True)
        condition = next_condition
        description = descriptions[condition]
        index = len(report["attempts"])+1
        folder = output / "attempts" / f"attempt_{index:03d}"
        folder.mkdir(parents=True, exist_ok=False)
        trial = {"index": index, "output": str(folder), "status": "running",
                 "requested_condition": condition, "operator_label": "unlabeled",
                 "condition_confirmed": False, "physical_success": None}
        report["attempts"].append(trial)
        save(trial)
        try:
            with flow.evidence(config, settings, options, devices, folder / "recording", slot):
                if previous is None:
                    flow.to_xy_adjustment(devices, config, options, folder, trial, emit)
                else:
                    flow.reuse_approach_calibration(devices, options, center, previous, trial, emit)
                flow.set_phase(devices, emit, "manual_xy")
                print(f"{description}已确认{counts[condition]}/{trials_per_condition}次；"
                      "Enter开始，WASD可调XY，Q结束。", flush=True)
                actual, step_mm = flow.jog_high(devices, options, center, folder, emit, step_mm)
                if actual is None:
                    report.update(status="interrupted", end_reason="operator_end")
                    trial.update(status="interrupted", end_reason="cancelled_at_xy_adjustment")
                    return
                trial.update(start_feedback=json_value(actual), accepted_xy_feedback=json_value(actual))
                flow.set_phase(devices, emit, "baseline_and_monitored_descent")
                flow.descend(devices, config, options, actual, folder, trial, stop_on_obstruction=False)
                reason = trial.get("record_end_reason")
                if reason == "operator_stop" and trial.get("operator_stop_command") == "q":
                    report.update(status="interrupted", end_reason="operator_end")
                    trial.update(status="interrupted", end_reason="operator_end")
                    return
                test_stopped = reason == "signal_test_detected" and options.get("signal_test_mode") == "stop"
                if test_stopped and not trial.get("automatic_stop_hold", {}).get("requested"):
                    raise RuntimeError("未确认测试检测停止保持，禁止退让或继续采集")
                if reason not in ("goal_reached", "operator_stop") and not test_stopped:
                    report.update(status="failed", end_reason=reason)
                    trial.update(status="failed", end_reason=reason)
                    return  # Faults/no-progress hold in place, with no automatic retry.
                if reason == "operator_stop" and not trial.get("record_stop_hold", {}).get("requested"):
                    raise RuntimeError("未确认人工停止保持，禁止退让或继续采集")
                endpoint = devices.snapshot()
                trial["endpoint_feedback"] = json_value(endpoint)
                if options.get("signal_test_mode"):
                    trial["completed_descent"] = reason == "goal_reached"
                    if test_stopped:
                        print("信号测试检测已停车；请按实物状态确认类别。此记录标记为未完成下降，保留用于误报/检出分析。", flush=True)
                eligible = (test_stopped or reason == "goal_reached" if condition == "normal" else
                            trial.get("descent_command_sent", False))
                if eligible:
                    prompt = (f"请按实际观察确认{description}：Enter=确认并保存；r+Enter=不符合/不确定，不计数重试；"
                              "q+Enter=保持结束：")
                    while True:
                        answer = flow.collection.read_line(prompt,
                            lambda: devices.verify_pose(endpoint.tcp_pose, options["grip_width_m"]))
                        if answer in ("", "r", "q"):
                            break
                    if answer == "q":
                        report.update(status="interrupted", end_reason="operator_end")
                        trial.update(status="interrupted", end_reason="operator_end")
                        return
                    if answer == "":
                        trial.update(operator_label=condition, condition_confirmed=True,
                                     physical_success=(None if test_stopped and condition == "normal" else condition == "normal"))
                        counts[condition] += 1
                        state["confirmed_trials"].append({"number": len(state["confirmed_trials"])+1,
                            "condition": condition, "condition_number": counts[condition],
                            "attempt_index": index, "samples_csv": str(folder / "samples.csv")})
                        save(trial)  # Preserve the confirmed sample even if retreat later fails.
                else:
                    print("本次在下降前/完成插入前停止，不计入所选类别。", flush=True)
                flow.to_retry(devices, options, emit)
                trial.update(status="completed", end_reason="confirmed" if trial["condition_confirmed"] else "not_counted")
        except BaseException as error:
            trial.update(status="interrupted" if flow.interrupted(error) else "failed",
                         error=f"{type(error).__name__}: {error}")
            raise
        finally:
            save(trial)
        previous = trial

    with flow.evidence(config, settings, options, devices, output / "return_recording", slot):
        flow.to_high(devices, options, emit)
        observation = flow.to_observation(devices, config, options, emit)
        while True:
            answer = flow.collection.read_line(
                "已回观察位。扶稳试管，Enter张爪取出；q+Enter保持夹持结束：",
                lambda: devices.verify_pose(observation.tcp_pose, options["grip_width_m"]))
            if answer in ("", "q"):
                break
        state["unload_authorized"] = answer == ""
        if answer == "":
            flow.command_gripper(devices, options, options["loading_width_m"], emit)
    report.update(status="completed", end_reason="confirmed_torque_trials_returned_to_observation")
    save()
