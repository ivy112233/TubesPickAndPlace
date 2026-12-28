#!/usr/bin/env python3
"""Set the physically closed, empty gripper position to zero on explicit input."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

V4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V4.parent))
sys.path.insert(0, str(V4.parents[1] / "pyAgxArm"))

from tube_sorting.common.recording.torque_experiment import FeedbackNotReady, gripper_state


def wait_for_initial_feedback(gripper, report: dict, timeout=3.) -> dict:
    """Wait for initial fresh feedback only; propagate mode and hardware faults."""
    started = time.monotonic()
    last_error = None
    while time.monotonic()-started < timeout:
        try:
            state = gripper_state(gripper)
            report["initial_feedback_wait_s"] = time.monotonic()-started
            return state
        except FeedbackNotReady as error:
            last_error = str(error)
            report["initial_feedback_last_error"] = last_error
            time.sleep(.05)
    report["initial_feedback_wait_s"] = time.monotonic()-started
    raise RuntimeError(f"等待首帧夹爪反馈超时（{timeout:g}秒）：{last_error}；等待期间未发送控制命令")


def verify_zero_feedback(gripper, report: dict, *, after_stamp=None, timeout=3.) -> dict:
    """Observe advancing near-zero feedback; never send a command."""
    state = wait_for_initial_feedback(gripper, report)
    deadline = time.monotonic() + timeout
    previous = after_stamp
    consecutive = 0
    report["verification_samples"] = []
    report["zero_feedback_verified"] = False
    while time.monotonic() < deadline:
        stamp = state["gripper_source_unix_s"]
        report["after"] = state
        if previous is not None and stamp < previous:
            # The first cached frame may predate the write acknowledgement.
            if not report["verification_samples"]:
                time.sleep(.05)
                state = gripper_state(gripper)
                continue
            raise RuntimeError("标定验证期间夹爪时间戳倒退")
        if previous is None or stamp > previous:
            previous = stamp
            report["verification_samples"].append(state)
            consecutive = consecutive+1 if abs(state["gripper_width_m"]) <= .001 else 0
            if consecutive >= 3:
                report["zero_feedback_verified"] = True
                return state
        time.sleep(.05)
        state = gripper_state(gripper)
    report["zero_feedback_verified"] = False
    state = report.get("after", {})
    width = state.get("gripper_width_m")
    width_text = "未知" if width is None else f"{width*1000:.3f}mm"
    raise RuntimeError(
        f"未确认连续3帧新鲜近零反馈：当前开度={width_text}，"
        f"零点状态位={state.get('gripper_homed')}，"
        f"新帧数={len(report['verification_samples'])}；未重复置零")


def calibrate_zero(gripper, confirm=input, report=None) -> dict:
    """Disable only the gripper, then zero and verify newly timestamped feedback."""
    report = {} if report is None else report
    report.update(arm_motion_commanded=False, gripper_motion_commanded=False,
                  zero_command_sent=False, sdk_zero_acknowledged=False,
                  zero_verification_tolerance_m=.001)
    before = wait_for_initial_feedback(gripper, report)
    report["before"] = before
    deadline = time.monotonic() + 3.
    first_stamp = before["gripper_source_unix_s"]
    while time.monotonic() < deadline:
        gripper.disable_gripper()
        status = gripper.get_gripper_status()
        state = gripper_state(gripper)
        if (state["gripper_source_unix_s"] > first_stamp
                and not status.msg.foc_status.driver_enable_status):
            break
        time.sleep(.05)
    else:
        raise RuntimeError("无法确认夹爪已禁用，未标定")
    print(f"夹爪已禁用，原反馈开度 {state['gripper_width_m']*1000:.3f} mm。")
    answer = confirm("取下试管及夹指间所有物体，确认空爪已实际完全闭合到零位。\n"
                     "手离开夹爪后输入 ZERO 并回车，将此位置设为0（其他输入取消）：")
    if answer.strip() != "ZERO":
        raise RuntimeError("已取消，未写入零点；夹爪保持禁用")
    gripper_state(gripper)
    status = gripper.get_gripper_status()
    if status.msg.foc_status.driver_enable_status:
        raise RuntimeError("确认期间夹爪被重新使能，未标定")
    report["zero_command_sent"] = True
    if not gripper.calibrate_gripper(timeout=2.):
        raise RuntimeError("SDK未确认置零成功，不继续发送标定或运动指令")
    report["sdk_zero_acknowledged"] = True
    # SDK uses instruction acknowledgement to indicate write success. Record
    # homing_status for diagnosis, rather than treating that bit as the ACK.
    state = verify_zero_feedback(gripper, report)
    report.update(status="completed", after=state)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="只读验证零位反馈，不禁用、不置零、不运动")
    args = parser.parse_args()
    if not args.verify_only and not sys.stdin.isatty():
        parser.error("标定需要交互终端确认空爪实际零位")
    from tube_sorting.common.hardware.ownership import DeviceLease
    from tube_sorting.common.hardware.piper import PiperAdapter
    from tube_sorting.common.workflow.config import Config
    config = Config.load()
    lease = DeviceLease(config)
    arm = None
    output = V4 / "experiments/gripper_zero_calibration" / datetime.now(
        ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    report = {"status": "running", "channel": config["arm"]["channel"],
              "model": config["arm"]["model"], "firmware": config["arm"]["firmware"]}
    try:
        output.mkdir(parents=True, exist_ok=False)
        arm = PiperAdapter(config)
        if getattr(arm.driver, "can_transport", None):
            report.update(channel=arm.driver.can_transport["channel"], can_transport=arm.driver.can_transport)
        arm.driver.connect()  # No prepare_gripper, arm enable, reset, or motion.
        if args.verify_only:
            report.update(mode="verify_only", zero_command_sent=False,
                          arm_motion_commanded=False, gripper_motion_commanded=False)
            verify_zero_feedback(arm.driver.gripper, report)
            report["status"] = "zero_feedback_verified"
            print(f"只读验证通过：连续新帧开度接近0，最新值{report['after']['gripper_width_m']*1000:.3f}mm。")
        else:
            calibrate_zero(arm.driver.gripper, report=report)
            print(f"零点标定成功：反馈 {report['after']['gripper_width_m']*1000:.3f} mm。")
        print(f"零点状态位={report['after']['gripper_homed']}（单独记录，不替代写零成功应答和开度验证）。")
        print("未自动使能或张爪。后续用空爪核对10mm、20mm指令与实际间距。")
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        print(report["error"], file=sys.stderr)
    finally:
        try:
            if arm is not None:
                arm.close()
        finally:
            lease.close()
        if output.is_dir():
            (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(f"报告：{output / 'report.json'}")
    return 0 if report["status"] in ("completed", "zero_feedback_verified") else 2


if __name__ == "__main__":
    raise SystemExit(main())
