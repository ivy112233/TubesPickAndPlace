#!/usr/bin/env python3
"""Collect corrected insertions with continuous synchronized wrist and arm evidence."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import signal
import sys
from zoneinfo import ZoneInfo

V4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V4.parent))
sys.path.insert(0, str(V4.parents[1] / "pyAgxArm"))

from tube_sorting.common.workflow.config import Config
from tube_sorting.visual_servo.workflow.insertion_teaching import load_alignment, load_settings, preflight, run
from tube_sorting.common.calibration.camera.records import file_reference
from tube_sorting.common.workflow.types import slot_indices


def main(argv=None):
    parser = argparse.ArgumentParser(description="视觉建档、人工装管、XY纠正及受阻停止的插入示教采集")
    parser.add_argument("slot", help="盒2目标空槽，例如F6")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="检查参数和标定，不连接设备")
    mode.add_argument("--execute", action="store_true", help="实际运动、装管、试插和人工确认后松爪")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--settings", type=Path, default=V4 / "config/insertion_teaching.yaml")
    parser.add_argument("--output", type=Path, help="结果根目录，每次新建时间戳任务")
    parser.add_argument("--tube-note", default="", help="试管类型、夹持伸出长度等备注")
    parser.add_argument("--aligned-pose", type=Path, help="槽架/相机/工具未改变时复用同槽视觉建档，省略重新对准")
    parser.add_argument("--rounds", type=int, help="批量轮数；每轮噪声试插+参考位恢复各一次，默认5轮")
    parser.add_argument("--torque-condition", choices=("normal", "blocked", "both"),
                        help="独立力矩采集：normal正常/blocked受阻/both一次装管依次采两组；报警仅记录")
    parser.add_argument("--trials", type=int, help="力矩采集每类的人工确认次数，默认10次；both共20次")
    parser.add_argument("--descent-speed-percent", type=int, help="仅力矩采集可指定1..10%，默认1%")
    parser.add_argument("--signal-test-mode", choices=("record", "stop"),
                        help="仅力矩采集：record记录两通道；stop夹爪累计偏移或J2斜率任一触发停止并报告来源")
    parser.add_argument("--obstruction-calibration", type=Path, help="应用同MoveJ配置采集后生成的calibration.json")
    args = parser.parse_args(argv)
    try:
        slot_indices(args.slot.upper())
        config = Config.load(args.config)
        settings, options = load_settings(config, args.settings)
        if args.torque_condition:
            if args.rounds is not None:
                raise ValueError("独立力矩采集使用--trials，不与--rounds配对采集混用")
            from tube_sorting.visual_servo.workflow.insertion_torque_collection import configure
            configure(options, args.torque_condition, 10 if args.trials is None else args.trials,
                      1 if args.descent_speed_percent is None else args.descent_speed_percent)
        elif args.trials is not None or args.descent_speed_percent is not None:
            raise ValueError("--trials和--descent-speed-percent需要--torque-condition")
        if args.signal_test_mode is not None:
            if not args.torque_condition:
                raise ValueError("--signal-test-mode需要--torque-condition")
            options["signal_test_mode"] = args.signal_test_mode
        if args.rounds is not None:
            if args.rounds < 1 or not options["batch"]["enabled"]:
                raise ValueError("--rounds须为正整数且配置需启用batch.enabled")
            options["batch"]["rounds"] = args.rounds
        if args.obstruction_calibration is not None:
            from tube_sorting.common.recording.insertion_calibration import load_profile
            from tube_sorting.visual_servo.workflow.insertion_teaching import obstruction_protocol
            load_profile(args.obstruction_calibration, obstruction_protocol(config, options))
            options["obstruction_calibration"] = str(args.obstruction_calibration.resolve())
        if args.aligned_pose is not None:
            load_alignment(config, settings, args.slot.upper(), args.aligned_pose)
        if args.check_only:
            print(json.dumps({"program": ("insertion_signal_test" if args.signal_test_mode else
                                          "insertion_torque_collection" if args.torque_condition else "insertion_teaching"),
                              "slot": args.slot.upper(),
                              "reused_alignment": file_reference(args.aligned_pose) if args.aligned_pose else None,
                              **preflight(config, settings, options)}, ensure_ascii=False, indent=2))
            return 0
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    root = args.output or V4 / "experiments" / ("insertion_signal_test" if args.signal_test_mode else
                                          "insertion_torque" if args.torque_condition else "insertion_teaching")
    if args.torque_condition:
        root = root / args.torque_condition
    output = root / datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        report = run(config, settings, options, args.slot, output, tube_note=args.tube_note,
                     aligned_pose=args.aligned_pose)
    finally:
        signal.signal(signal.SIGTERM, previous)
    status = {"completed": "采集完成", "interrupted": "采集已停止", "failed": "采集异常停止"}.get(
        report["status"], report["status"])
    batch = report.get("batch")
    if args.torque_condition:
        state = report.get("torque_collection", {})
        requested = options["torque_collection"]["total_trials"]
        print(f"{status}：{args.torque_condition}，已确认{len(state.get('confirmed_trials', []))}/"
              f"{state.get('requested', requested)}次，共{len(report.get('attempts', []))}次尝试。", flush=True)
    elif batch:
        completed = sum(r.get("status") == "confirmed" for r in batch.get("rounds", []))
        print(f"{status}：槽位{args.slot.upper()}，已确认{completed}/{batch['rounds_requested']}轮，"
              f"共{len(report.get('attempts', []))}次试插。", flush=True)
    else:
        print(f"{status}：槽位{args.slot.upper()}，共{len(report.get('attempts', []))}次试插。", flush=True)
    if report["status"] != "completed":
        reason = report.get("error") or report.get("end_reason", "见session.json")
        reason = {"operator_end": "操作者结束，保持当前位置",
                  "operator_stop": "操作者停止下降，保持当前位置",
                  "descent_no_progress": "下降无有效Z进展，已停止保持，请检查运动与接触情况",
                  "monitor_unavailable": "受阻检测不可用，已停止保持"}.get(reason, reason)
        print(f"结束原因：{reason}", flush=True)
    print(f"结果：{output}", flush=True)
    if report.get("raw_recording"):
        print(f"整组原始记录：{output / report['raw_recording']}", flush=True)
    if report.get("feedback_diagnostics"):
        print(f"反馈诊断：{output / 'feedback_diagnostics.json'}", flush=True)
    if report.get("dataset_export", {}).get("status") == "failed":
        print("原始数据已保留，但纠偏样本导出失败；检查session.json中的dataset_export。", file=sys.stderr)
        return 1
    export = report.get("dataset_export") or report.get("slot_image_export")
    if export:
        if export["status"] == "failed":
            print(f"槽口图像导出失败，原始采集已保存：{export['error']}", file=sys.stderr)
            return 1
        print(f"槽口配准：已导出 {export['registered_views']} 张视图，"
              f"{export['regression_samples_with_both_slot_views']} 条双视图纠偏样本。"
              f"详情：{Path(export['output']) / 'manifest.json'}", flush=True)
    return 0 if report["status"] == "completed" else 130 if report["status"] == "interrupted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
