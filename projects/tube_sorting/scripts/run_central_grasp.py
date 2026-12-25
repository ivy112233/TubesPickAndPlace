#!/usr/bin/env python3
"""Central ID4, box 1 only. No destination, barcode receiver or release."""

import argparse
import json
from pathlib import Path
import signal
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tube_sorting.common.workflow.central_settings import central_config
from tube_sorting.common.workflow.config import Config as Config  # Public for existing CLI integrations.
from tube_sorting.visual_servo.interface.pixel_calibration import load_center
from tube_sorting.common.recording.paths import output_directory
from tube_sorting.visual_servo.workflow import grasp_teaching, observation2_cycle
from tube_sorting.common.workflow.central_heights import GRASP_VIEW_X_SHIFT_MM, GRIP_Z_MM, SERVO_Z_M
from tube_sorting.common.workflow.grasp_reference import CENTER_LATEST
from tube_sorting.common.workflow.types import slot_indices


def select_roi(image):
    name = "Central ID4 - drag rectangle, Enter to confirm, C to cancel"
    try:
        roi = list(map(int, cv2.selectROI(name, image, showCrosshair=True, fromCenter=False)))
    finally:
        cv2.destroyWindow(name)
    if min(roi[2:]) <= 0:
        raise ValueError("未选择中央码区域")
    return roi


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="盒1中央码独立抓取，抬升后保持，不扫码、不转运、不放置")
    parser.add_argument("slot", type=str.upper, help="盒1有管槽位，如 F6")
    parser.add_argument("--execute", action="store_true", required=True, help="实机运动，包括前往观察位2")
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--observe-only", action="store_true", help="只到观察位2，检测中央码并保存投影")
    stage.add_argument("--teach", action="store_true", help="到伺服位手动XY示教管口像素")
    stage.add_argument("--align-only", action="store_true", help="LK跟踪并对准后保持")
    stage.add_argument("--grasp-only", action="store_true", help="对准、下降、夹持、抬升并保持")
    parser.add_argument("--observation-run", type=Path, help="复用观察位2及精定位设置，不继承历史 ROI")
    region = parser.add_mutually_exclusive_group()
    region.add_argument("--center-marker-roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="覆盖本次抓取观察位2的默认中央码区域")
    region.add_argument("--select-roi", action="store_true", help="仅在 --observe-only 时用鼠标框选中央码")
    parser.add_argument("--observation-2", type=Path, help="覆盖观察位2示教文件")
    parser.add_argument("--base-forward-75mm", action="store_true",
                        help="底座沿 +X 前移 75 mm 后试验内置观察位 2，仅观察")
    parser.add_argument("--refine-rack", action="store_true",
                        help="中央码后用管口和分格板精定位，失败即停止。复用此观察目录时沿用该模式")
    parser.add_argument("--grip-z-mm", type=float, help=f"当前基座系闭爪法兰绝对 Z，H8 用 {GRIP_Z_MM} mm，不再扣除增高量")
    parser.add_argument("--grip-force-n", type=float, choices=(0.3, 1.0, 1.5),
                        help="默认 0.3 N 反馈调宽，1.0 和 1.5 仅用于旧版定宽诊断")
    parser.add_argument("--grip-width-mm", type=float, choices=(5.1, 5.3, 5.5, 5.8, 6.0),
                        help="反馈调宽的起始开度（毫米），定宽诊断时为固定目标")
    parser.add_argument("--output", type=Path, help="不存在的新输出目录")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args(argv)
    if args.base_forward_75mm and (not args.observe_only or args.observation_run or args.observation_2):
        parser.error("--base-forward-75mm 仅用于 --observe-only 和内置观察位 2")
    if args.observation_run and args.observation_2:
        parser.error("--observation-run 已绑定观察位2")
    if args.grip_z_mm is not None and not args.grasp_only:
        parser.error("--grip-z-mm 只用于 --grasp-only")
    if args.grip_force_n is not None and not args.grasp_only:
        parser.error("--grip-force-n 只用于 --grasp-only")
    if args.grip_width_mm is not None and not args.grasp_only:
        parser.error("--grip-width-mm 只用于 --grasp-only")
    try:
        slot_indices(args.slot)
        config = central_config(args)
        options = config["central_grasp"]
        output = args.output or output_directory("runs", "central_grasp", label=f"box1_{args.slot}")
        if args.teach:
            settings = grasp_teaching.load_settings(config)
            settings["teaching"]["observation_2_path"] = options["observation_2_path"]
            settings.pop("rack_pose")
            settings["center_marker_roi"] = options["roi"]
            from tube_sorting.visual_servo.workflow.grasp_only import validate_settings
            validate_settings(settings)
            center, path = load_center(config.path(CENTER_LATEST))
        else:
            settings = observation2_cycle.load_settings(config, config.path("config/observation2_cycle.yaml"))
            if not args.observe_only and "profile" not in settings["grasp_reference"]:
                parser.error(f"请先用 --teach 在法兰 Z={SERVO_Z_M * 1000:g} mm 重新示教管口中心")
        settings["refine_rack"] = options["refine_rack"]
        if args.base_forward_75mm:
            settings["observation_x_shift_mm"] = GRASP_VIEW_X_SHIFT_MM
            print(f"底座前移试验，观察位 2 法兰 X 偏移 {GRASP_VIEW_X_SHIFT_MM} mm")
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))

    def interrupted(signum, frame):
        raise KeyboardInterrupt("Operator stopped central grasp")

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        print(f"盒1 {args.slot}，伺服法兰 Z={settings['target_flange_z_m'] * 1000:g} mm，输出 {output}")
        if args.teach:
            result = grasp_teaching.run_teaching(config, settings, args.slot, center, path, output=output)
        else:
            kwargs = dict(from_observation_2=True, align_only=not args.grasp_only, grasp_only=args.grasp_only,
                          observe_only=args.observe_only, tracking_method="lk")
            if args.observe_only and options["roi"] is None:
                print("框选两盒之间的完整中央黑框，排除左侧旧码，按 Enter 确认。")
                kwargs["roi_selector"] = select_roi
            if args.grasp_only:
                print(f"闭爪法兰 Z={options['grip_flange_z_m'] * 1000:g} mm，"
                      f"闭爪目标开度 {settings['grasp']['grip_width_m'] * 1000:g} mm，"
                      f"闭爪力指令 {settings['grip_force_n']:g} N，"
                      f"抬升 {settings['grasp']['lift_m'] * 1000:g} mm 后保持夹持")
                if "grip_min_width_m" in settings:
                    print("按夹持力反馈调节开度，最小指令 4.5 mm。")
            if args.observe_only or args.no_preview:
                result = observation2_cycle.run(config, settings, args.slot, output, **kwargs)
            else:
                from tube_sorting.visual_servo.interface.grasp_preview import run_with_preview
                result = run_with_preview(observation2_cycle.run, config, settings, args.slot, output, **kwargs)
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(json.dumps({key: result[key] for key in (
        "status", "phase", "output", "error", "profiles", "grasp_executed", "placement_executed",
        "physical_outcome", "pick_evidence"
    ) if key in result}, ensure_ascii=False, indent=2))
    if "coarse_target" in result:
        if "refinement" in result["coarse_target"]:
            print(json.dumps(result["coarse_target"]["refinement"], ensure_ascii=False, indent=2))
        print(f"管口估计基座 Z={result['coarse_target']['tube_top_base_xyz_m'][2] * 1000:.2f} mm")
    servo = result.get("servo", {})
    if servo.get("history") and "ended_monotonic_s" in servo:
        elapsed = servo["ended_monotonic_s"] - servo["started_monotonic_s"]
        print(f"XY 伺服耗时 {elapsed:.2f} s，测量 {len(servo['history'])} 次，"
              f"微调 {servo['steps']} 次，末次误差 {servo['history'][-1]['norm_px']:.2f} px")
        history = servo["history"]
        unresponsive = sum(1 for prev, row in zip(history, history[1:])
                           if prev.get("command_sent") and row.get("response", {}).get("responded") is False)
        print(f"首次反馈未达响应阈值 {unresponsive} 次，"
              f"边界复测 {sum(row.get('action') == 'recheck_boundary' for row in history)} 次，"
              f"避免重复下发 {sum(row.get('action') == 'wait_stalled_goal' for row in history)} 次")
    if args.grasp_only:
        assessment = result.get("grasp_assessment", {})
        outcome = result.get("physical_outcome", "unverified")
        labels = {"likely_held": "可能夹持，请核对实物", "likely_empty": "疑似空夹",
                  "possible_slip": "疑似抬升滑脱", "inconclusive": "证据不足或不一致，请复核",
                  "unverified": "未完成判定"}
        for stage, label in (("after_descent", "闭爪前"), ("after_close", "闭爪后"), ("after_lift", "抬升后")):
            window = assessment.get("windows", {}).get(stage)
            if window:
                print(f"{label}开度中位数 {1000 * window['median_width_m']:.2f} mm，"
                      f"力反馈绝对值中位数 {window['median_abs_force_n']:.3f} N")
        print(f"动作状态 {result['status']}，夹爪反馈推断为{labels[outcome]}")
        if result["status"] == "completed" and outcome != "likely_held":
            return 3
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
