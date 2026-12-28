#!/usr/bin/env python3
"""Two-observation cycle with an explicit grasp-free alignment test."""

import argparse
import json
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.diagnostics.run_record import record_run
from tube_sorting.visual_servo.interface.grasp_cli import speed_percent
from tube_sorting.common.recording.paths import output_directory
from tube_sorting.common.recording.storage import atomic_json, json_value
from tube_sorting.common.workflow.config import Config, DEFAULT_ROOT
from tube_sorting.visual_servo.workflow.grasp_observation_test import capture_observation_pose
from tube_sorting.visual_servo.workflow.observation2_cycle import load_settings, run
from tube_sorting.common.workflow.types import slot_indices

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="观察位1准备放置 → 观察位2重新PnP → TAPIR跟踪/重建 → 实测管口视觉对准")
    parser.add_argument("slot", nargs="?", help="盒1目标有管槽号，例如 K10")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--observation-position", choices=("1", "3"), help="全局观察位，默认观察位3")
    parser.add_argument("--settings", type=Path, default=DEFAULT_ROOT / "config/observation2_cycle.yaml")
    parser.add_argument("--observation-2", type=Path, help="覆盖观察位2文件；保存新位姿时不得覆盖已有文件")
    parser.add_argument("--target-slot", help="盒2放置目标空槽；从观察位1开始时必须指定")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--speed-percent", type=speed_percent,
                        help="观察位、放置接近和转移速度1～100，默认10%%；跟踪/重建及XY伺服使用独立速度")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--grasp-descent-speed-percent", type=speed_percent,
                        help="抓取最终下降的独立MoveL速度，默认10%%")
    parser.add_argument("--placement-descent-speed-percent", type=speed_percent,
                        help="放置最终下降的独立MoveL速度，默认10%%")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true", help="实际移动机械臂")
    mode.add_argument("--save-observation-2", action="store_true", help="只读保存当前关节/法兰；不移动")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--align-only", action="store_true", help="视觉对准后保持，不下降抓取/转移/放置")
    stage.add_argument("--full-cycle", action="store_true", help="完整六步，包含实际抓取和放置")
    parser.add_argument("--from-observation-2", action="store_true", help="跳过盒2准备，仅执行观察位2到对准；必须搭配--align-only")
    args = parser.parse_args(argv)
    if args.save_observation_2:
        if (args.slot or args.align_only or args.full_cycle or args.from_observation_2
                or args.target_slot or args.speed_percent is not None or args.output
                or args.grasp_descent_speed_percent is not None
                or args.placement_descent_speed_percent is not None):
            parser.error("只读保存仅接受 --config/--settings/--observation-2")
    else:
        if args.slot is None or not (args.align_only or args.full_cycle):
            parser.error("请指定盒1槽号，并显式选择 --align-only 或 --full-cycle")
        if args.from_observation_2 and (not args.align_only or args.target_slot):
            parser.error("--from-observation-2 只用于 --align-only，不使用盒2目标")
        if not args.from_observation_2 and args.target_slot is None:
            parser.error("从观察位1开始需要 --target-slot 指定盒2空槽")
        slot_indices(args.slot.upper())
        if args.target_slot:
            slot_indices(args.target_slot.upper())
    config = Config.load(args.config)
    if args.observation_position is not None:
        config = config.with_observation(args.observation_position)
    settings = load_settings(config, args.settings)
    if args.observation_2:
        settings["cycle"]["observation_2_path"] = str(args.observation_2.resolve())
    if args.save_observation_2:
        path = config.path(settings["cycle"]["observation_2_path"])
        capture_observation_pose(config, path, observation_index=2)
        logger.debug(f"[observation-2-saved] {path}")
        return 0
    if args.speed_percent is not None:
        settings["speed_percent"] = settings["coarse_speed_percent"] = args.speed_percent
        settings["cycle"]["speed_percent"] = args.speed_percent
    if args.grasp_descent_speed_percent is not None:
        settings["grasp"]["descent_speed_percent"] = args.grasp_descent_speed_percent
    if args.placement_descent_speed_percent is not None:
        settings["cycle"]["placement_descent_speed_percent"] = args.placement_descent_speed_percent
    slot = args.slot.upper()
    reference = settings["grasp_reference"]
    logger.debug(f"[mouth-detector] method={settings['mouth_detector_method']}; inner boundary; "
          "no outer-rim fallback")
    if "reference_remeasurement" in reference:
        remeasured = reference["reference_remeasurement"]
        logger.debug(f"[grasp-reference-remeasured] saved aligned image: "
              f"{remeasured['original_setpoint_px']} -> {remeasured['remeasured_setpoint_px']}; "
              "original teaching unchanged")
    logger.debug(f"[grasp-reference] status={reference['reference_status']}; "
          f"target_px={reference['setpoint_px']}; flange_z={settings['target_flange_z_m']:.3f}m; "
          f"profile={reference.get('profile', reference['center_profile'])['path']}")
    if not args.align_only and args.output is None:
        root = output_directory("runs", "observation2_cycle", root=config.root,
                                label=f"A{slot}_B{args.target_slot.upper()}")
        root.mkdir(parents=True)
        with record_run(root, task="visual_servo", config={"args": vars(args), "settings": settings}):
            logger.info("本次运行目录 %s", root)
            return _execute(args, config, settings, slot, root / "attempts/attempt_001", episode=root)
    output = args.output or output_directory("tests", "observation2_cycle", root=config.root,
                                            label=f"box1_{slot}_align_only")
    return _execute(args, config, settings, slot, output)


def _execute(args, config, settings, slot, output, *, episode=None):
    logger.debug(f"[mode] {'ALIGN ONLY: no grasp or release' if args.align_only else 'FULL CYCLE: grasp and release'}; "
          f"start={'observation 2' if args.from_observation_2 else 'observation 1'}; "
          f"transit={settings['speed_percent']}%; tracking_approach={settings['grasp']['approach_speed_percent']}%; "
          f"reseed_return={settings['tracking_jaw_switch']['return_speed_percent']}%; "
          f"servo={settings['grasp']['speed_percent']}%; backend=TAPIR")
    logger.debug(f"[descent] grasp={settings['grasp']['descent_speed_percent']}%; "
          f"placement={settings['cycle']['placement_descent_speed_percent']}%; vertical MoveL")

    def interrupted(signum, frame):
        raise KeyboardInterrupt("Operator stopped observation-2 cycle")

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        kwargs = {"from_observation_2": args.from_observation_2, "align_only": args.align_only,
                  "target_slot": args.target_slot.upper() if args.target_slot else None}
        if settings["grasp"]["live_preview"] and not args.no_preview:
            from tube_sorting.visual_servo.interface.grasp_preview import run_with_preview
            result = run_with_preview(run, config, settings, slot, output, **kwargs)
        else:
            result = run(config, settings, slot, output, **kwargs)
    finally:
        signal.signal(signal.SIGTERM, previous)
    if episode is not None:
        atomic_json(episode / "run_report.json", result)
    print(json.dumps(json_value({key: result[key] for key in (
        "status", "output", "phase", "error", "grasp_executed", "placement_executed") if key in result}),
        ensure_ascii=False, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
