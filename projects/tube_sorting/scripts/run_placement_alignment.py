#!/usr/bin/env python3
"""Run placement observation, approach and the shared visual servo, then hold."""

import argparse
import json
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tube_sorting.visual_servo.interface.grasp_cli import speed_percent
from tube_sorting.common.recording.paths import output_directory
from tube_sorting.common.workflow.config import Config, DEFAULT_ROOT
from tube_sorting.visual_servo.workflow.observation2_cycle import load_settings, run as run_cycle
from tube_sorting.common.workflow.types import slot_indices


def run(config, settings, slot, output, *, devices_factory=None,
        observe_only=False, replay_observation=None):
    """Execute exactly the main cycle's destination prefix and stop there."""
    if observe_only or replay_observation is not None:
        raise ValueError("Placement alignment test requires the live cycle prefix")
    return run_cycle(config, settings, slot, output, target_slot=slot,
                     align_only=True, placement_only=True, tracking_method="lk",
                     devices_factory=devices_factory)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="放置伺服测试：观察定位 → 空槽粗接近 → 放置视觉伺服 → 原位保持")
    parser.add_argument("slot", help="盒2目标空槽，例如 F3")
    parser.add_argument("--execute", action="store_true", required=True,
                        help="实际移动机械臂，对齐后停止")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--settings", type=Path,
                        default=DEFAULT_ROOT / "config/observation2_cycle.yaml")
    parser.add_argument("--observation-position", choices=("1", "3"),
                        help="选择观察位；默认沿用当前主程序配置")
    parser.add_argument("--speed-percent", type=speed_percent, default=10,
                        help="观察位和粗接近速度，默认10%%")
    parser.add_argument("--servo-speed-percent", type=speed_percent,
                        help="覆盖XY伺服速度，默认沿用放置配置")
    parser.add_argument("--output", type=Path, help="保存证据的新目录，不可已存在")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args(argv)
    slot = args.slot.upper()
    slot_indices(slot)
    config = Config.load(args.config)
    if args.observation_position is not None:
        config = config.with_observation(args.observation_position)
    settings = load_settings(config, args.settings, insertion_teaching=True)
    settings["speed_percent"] = settings["coarse_speed_percent"] = args.speed_percent
    settings["cycle"]["speed_percent"] = args.speed_percent
    if args.servo_speed_percent is not None:
        settings["placement_servo_speed_percent"] = args.servo_speed_percent
    from tube_sorting.common.workflow.slot_approach_common import load_settings as load_placement_settings
    placement = load_placement_settings(config.path(settings["cycle"]["placement_settings_path"]))
    output = args.output or output_directory(
        "runs", "diagnostics", root=config.root, label=f"box2_{slot}_placement_alignment")
    print(f"放置伺服测试 {slot}：接近 {args.speed_percent}%，"
          f"XY伺服 {settings.get('placement_servo_speed_percent', placement['servo']['speed_percent'])}%，"
          f"验收阈值 {placement['servo']['tolerance_px']:g}px；对齐后原位保持。")

    def interrupted(signum, frame):
        raise KeyboardInterrupt("Operator stopped placement alignment test")

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        if placement["servo"].get("live_preview", False) and not args.no_preview:
            from tube_sorting.visual_servo.interface.servo_preview import run_with_preview
            from tube_sorting.common.hardware.grasp_only import GraspDevices
            result = run_with_preview(run, config, settings, slot, output,
                                      devices_class=GraspDevices)
        else:
            result = run(config, settings, slot, output)
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(json.dumps({key: result[key] for key in (
        "status", "output", "phase", "error", "aligned_pose", "servo_report")
        if key in result}, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
