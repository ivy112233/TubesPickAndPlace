#!/usr/bin/env python3
"""Run the main cycle's LK approach and two-stage grasp alignment, then hold."""

import argparse
import json
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tube_sorting.visual_servo.interface.grasp_cli import speed_percent
from tube_sorting.common.recording.paths import output_directory
from tube_sorting.common.workflow.config import Config, DEFAULT_ROOT
from tube_sorting.visual_servo.workflow.observation2_cycle import load_settings, run
from tube_sorting.common.workflow.types import slot_indices


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="主程序抓取测试：观察位2 → LK跟踪接近 → 粗对齐 → 精对齐 → 原位保持")
    parser.add_argument("slot", help="盒1有管槽位，例如 K1")
    parser.add_argument("--execute", action="store_true", required=True,
                        help="实际移动机械臂，到精对齐结束即停止")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--settings", type=Path,
                        default=DEFAULT_ROOT / "config/observation2_cycle.yaml")
    parser.add_argument("--output", type=Path, help="保存证据的新目录，不可已存在")
    parser.add_argument("--tracking-speed-percent", type=speed_percent,
                        help="覆盖两段跟踪接近速度；默认沿用主程序配置")
    parser.add_argument("--no-preview", action="store_true", help="关闭实时预览窗口")
    args = parser.parse_args(argv)
    slot = args.slot.upper()
    slot_indices(slot)
    config = Config.load(args.config)
    settings = load_settings(config, args.settings, insertion_teaching=True)
    if args.tracking_speed_percent is not None:
        settings["grasp"].update(high_speed_percent=args.tracking_speed_percent,
                                  approach_speed_percent=args.tracking_speed_percent)
    output = args.output or output_directory(
        "runs", "diagnostics", root=config.root, label=f"box1_{slot}_grasp_alignment")
    print(f"测试 {slot}：LK跟踪接近速度 "
          f"{settings['grasp']['high_speed_percent']}% / "
          f"{settings['grasp']['approach_speed_percent']}%；"
          f"粗对齐 {settings['grasp']['prealignment_tolerance_px']:g}px，"
          f"精对齐 {settings['grasp']['tolerance_px']:g}px，"
          f"精对齐开度 {settings['grasp']['align_width_m'] * 1000:g}mm。")
    print("自动移动到保存的观察位2；对准后原位保持。")

    def interrupted(signum, frame):
        raise KeyboardInterrupt("Operator stopped grasp alignment test")

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        kwargs = dict(from_observation_2=True, align_only=True, tracking_method="lk")
        if settings["grasp"]["live_preview"] and not args.no_preview:
            from tube_sorting.visual_servo.interface.grasp_preview import run_with_preview
            result = run_with_preview(run, config, settings, slot, output, **kwargs)
        else:
            result = run(config, settings, slot, output, **kwargs)
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(json.dumps({key: result[key] for key in (
        "status", "output", "phase", "error", "grasp_executed", "placement_executed")
        if key in result}, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
