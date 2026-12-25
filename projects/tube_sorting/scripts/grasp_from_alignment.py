#!/usr/bin/env python3
"""Continue at the current aligned pose: descend, grip, lift, then hold."""

import argparse
import json
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tube_sorting.common.recording.paths import output_directory
from tube_sorting.common.workflow.config import Config
from tube_sorting.visual_servo.workflow.grasp_from_alignment import load_alignment, run
from tube_sorting.visual_servo.workflow.observation2_cycle import load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="从当前已对准姿态下降16mm、闭爪抓取、抬升30mm后保持；不返回观察位/不放置")
    parser.add_argument("--aligned-run", required=True, type=Path, help="成功的观察位2 align-only 运行目录")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true", help="实际下降、抓取及抬升")
    mode.add_argument("--check-only", action="store_true", help="仅检查保存记录，不连接硬件或确认当前实物状态")
    args = parser.parse_args()
    config = Config.load(args.config)
    settings = load_settings(config, config.path("config/observation2_cycle.yaml"))
    alignment = load_alignment(args.aligned_run, settings)
    if args.check_only:
        print(json.dumps({"status": "source_validated", "slot": alignment["slot"],
                          "hardware_operated": False, "current_pose_verified": False,
                          "descent_mm": settings["grasp"]["descent_m"] * 1000,
                          "grip_width_mm": settings["grasp"]["grip_width_m"] * 1000,
                          "lift_mm": settings["grasp"]["lift_m"] * 1000}, ensure_ascii=False, indent=2))
        return 0
    output = args.output or output_directory("runs", "grasp_from_alignment", root=config.root,
                                            label=f"box1_{alignment['slot']}")
    previous = signal.getsignal(signal.SIGTERM)
    def terminate(signum, frame):
        raise KeyboardInterrupt("Operator stopped grasp")
    signal.signal(signal.SIGTERM, terminate)
    try:
        report = run(config, settings, alignment, output)
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(json.dumps({key: report.get(key) for key in (
        "status", "phase", "output", "error", "grasp_executed", "placement_executed")}, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
