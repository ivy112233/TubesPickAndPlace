#!/usr/bin/env python3
"""Replay human-labelled MoveJ torque trials; never connect hardware."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

V4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V4.parent))

from tube_sorting.common.recording.insertion_calibration import calibrate
from tube_sorting.common.recording.storage import atomic_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="根据人工确认的正常/受阻MoveJ数据离线标定J3阈值")
    parser.add_argument("sessions", type=Path, nargs="+", help="包含session.json的采集目录，可提供多次同配置采集")
    parser.add_argument("--output", type=Path, help="新建报告目录；不覆盖已有目录")
    args = parser.parse_args(argv)
    try:
        report = calibrate(args.sessions)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    output = args.output or V4 / "experiments/obstruction_calibration" / datetime.now(
        ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "calibration.json", report)
    print(json.dumps({"thresholds_nm": report["thresholds_nm"], "replay": report["replay"]},
                     ensure_ascii=False, indent=2))
    print("以上为标定数据回放结果，尚未独立验证；原始数据未修改。")
    print(f"结果：{output / 'calibration.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
