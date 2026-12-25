#!/usr/bin/env python3
"""Resume only from a measured, previously completed loaded hover."""

import argparse
import json
from pathlib import Path
import signal
import sys

from tube_sorting.common.recording.paths import output_directory
from tube_sorting.common.recording.storage import json_value
from tube_sorting.common.workflow.central_upright import run
from tube_sorting.common.workflow.central_heights import ALIGN_Z_M, XY_ALIGN_Z_M
from tube_sorting.common.workflow.config import Config
from tube_sorting.common.workflow.errors import TaskError


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=(
        f"从持管悬停位下降至法兰 Z={XY_ALIGN_Z_M*1000:g} mm 完成 XY 对中，"
        f"确认后竖直下降至 {ALIGN_Z_M*1000:g} mm，保持夹持，不插管"))
    parser.add_argument("--hover-run", type=Path, required=True, help="已完成的 central_hover 目录，包含 pick 和 destination")
    parser.add_argument("--execute", action="store_true", help="实机执行。省略时仅按历史位姿预检")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or output_directory("runs" if args.execute else "tests", "central_upright")

    def stop(*_):
        raise KeyboardInterrupt("Operator stopped upright approach")

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        print(f"输出 {output.resolve()}。仅在仍处于原持管悬停位时执行，无重新抓取、插管或松爪动作。")
        result = run(Config.load(), args.hover_run.resolve(), output, execute=args.execute)
        print(json.dumps(json_value(result), ensure_ascii=False, indent=2))
        return 0 if result["status"] == "completed" else 1
    except (ValueError, KeyError, OSError, TaskError, KeyboardInterrupt) as error:
        print(f"停止回正 {type(error).__name__} {error}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
