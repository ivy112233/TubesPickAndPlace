#!/usr/bin/env python3
"""Fresh central placement alignment, pick and hover, no release."""

import argparse
import json
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tube_sorting.common.workflow.central_settings import central_config, grasp_settings as station_grasp_settings
from tube_sorting.common.recording.paths import output_directory
from tube_sorting.visual_servo.workflow import observation2_cycle
from tube_sorting.common.workflow.central_hover import (
    HOVER_Z_MM, TRANSFER_TILT_DEG, prepare_destination,
)
from tube_sorting.common.workflow.central_heights import GRIP_Z_MM
from tube_sorting.common.workflow.types import slot_indices


def grasp_settings(args) -> tuple:
    from tube_sorting.visual_servo.workflow.grasp_only import validate_settings
    return station_grasp_settings(args, central_config, observation2_cycle.load_settings, validate_settings)


def main(argv=None, *, automatic: dict | None = None) -> int:
    parser = argparse.ArgumentParser(description="中央码空爪预对准、抓取、人工核对净空后持管移至目标上方，不插管、不松爪")
    parser.add_argument("slot", type=str.upper)
    parser.add_argument("destination", type=str.upper)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--observation-run", required=True, type=Path, help="复用抓取观察位2，不继承历史 ROI")
    parser.add_argument("--base-forward-75mm", action="store_true",
                        help="使用底座前移后的观察位 3 和 2，要求匹配的观察位 2 记录")
    parser.add_argument("--center-marker-roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="仅覆盖抓取观察位2的默认中央码区域，不改变全局观察位3")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--hover-z-mm", type=int, default=HOVER_Z_MM, choices=(HOVER_Z_MM,),
                        help="持管转运时的法兰实测高度下限，指令另加到位容差")
    parser.add_argument("--allow-tilt", action="store_true",
                        help=f"抬升后转运中逐渐向外倾斜至 {TRANSFER_TILT_DEG:g}°，按夹持点补偿 XY，仅悬停")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    previous = signal.getsignal(signal.SIGTERM)

    def stop(*_):
        raise KeyboardInterrupt("Operator stopped central hover")

    signal.signal(signal.SIGTERM, stop)
    try:
        slot_indices(args.slot)
        slot_indices(args.destination)
        config, settings, height = grasp_settings(args)
        root = args.output or output_directory("runs", "central_hover", label=f"{args.slot}_to_{args.destination}")
        root = root.resolve()
        root.mkdir(parents=True, exist_ok=False)
        if automatic:
            from tube_sorting.common.workflow.central_auto import check_grasp
            check_grasp(automatic, settings)
            print(f"自动转运 {args.slot} → {args.destination}，空爪启动，输出 {root}")
        else:
            print(f"输出 {root}，起始必须空爪。先预对准盒2 {args.destination}，再抓盒1 {args.slot}。"
                  f"闭爪法兰高度 {GRIP_Z_MM} mm，抬升目标 {height * 1000:g} mm 后暂停，"
                  f"确认后转运，法兰实测下限 {args.hover_z_mm} mm，"
                  f"悬停倾角 {TRANSFER_TILT_DEG if args.allow_tilt else 0:g}°。"
                  "竖直高位不可达时将停在靠近基座的预备位，需另行确认后再下降对中。")
        dest = prepare_destination(root / "destination", args.slot, args.destination,
                                   args.reference, args.hover_z_mm / 1000, args.base_forward_75mm,
                                   **({"automatic": True} if automatic else {}))
        dest.update(tilt_enabled=args.allow_tilt, tcp_offset_flange_m=settings["tcp_offset_flange_m"])
        if automatic:
            from tube_sorting.common.workflow.central_auto import check_destination
            check_destination(automatic, dest)
            if "rack_batch" in automatic:
                from tube_sorting.common.workflow.central_batch import check_previous_pair
                check_previous_pair(root / "destination", args.slot, args.destination)
            dest["automatic"] = automatic
        result = observation2_cycle.run(config, settings, args.slot, root / "pick",
                                        from_observation_2=True, align_only=False,
                                        tracking_method="lk", hover_destination=dest)
        if "hover" in result:
            print(f"高位模式 {result['hover']['hover_mode']}，下一阶段剩余法兰 XY 位移 "
                  f"{result['hover']['remaining_xy_mm']} mm，尚未下降或插管。")
        print(json.dumps({k: result[k] for k in ("status", "phase", "output", "physical_outcome",
                         "grasp_executed", "placement_executed", "release_command_started", "error")
                         if k in result}, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "completed" and result["phase"] == "hover_complete_hold" else 1
    except (ValueError, OSError, KeyError, KeyboardInterrupt) as error:
        print(f"悬停测试停止 {type(error).__name__} {error}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
