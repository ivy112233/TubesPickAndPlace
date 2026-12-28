#!/usr/bin/env python3
"""Resume manually or run a fresh manual or automatic central-rack cycle."""

import argparse
import json
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_central_hover
import run_central_upright
from tube_sorting.common.recording.paths import output_directory
from common.diagnostics.run_record import event, record_run
from tube_sorting.common.recording.storage import atomic_json, json_value
from tube_sorting.common.workflow import central_insert, central_upright
from tube_sorting.common.workflow.central_auto import load_profile
from tube_sorting.common.workflow.config import Config
from tube_sorting.common.workflow.errors import TaskError


def main(argv=None, *, episode_dir: Path | None = None, on_stage=None) -> int:
    parser = argparse.ArgumentParser(description="中央码自动连续插管或手动分步插管、松爪和抬升")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--upright-run", type=Path, help="仅从本次持管下降对中成功的目录继续")
    source.add_argument("--from-grasp", nargs=2, metavar=("SOURCE", "DEST"), help="必须空爪，先预对准再抓取转运")
    parser.add_argument("--observation-run", type=Path, help="完整流程的观察位2记录")
    parser.add_argument("--base-forward-75mm", action="store_true", help="从空爪启动时使用前移后的两个观察位")
    parser.add_argument("--reference", type=Path, help="完整流程的空爪放置示教记录")
    parser.add_argument("--output", type=Path, help="新建的插管输出目录")
    parser.add_argument("--execute", action="store_true", help="实机执行。省略时仅对持管对中记录做离线预检")
    parser.add_argument("--auto", action="store_true", help="从空爪开始单次自动运行，法兰 Z=243 mm 松爪")
    parser.add_argument("--clearance-run", type=Path, help="同一工位、同管型的实测净空 central_upright 目录")
    parser.add_argument("--press", action="store_true", help="自动松爪后指令抬升17 mm，确认实际抬升至少15 mm，闭爪按压至法兰236 mm再退出")
    parser.add_argument("--rack-batch", action="store_true", help="限定五组，同一架体按相对几何估算净空")
    parser.add_argument("--admittance", action="store_true", help="兼容旧五组命令，0.3 N 力控已默认启用，不叠加旧导纳")
    parser.add_argument("--tube-slot", action="store_true", help="固定工位 274 mm 管槽对准及 257 mm 复核")
    args = parser.parse_args(argv)
    if args.tube_slot and not args.rack_batch:
        parser.error("--tube-slot 需要 --auto --rack-batch --press")
    if args.admittance and not args.rack_batch:
        parser.error("--admittance 仅支持 --auto --rack-batch --press")
    if args.rack_batch and not (args.auto and args.press):
        parser.error("--rack-batch 需要 --auto --press")
    if args.press and not args.auto:
        parser.error("--press 仅支持 --auto 完整流程")
    if ((not args.rack_batch and args.auto != bool(args.clearance_run))
            or (args.auto and not (args.from_grasp and args.base_forward_75mm))):
        parser.error("--auto 需要 --from-grasp 和 --base-forward-75mm，单组还需要 --clearance-run")
    if args.from_grasp and not ((args.execute or args.auto) and args.observation_run and args.reference):
        parser.error("--from-grasp 需要 --execute、--observation-run、--reference")
    if args.upright_run and (args.observation_run or args.reference or args.base_forward_75mm):
        parser.error("--upright-run 不接受重新抓取参数")
    if args.execute and not args.auto and not sys.stdin.isatty():
        parser.error("实机插管需要交互终端")
    # A fresh complete cycle owns all three stages. Station recordings provide
    # their own episode and must retain the original hover/upright/insert layout.
    if args.execute and args.from_grasp and episode_dir is None and args.output is None:
        source, target = args.from_grasp
        episode_dir = output_directory("runs", "episodes", label=f"A{source}_B{target}_central")
        args.output = episode_dir / "insert"
        episode_dir.mkdir(parents=True)

        def stage(name):
            event(episode_dir, "stage", name=name)
            if on_stage:
                on_stage(name)

        with record_run(episode_dir, task="visual_servo", config=vars(args)):
            code = _execute(args, args.output, episode_dir, stage)
            atomic_json(episode_dir / "run_report.json", {
                "status": "completed" if code == 0 else "stopped",
                "source": source, "target": target, "return_code": code})
            return code
    out = args.output or output_directory("runs" if args.execute else "tests", "central_insert")
    if out.exists():
        parser.error("输出目录已存在")

    return _execute(args, out, episode_dir, on_stage)


def _execute(args, out, episode_dir, on_stage):
    def stop(*_):
        raise KeyboardInterrupt("Operator stopped insertion")

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        options = {}
        if args.auto:
            args.from_grasp = [slot.upper() for slot in args.from_grasp]
            from tube_sorting.common.workflow.types import slot_indices
            for slot in args.from_grasp:
                slot_indices(slot)
            config = Config.load()
            if args.rack_batch:
                from tube_sorting.common.workflow.central_batch import rack_profile, preflight_rack
                profile = rack_profile(config, args.clearance_run, *args.from_grasp, args.reference)
                print(f"抓取初始开度 {profile['grip_width_m'] * 1000:g} mm，"
                      f"历史悬停参考指令 {profile['reference_grip_width_m'] * 1000:g} mm。")
                if args.tube_slot:
                    from tube_sorting.common.calibration.camera.records import file_reference
                    from tube_sorting.visual_servo.workflow.tube_slot import CAMERA
                    if (not profile.get("loaded_servo") or profile["rack_batch"]["camera_signature"] != CAMERA
                            or json.loads(args.reference.read_text())["camera_signature"] != CAMERA):
                        raise ValueError("管槽联合对准相机或示教不匹配")
                    profile["tube_slot"] = file_reference(args.reference.resolve())
                    print("已启用实验性管槽对准，274 mm 最多一次 XY 修正，257 mm 仅复核。")
                if args.admittance:
                    print("已指定 --admittance，使用默认夹持力闭环，不叠加旧滑移补偿。")
                if not args.execute:
                    preflight_rack(config, profile)
                margin = 1000 * (profile["entry_limit_m"] - profile["entry_z_m"])
                print(f"跨槽净空估算余量 {margin:.3f} mm，尚未扣除本轮闭爪偏差。")
            else:
                profile = load_profile(config, args.clearance_run, args.from_grasp[1], args.reference)
            if "insert_descent_speed_percent" in profile:
                print(f"自动持管插管下降速度 {profile['insert_descent_speed_percent']}%，"
                      f"松爪后抬升、按压和回撤速度 {profile['post_release_speed_percent']}%。")
            if profile.get("loaded_servo"):
                print(f"持管高位 XY 修正上限 {profile['loaded_hover_limit_m'] * 1000:g} mm，"
                      "超过原 1 mm 或配置上限时追加两帧复测。")
            if args.press:
                from tube_sorting.common.workflow.central_auto import preflight_press
                if not args.rack_batch:
                    preflight_press(config, args.clearance_run)
                profile["press"] = True
                print("松爪后指令抬升 17 mm，实升至少 15 mm 后闭爪按压至法兰 Z=236 mm，无轴向力控制。")
            basis = "跨槽估算，固定净空基准" if args.rack_batch else "沿用净空"
            print(f"自动模式 {args.from_grasp}，{basis} {profile['clearance_mm']} mm，"
                  "连续 MoveL 插管至法兰 Z=243 mm，松爪开度 12 mm，无法检测触底或独立支撑。")
            if not args.execute:
                print("仅预检净空基准、法兰松爪高度和参考路径，不连接设备。")
                from tube_sorting.common.workflow.central_auto import check_grasp
                args.center_marker_roi = None
                _, settings, _ = run_central_hover.grasp_settings(args)
                check_grasp(profile, settings)
                print("离线预检通过。实机启动后重新识别占用和对准。")
                return 0
            options["automatic"] = profile
        upright = args.upright_run
        if args.from_grasp:
            label = "_".join(args.from_grasp)
            hover = episode_dir / "hover" if episode_dir else output_directory("runs", "central_hover", label=label)
            upright = episode_dir / "upright" if episode_dir else output_directory("runs", "central_upright", label=label)
            print("完整流程，必须空爪启动。已持管请退出。")
            if not args.auto and input("确认空爪、源槽有管、目标槽空闲且路径无干涉，输入 START 开始：").strip() != "START":
                return 1
            if on_stage:
                on_stage("align_pick_hover")
            if run_central_hover.main([*args.from_grasp, "--execute", "--observation-run",
                                       str(args.observation_run), "--reference", str(args.reference),
                                       "--output", str(hover),
                                       *(["--base-forward-75mm"] if args.base_forward_75mm else [])], **options) != 0:
                return 1
            if args.auto:
                if on_stage:
                    on_stage("upright")
                result = central_upright.run(config, hover, upright, execute=True, **options)
                if result["status"] != "completed":
                    print(f"自动对中停止 {upright} {result.get('error')}", file=sys.stderr)
                    return 1
            elif run_central_upright.main(["--hover-run", str(hover), "--execute", "--output", str(upright)]) != 0:
                return 1
        print(f"对中记录 {upright.resolve()}，插管输出 {out.resolve()}")
        if on_stage:
            on_stage("insert_release_retreat")
        report = central_insert.run(Config.load(), upright, out, execute=args.execute, **options)
        print(json.dumps(json_value({k: v for k, v in report.items() if k != "steps"}),
                         ensure_ascii=False, indent=2))
        if args.rack_batch and not (
                report.get("slot") == args.from_grasp[1]
                and report.get("phase") == "insert_release_press_retreat_complete"
                and report.get("continuous_insertion") and report.get("release_open_verified")
                and report.get("press_executed") and report.get("final_hold", {}).get("requested")
                and not report.get("cleanup")):
            print("本组动作或回撤确认不完整，停止批次", file=sys.stderr)
            return 1
        return 0 if report["status"] == "completed" else 1
    except (ValueError, RuntimeError, KeyError, OSError, TaskError, KeyboardInterrupt, EOFError) as error:
        print(f"停止执行 {type(error).__name__} {error}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
