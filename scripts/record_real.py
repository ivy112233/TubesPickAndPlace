#!/usr/bin/env python3
"""一次运行只录制 A 单管抓放或 B 从盒座到白桌。默认仅预检，不驱动机械臂。"""

import argparse
from contextlib import closing, nullcontext
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import signal
import sys
import time
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[1]
TUBE = ROOT / "projects/tube_sorting"
BOX = ROOT / "projects/box_transfer"
sys.path[:0] = [str(p) for p in (ROOT / "scripts", ROOT / "pyAgxArm", ROOT / "projects",
                                 TUBE / "src", TUBE / "scripts", BOX / "src", BOX / "scripts")]

from station_capture import Recording, save_json
from wrist_tube_sorter.hardware import can_binding
from wrist_tube_sorter.hardware.ownership import DeviceLease
from wrist_tube_sorter.hardware.slot_approach import shared_wrist
from wrist_tube_sorter.workflow.config import Config


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("arm", type=str.upper, choices=("A", "B"))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="真机执行一次并录制")
    mode.add_argument("--probe", type=float, metavar="SECONDS", help="只录三路相机并验收，不连接 CAN")
    cli.add_argument("--output", type=Path, default=ROOT / "datasets/real_station", help="每次新建子目录")
    cli.add_argument("--slots", nargs=2, type=str.upper, metavar=("SRC", "DST"), help="A 原五组中的一组，默认 G4 E4")
    cli.add_argument("--tube-slot", action="store_true", help="A 沿用原实验性管槽对准选项")
    cli.add_argument("--side", choices=("left", "right"), help="B 盒座侧，默认 right")
    args = cli.parse_args(argv)
    if args.probe is not None and not (math.isfinite(args.probe) and args.probe > 0):
        cli.error("--probe 需要有限正数")
    if args.arm == "A" and args.side is not None:
        cli.error("--side 仅用于 B")
    if args.arm == "B" and (args.slots or args.tube_slot):
        cli.error("--slots 和 --tube-slot 仅用于 A")
    return args


def camera_specs(arm, config):
    rig = json.loads((ROOT / "projects/teleop/src/oculus_reader/config/camera_rig.json").read_text())
    if arm == "A":
        profile = config["camera"]
        if tuple(profile[k] for k in ("width", "height", "fps")) != (640, 480, 30):
            raise ValueError("腕部标定与录制分辨率不一致")
        controls = {k: profile[k] for k in ("auto_exposure", "exposure", "gain", "warmup_frames")}
        cameras = {"wrist_d435": dict(model="D435", serial=profile["serial"], controls=controls)}
    else:
        cameras = {"wrist_d435i": dict(model="D435i", serial="140122074456")}
    for key in ("side_d415", "global_d455"):
        cameras[key] = dict(model=rig[key]["model"].upper(), serial=rig[key]["serial"])
    return cameras


def verify_cameras(cameras):
    import pyrealsense2 as rs
    devices = {d.get_info(rs.camera_info.serial_number): d.get_info(rs.camera_info.name)
               for d in rs.context().query_devices()}
    for spec in cameras.values():
        model = devices.get(spec["serial"], "").split()
        if not model or model[-1].lower() != spec["model"].lower():
            raise RuntimeError(f"未找到匹配相机 {spec}，已连接 {devices}")


def transport(arm):
    if arm == "A":
        # The calibration channel identifies the profile. USB serial selects the live link.
        return can_binding.tube_transport(Config.load()["arm"]["channel"])
    if arm != "B":
        raise ValueError(f"未知机械臂 {arm}")
    adapters = yaml.safe_load(can_binding.ADAPTERS.read_text())
    serial = adapters["box_transfer"]
    matches = [item for item in can_binding.inventory() if item["serial"] == serial]
    if not serial or serial == adapters["tube_sorting"] or len(matches) != 1:
        raise RuntimeError(f"无法唯一识别 B 的 CAN 适配器 {serial}")
    link = matches[0]
    if (link["operstate"], link["state"], link["bitrate"]) != ("UP", "ERROR-ACTIVE", 1_000_000):
        raise RuntimeError(f"请先激活 B 的 CAN 至 1 Mbit/s {link}")
    return link


def verify_binding(task):
    arm = task["arm"]
    link = transport(arm)
    if link != task["can_transport"] or link["channel"] != task["can_port"]:
        raise RuntimeError(f"机械臂 {arm} 的 CAN 绑定发生变化，停止执行")


def tube_plan(args):
    import run_central_insert
    from wrist_tube_sorter.workflow.central_batch import PAIRS

    source, target = args.slots or PAIRS[0]
    options = ["--from-grasp", source, target, "--base-forward-75mm",
               "--observation-run", str(TUBE / "output/runs/central_grasp/20261214_163754_564884_box1_H8"),
               "--reference", str(TUBE / "output/runs/central_placement/D9_tube_teach_20261213_200923/placement_reference.json"),
               "--auto", "--rack-batch", "--press"]
    if args.tube_slot:
        options.append("--tube-slot")
    if run_central_insert.main(options):
        raise RuntimeError("A 单管离线预检失败")
    settings = yaml.safe_load((TUBE / "config/slot_approach.yaml").read_text())
    task = dict(task="central_insert", options=options, tcp_offset_flange_m=settings["tcp_offset_flange_m"],
                handeye=str(TUBE / settings["handeye_path"]))
    return task


def box_plan(args, cameras):
    import validate_placement as validation
    from tube_box_transfer.motion.tool import TCP_TRANSLATION_M

    options = ["--policy", "act-relative", "--continuous-y-v8c", "--side", args.side or "right",
               "--wrist-serial", cameras["wrist_d435i"]["serial"]]
    if not args.execute:
        validation.main(options)
    return dict(task="placement_validation", options=options, goal_selection="operator_click",
                checkpoint=str(validation.MANUAL_ACT["continuous-y-v8c"][2]),
                tcp_offset_flange_m=list(TCP_TRANSLATION_M))


def run_tube(directory, task, config):
    import run_central_insert

    verify_binding(task)
    shutil.copyfile(task["handeye"], directory / "handeye.json")
    with closing(DeviceLease(config)) as lease, Recording(
            directory, task["selected_cameras"], channel=task["can_port"]) as record:
        with shared_wrist(config, record.live["wrist_d435"], lease, record.check):
            def stage(name):
                verify_binding(task)
                record.stage(name)

            status = run_central_insert.main(
                [*task["options"], "--execute", "--output", str(directory / "insert")],
                episode_dir=directory, on_stage=stage)
            if status:
                raise RuntimeError("A 流程未完成，请检查夹持和现场状态")
            record.check()
            record.stage("retreat_complete")
            record.completed = True


def run_box(directory, task):
    import validate_placement as validation

    record = Recording(directory, task["selected_cameras"], channel=task["can_port"],
                       verify_binding=lambda: verify_binding(task))
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        validation.main([*task["options"], "--execute"], station=record)
    finally:
        signal.signal(signal.SIGTERM, previous)
    report = record.trial_result
    return {"outcome": report["outcome"], "validation": str(record.trial_directory),
            "goal_xyxy_px": report["goal_xyxy_px"], "home": report["home"]["status"],
            "hold_confirmed": report["hold"]["confirmed"]}


def main(argv=None) -> int:
    args = arguments(argv)
    config = Config.load()
    cameras = camera_specs(args.arm, config)
    print("三路 640×480 @ 30 FPS", {k: v["serial"] for k, v in cameras.items()})
    if args.probe:
        task = dict(task="camera_probe", seconds=args.probe)
    else:
        task = tube_plan(args) if args.arm == "A" else box_plan(args, cameras)
        if not args.execute:
            print("预检通过，未连接机械臂。")
            return 0
        link = transport(args.arm)
        task.update(can_transport=link, can_port=link["channel"])
        print(f"机械臂 {args.arm} · 控制与录制共用 {link['channel']} · USB {link['usb']} · "
              f"适配器序列号 {link['serial']}", flush=True)
    verify_cameras(cameras)
    root = args.output.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    print(f"可用空间 {free / 1024**3:.2f} GiB")
    if free < 1024**3:
        raise RuntimeError("录制前请至少留出 1 GiB 空间或用 --output 指定其他磁盘")
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    directory = root / f"{stamp}_{args.arm}_{task['task']}"
    directory.mkdir()
    print(f"本次数据 {directory}", flush=True)
    task.update(arm=args.arm, selected_cameras=cameras, cameras=dict.fromkeys(cameras, True),
                rgb_profile="640x480x30", output_dir=str(directory))
    save_json(directory / "episode.json", task)
    result = {"outcome": "interrupted"}
    save_json(directory / "result.json", result)
    try:
        if args.probe:
            lease = closing(DeviceLease(config)) if args.arm == "A" else nullcontext()
            with lease, Recording(directory, cameras) as record:
                end = time.monotonic() + args.probe
                while time.monotonic() < end:
                    record.check()
                    time.sleep(.05)
                record.completed = True
            result.update(outcome="camera_probe")
        elif args.arm == "A":
            run_tube(directory, task, config)
            result.update(outcome="completed", seating_verified=False)
        else:
            result.update(run_box(directory, task))
    except BaseException as exc:
        result["error"] = repr(exc)
        raise
    finally:
        save_json(directory / "result.json", result)
    print(f"录制完成 {directory}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        sys.exit(f"未完成 · {type(error).__name__} {error}")
