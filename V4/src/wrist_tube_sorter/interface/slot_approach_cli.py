"""Offline replay or physical approach followed by lower-boundary detection."""

import argparse
import json
from pathlib import Path
import signal

from ..workflow.config import Config, DEFAULT_ROOT
from ..workflow.slot_approach import load_settings, run
from ..workflow.types import slot_indices
from ..recording.paths import output_directory

from wrist_tube_sorter.terminal_logging import get_logger

logger = get_logger(__name__)


def show_target(path, *, projection_only=False):
    """Show the saved snapshot after camera/CAN cleanup; no device access."""
    import tkinter as tk

    window = tk.Tk()
    try:
        window.title("V4 槽面Z=0中心投影— Esc/Q 关闭" if projection_only else "V4 放置伺服结果— Esc/Q 关闭")
        image = tk.PhotoImage(file=str(path))
        tk.Label(window, image=image).pack()
        tk.Label(window, text=("黄色十字=所选槽位在架体Z=0平面的中心预测；不是管口顶部，也不是边界检测点"
                               if projection_only else
                               "绿=检测下边界中点；黄=夹爪中心；红=示教期望点；以报告对准状态为准")).pack()
        for key in ("<Escape>", "q", "Q"):
            window.bind(key, lambda event: window.destroy())
        window.mainloop()
    finally:
        try:
            window.destroy()
        except tk.TclError:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description="双码双盒观察、目标槽 TCP 粗接近与到位下边界中点检测")
    parser.add_argument("target_slot", nargs="?", help="目标槽，例如 F3；单参数模式会实际运动并显示检测图")
    parser.add_argument("--slot", help="盒 2 空槽号，例如 F3")
    parser.add_argument("--config", type=Path, help="V4 run_profile.yaml")
    parser.add_argument("--settings", type=Path, default=DEFAULT_ROOT / "config/slot_approach.yaml")
    parser.add_argument("--output", type=Path, help="新结果目录；省略时按北京时间自动命名")
    parser.add_argument("--observe-only", action="store_true",
                        help="移动到观察位后只采图、双码 PnP、输出两层投影点；保持观察位")
    parser.add_argument("--coarse-only", action="store_true",
                        help="到指定槽的粗位置后，只采图投影槽面Z=0中心；跳过检测、伺服、人工装配流程")
    parser.add_argument("--show-target", action="store_true", help="结束并释放设备后弹窗显示到位标记图")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="连接设备并执行实际运动")
    mode.add_argument("--replay-observation", type=Path,
                      help="离线处理已有观察目录并检查路径，不连接相机或 CAN")
    args = parser.parse_args(argv)
    if args.target_slot is not None:
        if args.slot is not None or args.observe_only or args.replay_observation is not None:
            parser.error("位置槽号只用于实机接近；不要与 --slot、--observe-only 或回放混用")
        args.slot, args.execute, args.show_target = args.target_slot, True, True
    if not args.execute and args.replay_observation is None:
        parser.error("请提供目标槽号（实机运行），或显式选择 --execute / --replay-observation")
    if args.coarse_only and (args.observe_only or args.replay_observation is not None):
        parser.error("--coarse-only 需要实机目标槽接近，不能与 --observe-only 或回放混用")
    config = Config.load(args.config)
    settings = load_settings(args.settings)
    if args.slot is None and not args.observe_only:
        parser.error("接近目标时需要 --slot；仅观察请使用 --observe-only")
    slot = args.slot.upper() if args.slot is not None else None
    if slot is not None:
        slot_indices(slot)
    mode_name = "execute" if args.execute else "replay"
    operation = "observation" if args.observe_only else f"box2_{slot}"
    if args.coarse_only:
        operation += "_coarse_projection"
    output = args.output or output_directory(
        "runs" if args.execute else "tests", "slot_approach", root=config.root,
        label=f"{operation}_{mode_name}")

    def interrupted(signum, frame):
        del signum, frame
        raise KeyboardInterrupt("terminated by operator")

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        if args.execute and settings.get("servo", {}).get("live_preview", False):
            from .servo_preview import run_with_preview
            kwargs = {"observe_only": args.observe_only}
            if args.coarse_only:
                kwargs["coarse_only"] = True
            result = run_with_preview(run, config, settings, slot, output, **kwargs)
        else:
            kwargs = {"replay_observation": args.replay_observation, "observe_only": args.observe_only}
            if args.coarse_only:
                kwargs["coarse_only"] = True
            result = run(config, settings, slot, output, **kwargs)
    finally:
        signal.signal(signal.SIGTERM, previous)
    summary = {key: result[key] for key in ("status", "mode", "slot", "output", "phase")}
    for key in ("operation", "projection", "projection_overlays", "projection_only", "rack_pose", "target", "error", "arrival", "target_projection", "target_overlay", "target_boundary", "servo_reference", "servo_report", "aligned_pose", "placement_demo", "failure_hold", "cleanup"):
        if key in result:
            summary[key] = result[key]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.show_target and "target_overlay" in result:
        try:
            if args.coarse_only:
                show_target(Path(result["target_overlay"]["path"]), projection_only=True)
            else:
                show_target(Path(result["target_overlay"]["path"]))
        except Exception as error:
            logger.error(f"无法打开图像窗口：{error}；标记图已保存在 {result['target_overlay']['path']}")
    return (0 if result["status"] in ("completed", "replay_completed")
            else 130 if result["status"] == "interrupted" else 2)
