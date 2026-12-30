"""PiPER-X B arm teaching with optional guided pickup."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import cv2

from . import panel
from .episode import export, export_session

ROOT = Path(__file__).resolve().parent


def parser():
    cli = argparse.ArgumentParser(prog="./run.sh", description="PiPER-X B 臂 can1 三相机示教，P5 支持自主取盒和空爪自动复位。默认不打开硬件。")
    sub = cli.add_subparsers(dest="command")
    gui = sub.add_parser("gui", help="打开中文操作台，选择操作后才连接设备")
    gui.add_argument("--config", type=Path, help="打开工作台时预选的标定文件")
    demo = sub.add_parser("demo", help="离线合成示范并导出，不打开设备")
    playback = sub.add_parser("replay", help="新版 raw.h5 上位机回放，默认仅离线模拟")
    playback.add_argument("source", type=Path, nargs="?", help="复核成功的新版示教 raw.h5")
    playback.add_argument("--fixture", action="store_true", help="生成两次夹持的离线测试原片")
    playback.add_argument("--task-replay", action="store_true", help="原三相机带夹爪回放，默认 D455 空爪参考")
    playback.add_argument("--speed", type=float, help="时间倍率 0.05–1，参考默认 0.5，带夹爪默认 1")
    playback.add_argument("--output", type=Path, default=ROOT/"sessions", help="输出父目录")
    playback.add_argument("--live", action="store_true", help="实机模式，会控制 B 臂。须在现场再次确认")
    playback.add_argument("--config", type=Path, help="实机必须指定当前工位标定")
    cal = sub.add_parser("calibrate", help="D435i + D455 联合标定与三位置分段遮罩")
    tune = sub.add_parser("tune-mask", help="复用外参，仅读取 D455 RGB 和 can1，另存三位置分段遮罩")
    tune.add_argument("--output", type=Path, required=True, help="新的配置文件路径，不覆盖已有文件")
    live = sub.add_parser("record", help="现场只读，预览后点击开始录制")
    clip = sub.add_parser("mask-video", help="录制未遮罩 D455 原画面和逐帧关节数据，用于标注")
    for cmd in (cal, tune, live, clip):
        cmd.add_argument("--config", type=Path, default=ROOT/"calibration.json")
    for cmd in (demo, live, clip):
        cmd.add_argument("--output", type=Path, default=ROOT/"sessions", help="会话父目录")
    replay = sub.add_parser("review", help="离线复核三路原图与遮罩")
    replay.add_argument("raw", type=Path)
    replay.add_argument("--image", type=Path, help="导出中间帧 JPG，无需图形桌面")
    convert = sub.add_parser("export", help="从成功片段重新导出，不覆盖已有文件")
    convert.add_argument("raw", type=Path)
    convert.add_argument("dest", type=Path, help="新文件，例如 training/episode_0.hdf5")
    convert.add_argument("--clean-d455",type=Path,help="复核后的完整 D455 融合文件")
    mark = sub.add_parser("mark-d455",help="离线标注 SAM 2 提示点")
    seg = sub.add_parser("segment-d455",help="SAM 2.1 视频分割")
    inspect = sub.add_parser("review-d455",help="仅从原片和遮罩生成分割对照视频")
    inspect.add_argument("source",type=Path)
    inspect.add_argument("masks",type=Path)
    inspect.add_argument("dest",type=Path,help="新的 .mp4 文件")
    clean = sub.add_parser("clean-d455",help="按回放姿态匹配并局部替换手部")
    for cmd in (mark,seg,clean):
        cmd.add_argument("source",type=Path)
    mark.add_argument("dest",type=Path)
    mark.add_argument("--frames",required=True,help="逗号分隔的 D455 原帧索引，从 0 开始")
    mark.add_argument("--protect",action="store_true",help="另标注需保护的物体")
    seg.add_argument("prompts",type=Path)
    seg.add_argument("dest",type=Path)
    seg.add_argument("--start",type=int,default=0)
    seg.add_argument("--stop",type=int,help="区间终点，不含该帧")
    seg.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    clean.add_argument("output",type=Path,help="新的结果目录")
    ref = clean.add_mutually_exclusive_group(required=True)
    ref.add_argument("--reference",type=Path,help="匹配的空爪回放 raw.h5")
    ref.add_argument("--still",type=int,help="仅验证静止片段，指定同一原片中的无手帧")
    mode = clean.add_mutually_exclusive_group(required=True)
    mode.add_argument("--masks",type=Path,help="SAM 2.1 分割结果")
    mode.add_argument("--fixture",action="store_true",help="仅对合成示教使用已知手部轮廓")
    clean.add_argument("--preview",type=int,help="指定原帧索引用于四格预览")
    clean.add_argument("--background",type=Path,help="同机位固定空场背景，可选")
    clean.add_argument("--no-video",action="store_true")
    batch = sub.add_parser("export-session", help="批量导出已标记成功的片段，跳过已导出的来源")
    batch.add_argument("session", type=Path, help="一次录制的 record_ 目录")
    batch.add_argument("--output", type=Path, help="训练文件目录，默认使用本次录制的 training 子目录")
    return cli


def load_config(path):
    if not path.is_file():
        raise ValueError("缺少实测标定，请先在机旁运行 ./run.sh calibrate")
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("标定配置须为 JSON 对象")
    # Keep the legacy key for compatible readers. Never offset controller widths.
    config["closed_m"] = 0.0
    return config


def main():
    cli = parser()
    args = cli.parse_args()
    if args.command is None:
        cli.print_help()
        return
    cv2.setNumThreads(1)
    if args.command in ("gui", "calibrate", "tune-mask", "record", "mask-video"):
        from .desktop import run
        run(args, ROOT, load_config)
    elif args.command == "replay":
        if args.fixture == bool(args.source) or (args.live and args.fixture) or args.live != bool(args.config):
            raise ValueError("指定原片或 --fixture 二选一，实机必须同时指定真实原片、--live 和 --config")
        from .replay_plan import make_plan
        session = args.output / datetime.now().strftime("replay_%Y%m%d_%H%M%S_%f")
        if args.fixture:
            from .replay_sim import fixture
            args.source = fixture(session/"source")
        speed = args.speed if args.speed is not None else (1. if args.task_replay else .5)
        plan = make_plan(args.source, speed=speed, live=args.live, reference=not args.task_replay)
        folder = session/"capture"
        print("实机模式" if args.live else "离线模拟",
              "D455 空爪参考" if plan.reference else "三路带夹爪", folder, flush=True)
        if args.live:
            from .replay_live import execute
            result = execute(plan, folder, load_config(args.config))
        else:
            from .replay_sim import simulate
            result = simulate(plan, folder)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print(folder/"raw.h5", folder/"report.json", sep="\n")
    elif args.command == "mark-d455":
        from .d455_segment import mark
        mark(args.source,args.dest,args.frames,args.protect)
        print(args.dest)
    elif args.command == "segment-d455":
        from .d455_segment import segment
        print(segment(args.source,json.loads(args.prompts.read_text()),args.dest,
                      lo=args.start,hi=args.stop,device=args.device))
    elif args.command == "review-d455":
        from .d455_clean import review_masks
        count,total = review_masks(args.source,args.masks,args.dest)
        print(f"分割结果非空 {count}/{total} 帧，已保存至 {args.dest}")
    elif args.command == "clean-d455":
        from .d455_clean import clean
        report = clean(args.source,args.output,reference=args.reference,still=args.still,
                       masks=args.masks,fixture=args.fixture,preview=args.preview,
                       background=args.background,movie=not args.no_video)
        print(f"已处理 {report['frames']} 帧，待复核 {len(report['review'])} 帧")
        print(args.output/"matching_report.json")
    elif args.command == "export":
        print(export(args.raw, args.dest,clean_d455=args.clean_d455))
    elif args.command == "review":
        panel.review(args.raw, args.image)
    elif args.command == "export-session":
        total = 0
        for path in export_session(args.session, args.output):
            print(path, flush=True)
            total += 1
        print(f"本次新增 {total} 个训练文件")
    elif args.command == "demo":
        from .demo import demo
        session = args.output / datetime.now().strftime("demo_%Y%m%d_%H%M%S_%f")
        raw, episode = demo(session)
        panel.review(raw, session/"preview.jpg")
        print(raw, episode, session/"preview.jpg", sep="\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, cv2.error) as exc:
        sys.exit(f"采集工具退出：{exc}")
