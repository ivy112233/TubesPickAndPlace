"""Explicit hardware grasp or camera/CAN-free observation and image replay."""

import argparse
import json
import math
from pathlib import Path
import signal
import time

import cv2

from tube_sorting.common.vision.grasp.inner_rim import InnerRimCenter as RimCenter
from tube_sorting.common.recording.paths import output_directory
from tube_sorting.common.recording.storage import atomic_json, json_value
from tube_sorting.common.workflow.config import Config, DEFAULT_ROOT
from ..workflow.grasp_only import GraspEvidence, load_settings, run
from tube_sorting.common.workflow.types import Frame, slot_indices

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


def speed_percent(value):
    """Reject invalid motion speeds before allocating any devices."""
    try:
        speed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("速度必须是1～100的整数") from None
    if not 1 <= speed <= 100:
        raise argparse.ArgumentTypeError("速度必须是1～100的整数")
    return speed


def final_width_mm(value):
    try:
        width = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("最终夹爪开度必须为(0,70]毫米") from None
    if not math.isfinite(width) or not 0 < width <= 70:
        raise argparse.ArgumentTypeError("最终夹爪开度必须为(0,70]毫米")
    return width


def replay_image(config, settings, image_path, hint, pitch, output):
    """Inspect the classical detector without loading TAPIR or any devices."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    image = cv2.imread(str(image_path))
    if image is None or image.shape != (480, 640, 3):
        raise ValueError("Replay requires an original 640x480 color image")
    frame = Frame("wrist", str(config["camera"]["serial"]), 1, time.monotonic(), image)
    estimator, evidence = RimCenter(settings["detector"]), GraspEvidence(output, settings)
    result = {"status": "failed", "mode": "image_replay", "output": str(output),
              "hardware_operated": False, "image": str(Path(image_path).resolve())}
    try:
        center = estimator.estimate(frame, hint, pitch)
        result.update(status="replay_completed", center_px=center.center_px,
                      confidence=center.confidence,
                      target_overlay=evidence.save(frame, center.diagnostics, "image"))
    except Exception as error:
        result["error"] = str(error)
        if estimator.last_diagnostics is not None:
            result["failure_overlay"] = evidence.save(*estimator.last_diagnostics, "failure")
    finally:
        evidence.close()
        atomic_json(output / "run_report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="盒1抓取：V4观察/PnP粗定位 → V1.6跟踪 → V4口沿检测与PD视觉伺服 → 抓取")
    parser.add_argument("slot", nargs="?", help="盒1有管槽号，例如 E3")
    parser.add_argument("--config", type=Path, help="V4 run_profile.yaml")
    parser.add_argument("--settings", type=Path, default=DEFAULT_ROOT / "config/grasp_only.yaml")
    parser.add_argument("--output", type=Path, help="本次新输出目录")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true", help="实际连接并移动机械臂")
    mode.add_argument("--replay-observation", type=Path, help="离线复用已保存双码观察，检查源目标/中心/粗路径")
    mode.add_argument("--replay-image", type=Path, help="仅离线检测一张640x480原图")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--observe-only", action="store_true", help="停在观察位，保存占用和源管中心，不接近")
    stage.add_argument("--align-only", action="store_true", help="完成13mm开度的XY对准后结束，不下降/抓取")
    stage.add_argument("--tracking-only", action="store_true", help="V1.6架体/LK跟踪到V4粗位置，设置最终开度后结束，不进入视觉伺服")
    parser.add_argument("--final-gripper-width-mm", type=final_width_mm, metavar="MM",
                        help="--tracking-only到粗位置后的指定开度，默认40mm，范围(0,70]")
    stage.add_argument("--project-only", action="store_true", help="按PnP粗位置接近至法兰Z=0.195，再用实际法兰反馈投影架体系Z=15mm试管顶部中心；不跟踪/伺服/抓取")
    parser.add_argument("--hint", type=float, nargs=2, metavar=("U", "V"), help="单图回放的原图预测中心")
    parser.add_argument("--pitch", type=float, help="单图回放的局部槽距，单位像素")
    parser.add_argument("--no-preview", action="store_true", help="关闭实机实时窗口；终端Ctrl+C停止")
    parser.add_argument("--approach-speed-percent", "--speed-percent", type=speed_percent,
                        metavar="PERCENT", help="覆盖跟踪接近速度：MoveJ到高位和低位均使用此百分比（1～100，默认各5）；其他阶段保持配置")
    args = parser.parse_args(argv)
    if args.final_gripper_width_mm is not None and not args.tracking_only:
        parser.error("--final-gripper-width-mm只用于--tracking-only")
    if args.replay_image is not None:
        if args.hint is None or args.pitch is None or args.observe_only or args.align_only or args.tracking_only or args.project_only:
            parser.error("单图回放需要 --hint U V --pitch PX，不能选择运动阶段")
    elif args.slot is None or args.hint is not None or args.pitch is not None:
        parser.error("请指定盒1槽号；--hint/--pitch只用于单图回放")
    if args.align_only and not args.execute:
        parser.error("--align-only需要--execute；观察回放没有到位连续图像")
    slot = args.slot.upper() if args.slot else None
    if slot is not None:
        slot_indices(slot)
    config = Config.load(args.config)
    settings = load_settings(config, args.settings)
    if args.final_gripper_width_mm is not None:
        settings["tracking_jaw_switch"]["final_width_m"] = args.final_gripper_width_mm / 1000.
    if args.approach_speed_percent is not None:
        settings["grasp"]["high_speed_percent"] = args.approach_speed_percent
        settings["grasp"]["approach_speed_percent"] = args.approach_speed_percent
    g = settings["grasp"]
    if args.tracking_only:
        logger.debug("[grasp-mode] V1.6 tracking only; retain V4 observation/PnP coarse target; stop before XY servo/grasp")
    if args.project_only:
        logger.debug("[grasp-mode] PnP approach + measured-flange Z=15mm mouth projection; no TAPIR/ellipse/XY servo/grasp")
    if not (args.tracking_only or args.project_only or args.observe_only or args.replay_image):
        logger.debug("[grasp-mode] V1.6 tracking approach -> V4 measured mouth detection "
              "at coarse arrival -> XY servo" + ("; stop before pick" if args.align_only else " -> pick and lift"))
    logger.debug(f"[grasp-speed] high MoveJ={g['high_speed_percent']}% "
          f"approach EAIK+MoveJ={g['approach_speed_percent']}% "
          f"XY servo={g['speed_percent']}% final descent={g['descent_speed_percent']}% "
          f"lift={g['lift_speed_percent']}%")
    output = args.output or output_directory(
        "runs" if args.execute else "tests", "grasp_only", root=config.root,
        label=f"box1_{slot or 'image'}_{'execute' if args.execute else 'replay'}")

    def interrupted(signum, frame):
        del signum, frame
        raise KeyboardInterrupt("Operator terminated grasp")

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        if args.replay_image is not None:
            result = replay_image(config, settings, args.replay_image, args.hint, args.pitch, output)
        elif args.execute and settings["grasp"]["live_preview"] and not args.no_preview:
            from .grasp_preview import run_with_preview
            result = run_with_preview(run, config, settings, slot, output,
                                      observe_only=args.observe_only, align_only=args.align_only,
                                      tracking_only=args.tracking_only, project_only=args.project_only)
        else:
            result = run(config, settings, slot, output, replay_observation=args.replay_observation,
                         observe_only=args.observe_only, align_only=args.align_only,
                         tracking_only=args.tracking_only, project_only=args.project_only)
    finally:
        signal.signal(signal.SIGTERM, previous)
    summary = {key: result[key] for key in (
        "status", "mode", "slot", "output", "phase", "hardware_operated", "error",
        "target_overlay", "failure_overlay", "center_px", "physical_outcome") if key in result}
    if isinstance(summary.get("error"), dict):
        summary["error"] = {key: summary["error"][key] for key in
                            ("category", "code", "phase", "message") if key in summary["error"]}
    print(json.dumps(json_value(summary), ensure_ascii=False, indent=2))
    return 0 if result["status"] in {"completed", "replay_completed"} else 130 if result["status"] == "interrupted" else 2
