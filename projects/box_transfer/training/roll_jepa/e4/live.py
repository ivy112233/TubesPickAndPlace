"""CPU-only comparison of E2 and E4 refits on the two original E0 failure traces."""
import argparse
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import torch

from common.diagnostics import configure_logging
from .. import e1_live as fixed
from ..e3 import live as previous
from ..inference import ReplayPolicy
from ..prepare import PROJECT, sha256
from .features import geometry
from .tracker import Tracker

MODELS = ("E2", "E4-A", "E4-B", "E4-C")
FIELDS = previous.FIELDS
BOX_FIELDS = ("task", "tick", "target_x0", "target_y0", "target_x1", "target_y1",
              "current_x0", "current_y0", "current_x1", "current_y1",
              "confidence", "age", "valid", "remaining", "speed", "speed_valid")
WINDOWS = {"place": {"near_goal": (1092, 1127), "reversal": (1092, 1168)},
           "pick": {"push_out": (720, 886), "stalled": (1633, 2056)}}


def track_pngs(path, length, tracker):
    """Read original marked 640×480 BGR frames in order, independently of policy resizing."""
    tracks = np.empty((length, 6), np.float32)
    count = 0
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for tick, png in db.execute("SELECT tick, d455_png FROM ticks ORDER BY tick"):
            if tick != count or tick >= length:
                raise ValueError(f"Unexpected D455 tick {tick}")
            bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape != (480, 640, 3):
                raise ValueError(f"Invalid D455 frame at tick {tick}")
            sample = tracker.step(bgr)
            if np.shape(sample) != (6,) or not np.isfinite(sample).all():
                raise ValueError(f"Invalid D455 track at tick {tick}")
            tracks[tick] = sample
            count += 1
    if count != length:
        raise ValueError("Incomplete D455 trace")
    return tracks


def box_window(geo, speed_valid, start, stop):
    """Report observations only. A missing box with zero features is not a successful stop."""
    confidence = geo["confidence"]
    if not 0 <= start < stop <= len(confidence):
        raise ValueError("Truncated box window")
    ids = np.flatnonzero(confidence[start:stop] > 0) + start
    remaining = geo["remaining"][ids]
    speeds = geo["speed"][start:stop][speed_valid[start:stop]]
    return dict(ticks=[start, stop], frames=stop-start, valid_frames=len(ids),
                coverage=len(ids)/(stop-start), max_age=int(geo["age"][start:stop].max()),
                first_valid_tick=int(ids[0]) if len(ids) else None,
                last_valid_tick=int(ids[-1]) if len(ids) else None,
                first_remaining_px=float(remaining[0]) if len(ids) else None,
                last_remaining_px=float(remaining[-1]) if len(ids) else None,
                mean_remaining_px=float(remaining.mean(dtype=float)) if len(ids) else None,
                speed_frames=len(speeds), mean_speed_px_tick=float(speeds.mean(dtype=float)) if len(speeds) else None)


def box_report(task, geo, n):
    for key in ("target", "current", "confidence", "age", "remaining", "speed"):
        shape = (n, 4) if key in ("current", "target") else (n,)
        if np.shape(geo[key]) != shape or not np.isfinite(geo[key]).all():
            raise ValueError(f"Invalid D455 geometry field: {key}")
    windows = {"all": (0, n), **WINDOWS[task]}
    valid = geo["confidence"] > 0
    speed_valid = np.zeros(n, dtype=bool)
    if n >= 5:
        speed_valid[4:] = np.lib.stride_tricks.sliding_window_view(valid, 5).all(1)
    stats = {name: box_window(geo, speed_valid, *span) for name, span in windows.items()}
    rows = [(task, t, *geo["target"][t], *geo["current"][t], geo["confidence"][t],
             geo["age"][t], int(valid[t]), geo["remaining"][t], geo["speed"][t], int(speed_valid[t]))
            for t in range(n)]
    return stats, rows


@torch.inference_mode()
def replay(task, run, design, history, expected, hashes):
    from .policy import Replay, check_pair

    suffix = Path(task) / "full50_42/policy.pt"
    paths = {"E2": previous.E2 / "models" / suffix}
    paths.update({name: run / "models" / name / suffix for name in MODELS[1:]})
    report = {name + "_sha256": sha256(path) for name, path in paths.items()}
    if report["E2_sha256"] != history["E2_sha256"]:
        raise ValueError("E2 full refit changed")
    models = {name: (ReplayPolicy if name == "E2" else Replay)(path, task, "cpu")
              for name, path in paths.items()}
    for name, model in models.items():
        cfg = model.config
        if (cfg["experiment"] != name or cfg["variant"] != "full50" or cfg["seed"] != 42
                or cfg["steps"] != 4000 or cfg["train_trials"] != list(range(1, 51))
                or cfg["validation_trials"] or cfg["events_sha256"] != hashes[f"events/{task}/full50.json"]
                or cfg["design_sha256"] != (hashes["design.json"] if name == "E2" else design)):
            raise ValueError(f"Unexpected full50_42 protocol: {name}")
        if name != "E2":
            check_pair(models["E2"], model)
            if cfg["e2_sha256"] != report["E2_sha256"]:
                raise ValueError(f"{name} used a different E2 baseline")
    features, states, xyz, _, _, info = fixed.observations(task, models["E2"])
    if any(value != history["trace"][key] for key, value in info.items()):
        raise ValueError("E0 observations or prompt changed since E2")
    report["trace"] = info
    path = PROJECT / "output" / info["record"] / "act_trace.sqlite3"
    prompt = info["goal_xyxy_px"]
    tracks = track_pngs(path, len(states), Tracker(task, prompt))
    geo = geometry(task, prompt, tracks)
    report["boxes"], boxes = box_report(task, geo, len(states))
    rows = []
    for name, model in models.items():
        x = states if name == "E2" else model.augment(states, geo)
        pred = fixed.predict(model, features, x)
        baseline = (history["E2"], expected) if name == "E2" else None
        report[name], records = previous.diagnose(task, name, xyz, pred, baseline)
        rows.extend(records)
    return report, rows, boxes


def markdown(report):
    def tick(value):
        return str(value) if value is not None else "未检出"

    def metric(value):
        return f"{value:+.3f}" if value is not None else "缺测"

    lines = [
        "# E4 与 E2 全量模型的历史记录重放", "",
        "每任务固定一条已知 E0 失败记录。核验双图、提示框、实测反馈和 E2 原回放逐拍数值。"
        "各模型使用 50 条示范重训，种子 42。首步与第 16 步来自当前动作块，集成目标使用历史 16 个动作块，"
        "按各自观测时的实测 TCP 对齐。相对当拍 TCP 的指令偏移以 mm 计，不能跨拍累加。", "",
        "## 放盒", "",
        "在 [1092,1127) 统计向前的 ΔY。正部均值先把负值置零，再除以全部 35 拍。"
        "在 [1092,1168) 查找首次连续 5 拍集成 ΔY ≤ 0 的起点。", "",
        "| 模型 | 首步均值 | 第 16 步均值 | 首步正向 | 集成均值 | 集成正部均值 | 集成正向 | 持续停止首拍 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in MODELS:
        p = report["place"][name]
        w = p["near_goal"]
        lines.append(f"| {name} | {w['first_mean_mm']:+.3f} | {w['last_mean_mm']:+.3f} | "
                     f"{w['first_positive']}/35 | {w['ensemble_mean_mm']:+.3f} | "
                     f"{w['ensemble_positive_mean_mm']:.3f} | {w['ensemble_positive']}/35 | "
                     f"{tick(p['first_five_nonpositive'])} |")
    lines += [
        "", "## 取盒", "",
        "反推 ΔZ 为 [720,886) 的集成均值，正值向上。其余项目统计翻落且人工复位后的 [1633,2056)。"
        "伸爪信号取首次连续 3 拍集成 ΔY > 1 mm 的首拍，开度为集成绝对目标。", "",
        "| 模型 | 反推 ΔZ | 首步 ΔY | 第 16 步 ΔY | 首步正向 | 集成 ΔY | 超过 1 mm | 伸爪信号首拍 | 开度 < 70 mm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in MODELS:
        p = report["pick"][name]
        w = p["stalled"]
        lines.append(f"| {name} | {p['push_out']['ensemble_mean_mm']:+.3f} | {w['first_mean_mm']:+.3f} | "
                     f"{w['last_mean_mm']:+.3f} | {w['first_positive']}/423 | {w['ensemble_mean_mm']:+.3f} | "
                     f"{w['ensemble_over_1mm']}/423 | {tick(w['first_three_over_1mm'])} | {w['width_under_70mm']}/423 |")
    lines += [
        "", "## D455 框的可用性", "",
        "原始 640×480 已画绿框的 D455 图像按时序跟踪。放盒用当前框左缘减目标左缘，取盒用目标右缘减当前右缘。"
        "正值表示沿推向尚有余量。框统计只含 confidence > 0 的帧。速度沿推向为正，"
        "仅当本拍与过去 4 拍均可见时纳入均速统计，逐拍标记为 speed_valid。"
        "失效时坐标可能沿用旧值，CSV 中的零余量和零速度不能解读为到位或静止。首末值取本窗第一和最后一个有效观测。", "",
        "| 窗口 | 有效拍 | 覆盖率 | 首个余量 px | 末个余量 px | 平均余量 px | 速度有效拍 | 均速 px/拍 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task, title in (("place", "放盒"), ("pick", "取盒")):
        for w in report[task]["boxes"].values():
            a, b = w["ticks"]
            lines.append(f"| {title} [{a},{b}) | {w['valid_frames']}/{w['frames']} | {w['coverage']:.1%} | "
                         f"{metric(w['first_remaining_px'])} | {metric(w['last_remaining_px'])} | "
                         f"{metric(w['mean_remaining_px'])} | {w['speed_frames']} | {metric(w['mean_speed_px_tick'])} |")
    lines += ["", "拍号从零开始。跟踪覆盖率不能衡量定位精度，像素余量只描述已记录的盒位。"
              "同一实录下的指令无法证明闭环停止位置、接触、伸爪或抓稳。相邻拍不能视为独立试验。",
              "", "[逐拍指令](trace.csv) · [逐拍框与可用性](boxes.csv) · [汇总及哈希](summary.json)", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    out = run / "live"
    if out.exists():
        parser.error(f"Output exists: {out}")
    logger = configure_logging("tube_box_transfer", color=False)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    history, expected, hashes = previous.reference()
    report = dict(source_sha256=sha256(Path(__file__)), design_sha256=sha256(run / "design.json"),
                  e2_summary_sha256=hashes["live/summary.json"], e2_trace_sha256=hashes["live/trace.csv"])
    rows, boxes = [], []
    for task in fixed.RECORDS:
        logger.info("%s | E2、E4-A/B/C 历史记录离线重放 | %s", task, run)
        report[task], records, tracked = replay(task, run, report["design_sha256"], history[task], expected[task], hashes)
        rows.extend(records)
        boxes.extend(tracked)
    text = json.dumps(report, allow_nan=False, indent=2)
    doc = markdown(report)
    out.mkdir(exist_ok=False)
    for name, fields, records in (("trace.csv", FIELDS, rows), ("boxes.csv", BOX_FIELDS, boxes)):
        with (out / name).open("x", newline="") as stream:
            csv.writer(stream).writerows([fields, *records])
    (out / "summary.json").write_text(text + "\n")
    (out / "README.md").write_text(doc)
    logger.info("E2 逐拍核验通过，已保存 %d 行指令与 %d 行 D455 框至 %s", len(rows), len(boxes), out)


if __name__ == "__main__":
    main()
