"""CPU-only replay of E2 and three E3 refits on identical recorded E0 observations."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from common.diagnostics import configure_logging
from .. import e1_live as fixed
from ..e2 import live as prior
from ..e2.evaluate import check_pair
from ..inference import ReplayPolicy
from ..metrics import _sustained
from ..prepare import PROJECT, sha256

E2 = PROJECT / "experiments/roll_jepa/e2_events_20261228"
MODELS = ("E2", "E3-A", "E3-B", "E3-C")
FIELDS = (*prior.FIELDS, "last_y_mm", "last_z_mm")


def reference():
    hashes = {p: h for h, p in (line.split("  ", 1)
                                for line in (E2 / "SHA256SUMS").read_text().splitlines())}
    for path in ("live/trace.csv", "live/summary.json", "events/place/full50.json",
                 "events/pick/full50.json", "design.json"):
        if sha256(E2 / path) != hashes[path]:
            raise ValueError(f"Archived E2 artifact changed: {path}")
    history = json.loads((E2 / "live/summary.json").read_text())
    if history["design_sha256"] != hashes["design.json"]:
        raise ValueError("Unexpected E2 protocol")
    expected = {task: [] for task in fixed.RECORDS}
    with (E2 / "live/trace.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != prior.FIELDS:
            raise ValueError("Unexpected E2 columns")
        for row in reader:
            if row["model"] == "E2":
                expected[row["task"]].append([float(row[k]) for k in prior.FIELDS[2:]])
    return history, expected, hashes


def compare_summary(current, previous):
    """Require identical event detections. Allow only roundoff in continuous fields."""
    if isinstance(previous, dict):
        if current.keys() != previous.keys():
            raise ValueError("Different E2 metrics")
        for key in previous:
            compare_summary(current[key], previous[key])
    elif isinstance(previous, float):
        if not np.isclose(current, previous, rtol=1e-6, atol=1e-8):
            raise ValueError("E2 window mean changed")
    elif previous != current:
        raise ValueError("E2 event or window changed")


def diagnose(task, name, xyz, pred, baseline=None):
    summary = fixed.diagnose(task, xyz, pred)
    rows = [(*row, *(pred[t, -1, 1:3].astype(float)*1000))
            for t, row in enumerate(prior.trace_rows(task, name, xyz, pred))]
    if baseline is not None:
        archived, expected = baseline
        compare_summary(summary, archived)
        values = np.array([r[2:len(prior.FIELDS)] for r in rows])
        if (values.shape != np.shape(expected)
                or not np.allclose(values, expected, rtol=1e-6, atol=1e-8)):
            raise ValueError("E2 per-tick replay diverged")
    window = summary["near_goal" if task == "place" else "stalled"]
    start, stop = window["ticks"]
    column = FIELDS.index("ensemble_dy_mm")
    dy = np.array([r[column] for r in rows[start:stop]])
    if task == "place":
        window["ensemble_positive_mean_mm"] = float(np.maximum(dy, 0.).mean())
    else:
        onset = _sustained(dy > 1.)
        window["first_three_over_1mm"] = None if onset is None else start + onset
    return summary, rows


@torch.inference_mode()
def replay(task, run, design, history, expected, hashes):
    suffix = Path(task) / "full50_42/policy.pt"
    paths = {"E2": E2 / "models" / suffix}
    paths.update({name: run / "models" / name / suffix for name in MODELS[1:]})
    models = {name: ReplayPolicy(path, task, "cpu") for name, path in paths.items()}
    report = {name + "_sha256": sha256(path) for name, path in paths.items()}
    if report["E2_sha256"] != history["E2_sha256"]:
        raise ValueError("E2 full refit changed")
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
        raise ValueError("E0 observations or goals changed since E2")
    report["trace"] = info
    rows = []
    for name, model in models.items():
        pred = fixed.predict(model, features, states)
        baseline = (history["E2"], expected) if name == "E2" else None
        report[name], records = diagnose(task, name, xyz, pred, baseline)
        rows.extend(records)
    return report, rows


def markdown(report):
    lines = [
        "# E3 全量模型在 E0 历史记录上的指令对比", "",
        "每任务固定一条已知失败记录的双图、目标框和实测反馈。逐项核验原始观测哈希、E2 历史窗口和逐拍指令。"
        "各模型使用全部 50 条示范重新训练，种子 42。位移相对当前实测 TCP，单位 mm，不可跨拍相加。"
        "首步和第 16 步来自当前动作块，集成使用历史 16 个动作块对齐到当拍的绝对目标。", "",
        "## 放盒", "",
        "在 [1092,1127) 统计向前的 ΔY。正部均值先把负值置零，再除以全部 35 拍。"
        "在 [1092,1168) 查找首次连续 5 拍集成 ΔY ≤ 0 的起始拍。", "",
        "| 模型 | 首步均值 | 第 16 步均值 | 首步正向 | 集成均值 | 集成正部均值 | 集成正向 | 持续停止首拍 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in MODELS:
        data = report["place"][name]
        w, tick = data["near_goal"], data["first_five_nonpositive"]
        lines.append(f"| {name} | {w['first_mean_mm']:+.3f} | {w['last_mean_mm']:+.3f} | "
                     f"{w['first_positive']}/35 | {w['ensemble_mean_mm']:+.3f} | "
                     f"{w['ensemble_positive_mean_mm']:.3f} | {w['ensemble_positive']}/35 | "
                     f"{tick if tick is not None else '未检出'} |")
    lines += [
        "", "## 取盒", "",
        "反推 ΔZ 为 [720,886) 的集成均值，正值向上。其余项目统计翻落且人工复位后的 [1633,2056)。"
        "伸爪信号取首次连续 3 拍集成 ΔY > 1 mm 的首拍。开度为集成绝对目标。", "",
        "| 模型 | 反推 ΔZ | 首步 ΔY | 第 16 步 ΔY | 首步正向 | 集成 ΔY | 超过 1 mm | 伸爪信号首拍 | 开度 < 70 mm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in MODELS:
        data = report["pick"][name]
        w = data["stalled"]
        tick = w["first_three_over_1mm"]
        lines.append(f"| {name} | {data['push_out']['ensemble_mean_mm']:+.3f} | "
                     f"{w['first_mean_mm']:+.3f} | {w['last_mean_mm']:+.3f} | {w['first_positive']}/423 | "
                     f"{w['ensemble_mean_mm']:+.3f} | {w['ensemble_over_1mm']}/423 | "
                     f"{tick if tick is not None else '未检出'} | {w['width_under_70mm']}/423 |")
    lines += ["", "拍号从零开始。阈值只描述同一实录输入下的指令倾向，不能证明闭环停止位置、"
              "真实伸爪、碰触、抓稳或恢复。相邻拍不可视为独立试验。",
              "", "[逐拍数据](trace.csv) · [完整窗口与校验信息](summary.json)", ""]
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
    history, expected, hashes = reference()
    report = dict(source_sha256=sha256(Path(__file__)), design_sha256=sha256(run / "design.json"),
                  e2_summary_sha256=hashes["live/summary.json"], e2_trace_sha256=hashes["live/trace.csv"])
    rows = []
    for task in fixed.RECORDS:
        logger.info("%s | E2、E3-A/B/C 历史记录离线回放 | %s", task, run)
        report[task], records = replay(task, run, report["design_sha256"], history[task], expected[task], hashes)
        rows.extend(records)
    text = json.dumps(report, allow_nan=False, indent=2)
    doc = markdown(report)
    out.mkdir(exist_ok=False)
    with (out / "trace.csv").open("x", newline="") as stream:
        csv.writer(stream).writerows([FIELDS, *rows])
    (out / "summary.json").write_text(text + "\n")
    (out / "README.md").write_text(doc)
    logger.info("E2 基线逐拍核验通过，保存 %d 行至 %s", len(rows), out)


if __name__ == "__main__":
    main()
