"""CPU-only comparison of three full refits on the two fixed E0 failure traces."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from common.diagnostics import configure_logging
from tube_box_transfer.policy.roll_jepa import checkpoint, verify_checkpoint
from .. import e1_live as fixed
from ..inference import ReplayPolicy
from ..prepare import PROJECT, sha256

E1 = PROJECT / "output/roll_jepa/20261228_E1_keyframes"
MODELS = ("E0", "E1", "E2")
FIELDS = ("task", "model", "tick", "feedback_y_mm", "feedback_z_mm", "first_y_mm", "first_z_mm",
          "ensemble_dx_mm", "ensemble_dy_mm", "ensemble_dz_mm", "width_mm")


def validate(models, hashes, design):
    baseline = models["E0"]
    reference = baseline.backbone.state_dict()
    for name, model in models.items():
        cfg = model.config
        if (cfg.get("experiment", "E0") != name or cfg["variant"] != "full50"
                or cfg["seed"] != 42 or cfg["steps"] != 4000 or cfg["validation_trials"]
                or cfg["train_trials"] != list(range(1, 51))
                or cfg["manifest_sha256"] != baseline.config["manifest_sha256"]):
            raise ValueError(f"Expected {name} full50_42 on the original data")
        if name != "E0" and cfg["e0_sha256"] != hashes["E0_sha256"]:
            raise ValueError(f"{name} references a different E0")
        if name == "E2" and (cfg["e1_sha256"] != hashes["E1_sha256"] or cfg["design_sha256"] != design):
            raise ValueError("E2 references a different E1 or protocol")
        for group, actual in ((reference, model.backbone.state_dict()), (baseline.stats, model.stats)):
            if group.keys() != actual.keys() or any(not torch.equal(v, actual[k]) for k, v in group.items()):
                raise ValueError(f"{name} visual backbone or normalization mismatch")


def trace_rows(task, name, xyz, chunks):
    targets = fixed.aligned_targets(xyz, chunks)
    delta = (targets[:, :3] - xyz) * 1000
    if not np.isfinite(targets).all():
        raise ValueError("Non-finite ensemble")
    for t in range(len(targets)):
        yield (task, name, t, *(xyz[t, 1:3] * 1000), *(chunks[t, 0, 1:3].astype(float) * 1000),
               *delta[t], targets[t, 3] * 1000)


@torch.inference_mode()
def replay(task, run, history, design):
    rel = Path(task) / "full50_42/policy.pt"
    paths = {"E0": checkpoint(PROJECT, task), "E1": E1 / rel, "E2": run / "models" / rel}
    verify_checkpoint(paths["E0"], task)
    models = {name: ReplayPolicy(path, task, "cpu") for name, path in paths.items()}
    summary = {name + "_sha256": sha256(path) for name, path in paths.items()}
    validate(models, summary, design)
    if any(summary[k] != history[k] for k in ("E0_sha256", "E1_sha256")):
        raise ValueError("Historical refits changed since E1")
    features, states, xyz, logged, targets, info = fixed.observations(task, models["E0"])
    if any(info[k] != history["trace"][k] for k in info):
        raise ValueError("Historical input trace changed since E1")
    summary["trace"] = info
    rows = []
    for name, model in models.items():
        pred = fixed.predict(model, features, states)
        if name == "E0":
            info.update(fixed.check_baseline(xyz, pred, logged, targets))
        summary[name] = fixed.diagnose(task, xyz, pred)
        rows.extend(trace_rows(task, name, xyz, pred))
    return summary, rows


def markdown(report):
    lines = [
        "# 三份全量模型在 E0 历史记录上的指令对比", "",
        "每个任务只重放一条已知失败记录。固定双相机图像、目标框和实测反馈，先核验原记录哈希，"
        "再检查 E0 动作块和集成目标与实录一致。相同的 16 拍集成使用各自拍的实测 TCP 锚点。"
        "表中位移均为目标相对当前实测 TCP 的差值，单位 mm，不能跨拍累加。"
        "拍号从 0 开始，窗口左闭右开。", "",
        "| 模型 | 放盒到位后 ΔY | ΔY 正向拍数 | 首次连续 5 拍 ΔY ≤ 0 的起点 | 反推 ΔZ | "
        "停滞 ΔY | 停滞 ΔY > 1 mm | 停滞开度 < 70 mm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in MODELS:
        p, q = report["place"][name], report["pick"][name]
        near, stalled = p["near_goal"], q["stalled"]
        turn = p["first_five_nonpositive"]
        lines.append(f"| {name} | {near['ensemble_mean_mm']:+.3f} | {near['ensemble_positive']}/35 | "
                     f"{turn if turn is not None else '未出现'} | {q['push_out']['ensemble_mean_mm']:+.3f} | "
                     f"{stalled['ensemble_mean_mm']:+.3f} | {stalled['ensemble_over_1mm']}/423 | "
                     f"{stalled['width_under_70mm']}/423 |")
    lines += [
        "", "均值窗口与 E1 相同。放盒前推用 [1092,1127)，持续停止用 [1092,1168)。"
        "取盒反推用 [720,886)，翻落和人工复位后的停滞用 [1633,2056)。"
        "正 Y 表示前推或前伸，正 Z 表示抬高。开度是绝对目标。"
        "这些指令只反映给定历史观测下的输出，无法判定闭环停止时机、接触、盒子位置或抓取成功率。",
        "", "[逐拍指令与实测反馈](trace.csv) · [各窗口、来源哈希和复现偏差](summary.json)", "",
    ]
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
    history = json.loads((E1 / "live/summary.json").read_text())
    report = dict(source_sha256=sha256(Path(__file__)), design_sha256=sha256(run / "design.json"),
                  parity_atol=fixed.PARITY_ATOL, angle_rtol=fixed.ANGLE_RTOL)
    rows = []
    for task in fixed.RECORDS:
        logger.info("%s | E0/E1/E2 历史轨迹只读回放 | %s", task, run)
        report[task], records = replay(task, run, history[task], report["design_sha256"])
        rows.extend(records)
    text = json.dumps(report, allow_nan=False, indent=2)
    out.mkdir(exist_ok=False)
    with (out / "trace.csv").open("x", newline="") as f:
        csv.writer(f).writerows([FIELDS, *rows])
    (out / "summary.json").write_text(text + "\n")
    (out / "README.md").write_text(markdown(report))
    logger.info("E0 历史记录一致性核验通过，保存 %d 行至 %s", len(rows), out)


if __name__ == "__main__":
    main()
