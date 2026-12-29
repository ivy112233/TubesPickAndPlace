"""Paired, CPU-only sensitivity probes on E4 held-out observations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from common.diagnostics import configure_logging
from relative_tcp import tcp_poses
from ..e1_eval import PRIMARY, measure
from ..e2.evaluate import episodes
from ..e2.events import E0, schedule
from ..inputs import INPUT_DIM
from ..metrics import _sustained
from ..prepare import SOURCES, manifest, sha256
from ..train import SEEDS, split
from .cache import E2
from .features import ACTIVE, geometry

MODELS = ("E4-A", "E4-B", "E4-C")
PROBES = {"behind": -8, "ahead": 8, "drop": None}
DELAYS = ("reach_delay_frames", "reach_abs_delay_frames")


def perturb(task, tracks, probe):
    """Positive offset is farther along the push, on every visible frame."""
    offset = PROBES[probe]
    if offset is None:
        return np.zeros_like(tracks)
    shifted = tracks.copy()
    visible = tracks[:, 4] > 0
    shifted[visible, 0:3:2] += offset * (-1 if task == "place" else 1)
    return shifted


def anchors(task, row, ep, push):
    ticks = dict(push=push)
    if task == "pick":
        # Same expert command crossing as e1_eval.transition, independent of predictions.
        stages = row["stage_ticks"]
        start, end = stages["grasp"], stages["close_on_box"]
        y = 1000 * (tcp_poses(ep["qpos"].numpy()[:, :6])[0][:, 1] + ep["y"].numpy()[:, 0, 1])
        offset = _sustained(y[start-30:end] > y[start-1] + 2.)
        if offset is None:
            raise ValueError("No expert reach onset")
        ticks["reach"] = start - 30 + offset
    if any(t < 15 or t+30 > len(ep["y"]) for t in ticks.values()):
        raise ValueError("Incomplete query window or horizon")
    return ticks


def compare(task, ticks, tracks, base, altered, original, scores):
    result = {}
    for event, tick in ticks.items():
        window = slice(tick-15, tick+15)
        result[event+"_tick"] = tick
        result[event+"_visible"] = float((tracks[window, 4] > 0).mean())
        for h in (1, 16):
            dy = 1000. * (altered[window, h-1, 1].astype(float) - base[window, h-1, 1])
            key = f"{event}_h{h}_"
            result[key+"dy_mm"] = float(dy.mean())
            result[key+"abs_dy_mm"] = float(np.abs(dy).mean())
            result[key+"before_mm"] = float(dy[:15].mean())
            result[key+"after_mm"] = float(dy[15:].mean())
    for key in ((PRIMARY,) + DELAYS if task == "pick" else (PRIMARY,)):
        a, b = scores[key], original[key]
        result["base_"+key] = b
        result[key] = a
        result["delta_"+key] = None if a is None or b is None else a-b
    return result


@torch.inference_mode()
def evaluate(run, task, logger):
    from .policy import Replay

    _, rows, held = manifest(task)
    by_id = {r["trial"]: r for r in rows}
    cache = E0 / "cache" / task
    data = episodes(task, held, by_id, cache)
    ids, validation = split(task, False)
    protocol = dict(variant="roll", train_trials=ids, validation_trials=validation, steps=4000,
                    design_sha256=sha256(run/"design.json"), events_sha256=sha256(schedule(E2, task, False)),
                    camera_sha256=sha256(run/"cache"/task/"manifest.json"),
                    manifest_sha256=sha256(cache/"manifest.json"))
    records = []
    for label in MODELS:
        for seed in SEEDS:
            path = run/"models"/label/task/f"roll_{seed}"/"policy.pt"
            model = Replay(path, task, "cpu")
            expected = dict(protocol, experiment=label, seed=seed)
            if any(model.config.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Unexpected split, inputs or training protocol: {path}")
            for trial, ep in data.items():
                x, state = model.episode(run, trial, ep)
                with np.load(run/"cache"/task/f"{trial:02d}.npz", allow_pickle=False) as packet:
                    prompt, tracks = packet["prompt"], packet["tracks"]
                raw = state[:, :INPUT_DIM]
                if not torch.equal(model.augment(raw, geometry(task, prompt, tracks)), state):
                    raise ValueError("Original geometry inconsistent with policy input")
                base = model.from_features(x, state)[0].numpy()
                push, original = measure(task, by_id[trial], ep, base)
                ticks = anchors(task, by_id[trial], ep, push)
                key = dict(task=task, model=label, seed=seed, trial=trial, policy_sha256=model.digest,
                           base_prediction_sha256=hashlib.sha256(base.tobytes()).hexdigest())
                fixed = INPUT_DIM + ACTIVE["E4-A"]
                for probe in PROBES:
                    geo = geometry(task, prompt, perturb(task, tracks, probe))
                    changed = model.augment(raw, geo)
                    if not torch.equal(changed[:, :fixed], state[:, :fixed]):
                        raise ValueError("Intervention changed feedback or target")
                    altered = model.from_features(x, changed)[0].numpy()
                    if label == "E4-A" and (not torch.equal(state, changed) or not np.array_equal(base, altered)):
                        raise ValueError("E4-A invariance check failed")
                    tick, scores = measure(task, by_id[trial], ep, altered)
                    if tick != push:
                        raise ValueError("Expert time anchor changed")
                    values = compare(task, ticks, tracks, base, altered, original, scores)
                    records.append(dict(**key, probe=probe, **values))
            logger.info("盒框扰动 | %s | %s | 种子 %d | %d 条留出轨迹", task, label, seed, len(held))
    return records


def summarize(rows, task):
    """Collapse seeds before counting signs. Never impute a missing reach event."""
    held = SOURCES[task][1]
    grid = {(p, t, s) for p in PROBES for t in held for s in SEEDS}
    data = {(r["probe"], r["trial"], r["seed"]): r for r in rows}
    if set(data) != grid or len(rows) != len(grid) or len(set(held)) != 5:
        raise ValueError("Incomplete paired sensitivity data")

    def per_trial(probe, key):
        a = np.array([[data[probe, t, s][key] for s in SEEDS] for t in held], dtype=float)
        return a.mean(axis=1)

    summary = {}
    for probe in PROBES:
        values = {}
        for key in rows[0]:
            if key.endswith(("_mm", "_visible", "_frames")):
                a = per_trial(probe, key)
                values[key] = float(a.mean()) if np.isfinite(a).all() else None
        if task == "pick":
            for prefix in ("", "base_"):
                values[prefix+"reach_misses"] = sum(data[probe, t, s][prefix+DELAYS[0]] is None
                                                    for t in held for s in SEEDS)
        summary[probe] = values
    signs = {}
    for event in (("push", "reach") if task == "pick" else ("push",)):
        for h in (1, 16):
            key = f"{event}_h{h}_dy_mm"
            behind, ahead = (per_trial(p, key) for p in ("behind", "ahead"))
            up = int(((behind < 0) & (ahead > 0)).sum())
            down = int(((behind > 0) & (ahead < 0)).sum())
            signs[key] = dict(increasing=up, decreasing=down, other=5-up-down)
    summary["adjacent"] = signs
    return summary


def markdown(summary):
    lines = [
        "# 当前盒框的离线敏感性", "",
        "固定双路图像、提示、反馈和目标框。把全程可见的当前框沿推向前移 8 px 或后移 8 px"
        "（放盒向左、取盒向右为前），或全程清零跟踪记录，含置信度与丢失时长。每次重算几何特征。"
        "E4-A 的输入及完整预测已逐项检查不变。图像与人为改动的框可能互相矛盾，结果只能说明模型响应。", "",
        "各任务 5 条留出轨迹，每条先平均 3 个种子。按专家推送末拍和专家伸爪首拍分别截取"
        " [−15, +15) 查询窗。伸爪时刻沿用 E2 的连续 3 拍越过 2 mm 阈值规则。"
        "下表为扰动减原始预测的世界 Y 指令差，单位 mm，正值沿 +Y。每格为带符号均值 / 逐拍绝对值均值。"
        "第 16 步与首步使用同一查询时刻。可见率以未扰动输入计，缺失拍仍纳入。", "",
        "方向为按后移、原始、前移排序，两个相邻差均为正 / 均为负 / 其他的轨迹数。"
        "方向只描述符号，需结合响应幅度。", "",
        "| 窗口 | 模型 | 步 | 可见率 | 后移 | 前移 | 清零 | 方向 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, event, title in (("place", "push", "放盒推送"), ("pick", "push", "取盒反推"),
                               ("pick", "reach", "取盒伸爪")):
        for label, result in summary[task].items():
            for h in (1, 16):
                key = f"{event}_h{h}_"
                vis = result["ahead"][event+"_visible"]
                cells = [f"{result[p][key+'dy_mm']:+.4f} / {result[p][key+'abs_dy_mm']:.4f}" for p in PROBES]
                sign = result["adjacent"][key+"dy_mm"]
                counts = f"{sign['increasing']}/{sign['decreasing']}/{sign['other']}"
                lines.append(f"| {title} | {label} | {h} | {vis:.1%} | " + " | ".join(cells) + f" | {counts} |")
    lines += ["", "## 集成指令误差变化", "",
              "推送列为转折窗 Y MAE 变化，取盒另列伸爪绝对时差变化，正数表示误差增大。"
              "若有漏检，省略对应时差变化。漏检数按原始 → 扰动列出，分母为 15。", "",
              "| 任务 | 模型 | 扰动 | 推送 Δmm | 伸爪 Δ拍 | 漏检 |", "|---|---|---|---:|---:|---:|"]
    for task, title in (("place", "放盒"), ("pick", "取盒")):
        for label, result in summary[task].items():
            for probe, name in zip(PROBES, ("后移", "前移", "清零")):
                values = result[probe]
                push = values["delta_"+PRIMARY]
                reach = values.get("delta_reach_abs_delay_frames")
                timing = "—" if reach is None else f"{reach:+.4f}"
                misses = "—" if task == "place" else f"{values['base_reach_misses']} → {values['reach_misses']}"
                lines.append(f"| {title} | {label} | {name} | {push:+.4f} | {timing} | {misses} |")
    return "\n".join(lines + ["", "[逐条记录及前后半窗](per_trial.csv) · [汇总](summary.json)", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    out = run/"probes"
    if out.exists() or (run/"SHA256SUMS").exists():
        parser.error("Existing probes or sealed experiment")
    logger = configure_logging("tube_box_transfer", color=False)
    torch.set_num_threads(4)
    rows, summary = [], {}
    for task in SOURCES:
        task_rows = evaluate(run, task, logger)
        summary[task] = {m: summarize([r for r in task_rows if r["model"] == m], task) for m in MODELS}
        rows.extend(task_rows)
    report = markdown(summary)
    result = json.dumps(summary, allow_nan=False, indent=2) + "\n"
    out.mkdir(exist_ok=False)
    with (out/"per_trial.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    (out/"README.md").write_text(report)
    (out/"summary.json").write_text(result)
    logger.info("盒框扰动诊断完成 | %d 条记录 | %s", len(rows), out)


if __name__ == "__main__":
    main()
