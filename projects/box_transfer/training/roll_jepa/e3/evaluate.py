"""Paired E3 validation against the original E2 command-clock replay, CPU only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from common.diagnostics import configure_logging
from ..e1_eval import LABELS, PRIMARY, measure
from ..e2.evaluate import check_pair, check_replay, episodes, profile
from ..e2.events import E0, schedule
from ..evaluate import paired
from ..inference import ReplayPolicy
from ..prepare import PROJECT, SOURCES, manifest, sha256
from ..train import SEEDS, split

E2 = PROJECT / "experiments/roll_jepa/e2_events_20261228"
HISTORY_SHA = "cf2699647a1c6d7f7ee7cff83f1b30397a2f6ec17e2f93ba6a4cf488aa0642d3"
MODELS = ("E2", "E3-A", "E3-B", "E3-C", "C-random")
CONTRASTS = {label: (label, "E2") for label in MODELS[1:]}
CONTRASTS["E3-C_minus_C-random"] = ("E3-C", "C-random")
ENDPOINT = {"place": PRIMARY, "pick": "reach_abs_delay_frames"}
METRICS = {**LABELS, "reach_miss": "伸爪漏检比例"}


def history():
    path = E2 / "eval/per_trial.csv"
    if sha256(path) != HISTORY_SHA:
        raise ValueError("Historical E2 evaluation changed")
    with path.open(newline="") as stream:
        return {(r["task"], int(r["seed"]), int(r["trial"])): r for r in csv.DictReader(stream)
                if r["model"] == "E2"}


def check_baseline(previous, policy_hash, tick, values, prediction_hash):
    check_replay(previous, policy_hash, tick, values)
    if prediction_hash != previous["prediction_sha256"]:
        raise ValueError("E2 prediction bytes differ from the archived replay")


@torch.inference_mode()
def evaluate(run, task, previous, logger):
    _, rows, held = manifest(task)
    by_id = {r["trial"]: r for r in rows}
    cache = E0 / "cache" / task
    data = episodes(task, held, by_id, cache)
    events_hash = sha256(schedule(E2, task, False))
    cache_hash = sha256(cache / "manifest.json")
    records, curves = [], []
    for seed in SEEDS:
        for label in MODELS:
            root = E2 / "models" if label == "E2" else run / "models" / label
            path = root / task / f"roll_{seed}" / "policy.pt"
            policy = ReplayPolicy(path, task, "cpu")
            cfg = policy.config
            policy_hash = sha256(path)
            design = (E2 if label == "E2" else run) / "design.json"
            if (cfg["experiment"] != label or cfg["variant"] != "roll" or cfg["seed"] != seed
                    or cfg["steps"] != 4000 or cfg["manifest_sha256"] != cache_hash
                    or (cfg["train_trials"], cfg["validation_trials"]) != split(task, False)
                    or cfg["design_sha256"] != sha256(design) or cfg["events_sha256"] != events_hash):
                raise ValueError(f"Wrong study, timing, budget or split: {path}")
            if label == "E2":
                baseline, baseline_hash = policy, policy_hash
            else:
                check_pair(baseline, policy)
                if cfg["e2_sha256"] != baseline_hash:
                    raise ValueError(f"Wrong E2 checkpoint reference: {path}")
            for trial, ep in data.items():
                raw = policy.from_features(ep["x"], ep["state"])[0].numpy()
                tick, values = measure(task, by_id[trial], ep, raw)
                prediction_hash = hashlib.sha256(raw.tobytes()).hexdigest()
                if label == "E2":
                    check_baseline(previous[task, seed, trial], policy_hash, tick, values, prediction_hash)
                if task == "pick":
                    values["reach_miss"] = int(values["reach_delay_frames"] is None)
                keys = dict(task=task, model=label, trial=trial, seed=seed)
                points = profile(task, tick, raw, ep["y"].numpy())
                if not np.isclose(np.mean([p["ensemble_abs_mm"] for p in points]),
                                  values[PRIMARY], rtol=1e-7, atol=1e-8):
                    raise ValueError("Profile and push MAE disagree")
                curves.extend(dict(**keys, **p) for p in points)
                records.append(dict(**keys, push_tick=tick, policy_sha256=policy_hash,
                                    prediction_sha256=prediction_hash, **values))
            logger.info("%s | %s | 种子 %d | %d 条留出轨迹完成", task, label, seed, len(held))
    return records, curves, summarize(records, held)


def means(matrix):
    return [float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else None for v in matrix]


def summarize(rows, held):
    lookup = {(r["model"], r["seed"], r["trial"]): r for r in rows}
    grid = {(m, s, t) for m in MODELS for s in SEEDS for t in held}
    if (set(lookup) != grid or len(lookup) != len(rows) or len(held) != 5 or len(set(held)) != 5
            or len({r["task"] for r in rows}) != 1):
        raise ValueError("Expected five models on the same three seeds and five trials")
    task = rows[0]["task"]
    result = {m: {} for m in MODELS}
    result.update(trials=held, seeds=SEEDS, primary=ENDPOINT[task], delta={c: {} for c in CONTRASTS})
    if task == "pick":
        for r in rows:
            signed, absolute = r["reach_delay_frames"], r["reach_abs_delay_frames"]
            if (r["reach_miss"] != int(signed is None)
                    or absolute != (None if signed is None else abs(signed))):
                raise ValueError("Inconsistent reach detection and timing")
    for key in METRICS:
        if task == "place" and key.startswith("reach_"):
            continue
        values = {}
        for m in MODELS:
            a = np.array([[lookup[m, s, t][key] for t in held] for s in SEEDS], dtype=float)
            mask = np.isfinite(a)
            if np.isinf(a).any() or (not mask.all() and not key.endswith("delay_frames")):
                raise ValueError(f"Invalid metric {m}/{key}")
            values[m] = a
            by_seed = means(a)
            result[m][key] = dict(mean=float(a[mask].mean()) if mask.any() else None,
                                  n=int(mask.sum()), by_seed=by_seed, by_trial=means(a.T),
                                  seed_sd=float(np.std(by_seed, ddof=1)) if mask.all() else None)
        for contrast, (model, ref) in CONTRASTS.items():
            a, b = values[model], values[ref]
            delta = None
            if np.isfinite(a).all() and np.isfinite(b).all():
                delta = paired(a, b)
                delta["by_seed"] = (a - b).mean(axis=1).tolist()
            result["delta"][contrast][key] = delta
    return result


def markdown(summary):
    lines = [
        "# E3 留出验证与 E2 配对比较", "",
        "放盒主指标为专家推送末拍前后 [−15, +15) 拍的集成 Y 指令平均绝对误差。"
        "取盒主指标为伸爪绝对时差，漏检另列。伸爪从 grasp 前 30 拍起到 close_on_box 前，"
        "寻找连续 3 拍目标 Y 超过专家 grasp 前一拍 Y 加 2 mm 的首拍，取预测与专家的首拍差。"
        "有符号时差为正表示晚，30 Hz 下每拍约 33.3 ms。", "",
        "每组使用原 45 条训练模型、5 条留出示范、种子 42、43、44。每条先取种子均值，"
        "再对五条配对差等权平均。95% 区间枚举全部 3125 种有放回重采样，仅供描述。"
        "时差均值仅计检出的事件，括号内为检出数。缺失任一事件时不计算所涉时差配对差。"
        "伸爪漏检率仍按所有记录计算。", "",
        "[逐条记录](per_trial.csv) · [推送逐拍误差](profiles.csv) · [逐轨迹、种子和差值](summary.json)", "",
    ]
    for task, title in (("place", "放盒"), ("pick", "取盒")):
        result = summary[task]
        names = {k: METRICS[k].strip("*") for k in result["E2"]}
        names[result["primary"]] = "**" + names[result["primary"]] + "**"
        lines += [f"## {title}", "", "| 指标 | " + " | ".join(MODELS) + " |", "|---" + "|---:"*5 + "|"]
        for key, name in names.items():
            cells = []
            for m in MODELS:
                rec = result[m][key]
                value = "未检出" if rec["mean"] is None else f"{rec['mean']:.4f}"
                if key.endswith("delay_frames"):
                    value += f" ({rec['n']}/15)"
                cells.append(value)
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        labels = [f"{m}−{ref}" for m, ref in CONTRASTS.values()]
        lines += ["", "### 配对差与 95% 区间", "", "| 指标 | " + " | ".join(labels) + " |",
                  "|---" + "|---:"*5 + "|"]
        for key, name in names.items():
            cells = []
            for contrast in CONTRASTS:
                d = result["delta"][contrast][key]
                cells.append("—" if d is None else
                             f"{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "E2 逐条核对原始预测哈希、策略哈希、指令时钟和全部历史指标。推送误差沿推向为正，"
        "放盒沿 +Y，取盒沿 −Y。先按完整历史对齐 16 拍再截窗。预测哈希使用未裁剪张量的 C 序字节。"
        "固定专家观测下的伸爪事件可能借助已经前伸的专家反馈，不能据此判断自主启动或闭环恢复。", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    out = run / "eval"
    if out.exists():
        parser.error(f"Refusing to overwrite {out}")
    logger = configure_logging("tube_box_transfer", color=False)
    torch.set_num_threads(4)
    previous = history()
    rows, curves, summary = [], [], {}
    for task in SOURCES:
        records, points, summary[task] = evaluate(run, task, previous, logger)
        rows.extend(records)
        curves.extend(points)
    data = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    report = markdown(summary)
    out.mkdir(exist_ok=False)
    for name, table in (("per_trial.csv", rows), ("profiles.csv", curves)):
        with (out / name).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in table for k in row)))
            writer.writeheader()
            writer.writerows(table)
    (out / "summary.json").write_text(data)
    (out / "README.md").write_text(report)
    logger.info("五组留出验证完成 | %d 条记录 | %d 拍 | %s", len(rows), len(curves), out)


if __name__ == "__main__":
    main()
