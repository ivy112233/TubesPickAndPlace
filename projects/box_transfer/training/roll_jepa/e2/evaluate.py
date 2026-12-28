"""Matched E0/E1/E2 and random-window validation, using E1's command clock."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from common.diagnostics import configure_logging
from ..e1_eval import LABELS, PRIMARY, measure
from ..evaluate import paired
from ..inference import ReplayPolicy
from ..metrics import _ensemble
from ..prepare import SOURCES, manifest, sha256
from ..train import SEEDS, split
from .events import E0, E1, schedule

HISTORY_SHA = "fdb67285f94d20fd0252f50d20b5445fcacbe593f2168c8a8fc8efc720415027"
MODELS = ("E0", "E1", "E2", "random_window")
REFERENCES = ("E0", "E1", "random_window")


def profile(task, tick, raw, truth):
    """Align overlapping errors before cropping, so the first 15 historical queries survive."""
    delta = raw[:, :, 1:2] - truth[:, :, 1:2]
    direction = 1000. if task == "place" else -1000.
    window = slice(tick - 15, tick + 15)
    first = direction * delta[window, 0, 0].astype(float)
    aligned = direction * _ensemble(delta)[window, 0]
    if len(aligned) != 30:
        raise ValueError("Incomplete push window")
    return [dict(offset=i-15, ensemble_signed_mm=v, ensemble_abs_mm=abs(v),
                 first_signed_mm=w, first_abs_mm=abs(w))
            for i, (v, w) in enumerate(zip(aligned, first))]


def history():
    path = E1 / "eval/per_trial.csv"
    if sha256(path) != HISTORY_SHA:
        raise ValueError("Historical E1 results changed")
    with path.open(newline="") as stream:
        return {(r["task"], r["model"], int(r["seed"]), int(r["trial"])): r
                for r in csv.DictReader(stream)}


def check_replay(previous, digest, tick, values):
    if previous["policy_sha256"] != digest or int(previous["push_tick"]) != tick:
        raise ValueError("Historical checkpoint or command clock mismatch")
    for key, value in values.items():
        expected = previous[key]
        if ((value is None) != (expected == "") or
                (value is not None and not np.isclose(value, float(expected), atol=1e-8, rtol=1e-6))):
            raise ValueError(f"Historical replay diverged on {key}: {value} vs {expected}")


def check_pair(reference, other):
    keys = ("batch", "peak_lr", "weight_decay", "block", "width", "inference_parameters",
            "training_frames", "pairs", "near_switch", "optimized_parameters", "selection",
            "backbone_sha256")
    if any(other.config[k] != reference.config[k] for k in keys):
        raise ValueError("Training budgets differ")
    for a, b in ((reference.stats, other.stats),
                 (reference.backbone.state_dict(), other.backbone.state_dict())):
        if a.keys() != b.keys() or any(not torch.equal(v, b[k]) for k, v in a.items()):
            raise ValueError("Normalization or frozen backbone differs")


def episodes(task, held, rows, cache):
    index = json.loads((cache / "manifest.json").read_text())
    if index["validation"] != held or index["audit_sha256"] != SOURCES[task][2]:
        raise ValueError("Unexpected E0 split or audit")
    data = {}
    for trial in held:
        path = cache / f"{trial:02d}.pt"
        meta = index["episodes"][trial-1]
        if (meta["trial"] != trial or meta["source"] != rows[trial]["source"]
                or meta["cache_sha256"] != sha256(path)):
            raise ValueError(f"Validation cache mismatch: {path}")
        data[trial] = torch.load(path, weights_only=True, map_location="cpu")
    return data


@torch.inference_mode()
def evaluate(run, task, previous, logger):
    _, rows, held = manifest(task)
    by_id = {r["trial"]: r for r in rows}
    cache = E0 / "cache" / task
    data = episodes(task, held, by_id, cache)
    design_hash = sha256(run / "design.json")
    events_hash = sha256(schedule(run, task, False))
    cache_hash = sha256(cache / "manifest.json")
    records, curves = [], []
    for seed in SEEDS:
        hashes = {}
        for label, root in zip(MODELS, (E0, E1, run / "models", run / "control")):
            path = root / task / f"roll_{seed}" / "policy.pt"
            model = ReplayPolicy(path, task, "cpu")
            cfg = model.config
            hashes[label] = sha256(path)
            if (cfg.get("experiment", "E0") != label or cfg["variant"] != "roll"
                    or cfg["seed"] != seed or cfg["steps"] != 4000
                    or (cfg["train_trials"], cfg["validation_trials"]) != split(task, False)
                    or cfg["manifest_sha256"] != cache_hash):
                raise ValueError(f"Wrong study, budget or validation split: {path}")
            if label == "E0":
                baseline = model
            else:
                check_pair(baseline, model)
                if cfg["e0_sha256"] != hashes["E0"]:
                    raise ValueError(f"Wrong E0 baseline: {path}")
            if label in ("E2", "random_window") and (
                    cfg["e1_sha256"] != hashes["E1"] or cfg["design_sha256"] != design_hash
                    or cfg["events_sha256"] != events_hash):
                raise ValueError(f"Wrong E1 baseline or E2 protocol: {path}")
            for trial, ep in data.items():
                raw = model.from_features(ep["x"], ep["state"])[0].numpy()
                tick, values = measure(task, by_id[trial], ep, raw)
                if label in ("E0", "E1"):
                    check_replay(previous[task, label, seed, trial], hashes[label], tick, values)
                identifiers = dict(task=task, model=label, trial=trial, seed=seed)
                points = profile(task, tick, raw, ep["y"].numpy())
                if not np.isclose(np.mean([p["ensemble_abs_mm"] for p in points]),
                                  values[PRIMARY], rtol=1e-7, atol=1e-8):
                    raise ValueError("Profile and primary metric disagree")
                curves.extend(dict(**identifiers, **p) for p in points)
                records.append(dict(**identifiers, push_tick=tick, policy_sha256=hashes[label],
                                    prediction_sha256=hashlib.sha256(raw.tobytes()).hexdigest(), **values))
            logger.info("%s | %s | 种子 %d | %d 条验证轨迹完成", task, label, seed, len(held))
    return records, curves, summarize(records, held)


def summarize(rows, held):
    lookup = {(r["model"], r["seed"], r["trial"]): r for r in rows}
    grid = {(m, s, i) for m in MODELS for s in SEEDS for i in held}
    if (set(lookup) != grid or len(lookup) != len(rows) or len(held) != len(set(held)) or
            len(held) != 5 or len({r["task"] for r in rows}) != 1):
        raise ValueError("Expected four models on the same three seeds and five trials")
    out = {model: {} for model in MODELS}
    out.update(trials=held, seeds=SEEDS, delta={r: {} for r in REFERENCES})

    def means(matrix):
        return [float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else None for v in matrix]

    for key in LABELS:
        if key.startswith("reach_") and rows[0]["task"] == "place":
            continue
        arrays = {}
        for model in MODELS:
            a = np.array([[lookup[model, s, t][key] for t in held] for s in SEEDS], dtype=float)
            present = np.isfinite(a)
            if np.isinf(a).any() or (not present.all() and not key.endswith("delay_frames")):
                raise ValueError(f"Invalid metric {model}/{key}")
            arrays[model] = a
            by_seed = means(a)
            out[model][key] = dict(mean=float(a[present].mean()) if present.any() else None,
                                   n=int(present.sum()), by_seed=by_seed, by_trial=means(a.T),
                                   seed_sd=float(np.std(by_seed, ddof=1)) if present.all() else None)
        for reference in REFERENCES:
            e2, ref = arrays["E2"], arrays[reference]
            delta = None
            if np.isfinite(e2).all() and np.isfinite(ref).all():
                delta = paired(e2, ref)
                delta["by_seed"] = (e2-ref).mean(axis=1).tolist()
            out["delta"][reference][key] = delta
    return out


def markdown(summary):
    lines = [
        "# E2 与 E0、E1、随机窗口对照的离线评估", "",
        "主指标为最后一拍推送指令前后 [−15, +15) 拍的集成 Y 指令平均绝对误差。"
        "先用完整历史对齐 16 拍动作块，再截取窗口。沿推向的正误差指目标比专家更靠前，"
        "放盒沿 +Y，取盒沿 −Y。时差为预测减专家，正值表示晚。", "",
        "每任务只使用 45 条训练模型。相同的 5 条验证轨迹和 3 个种子逐一配对。"
        "每条轨迹先平均三个种子，按轨迹等权汇总。区间取 5⁵ 个有放回重采样均值的 2.5% 与 97.5% 分位数。"
        "复用的验证轨迹数量有限，区间仅供描述。事件未检出时仅对已检出样本取均值，"
        "缺失任一对就省略该对照的差值与区间。", "",
        "[逐条记录](per_trial.csv) · [逐拍误差](profiles.csv) · [各轨迹、种子与配对差](summary.json)", "",
    ]
    for task, name in (("place", "放盒"), ("pick", "取盒")):
        result = summary[task]
        lines += [f"## {name}", "", "| 指标 | E0 | E1 | E2 | 随机窗口 |", "|---|---:|---:|---:|---:|"]
        for key in result["E2"]:
            values = []
            for model in MODELS:
                rec = result[model][key]
                val = "未检出" if rec["mean"] is None else f"{rec['mean']:.4f}"
                if key.endswith("delay_frames"):
                    val += f" ({rec['n']}/15)"
                values.append(val)
            lines.append(f"| {LABELS[key]} | " + " | ".join(values) + " |")
        lines += ["", "### 配对差和 95% 区间", "", "| 指标 | E2−E0 | E2−E1 | E2−随机窗口 |",
                  "|---|---:|---:|---:|"]
        for key in result["E2"]:
            values = []
            for ref in REFERENCES:
                d = result["delta"][ref][key]
                values.append("—" if d is None else
                              f"{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
            lines.append(f"| {LABELS[key]} | " + " | ".join(values) + " |")
        lines.append("")
    lines += [
        "E0 和 E1 已逐条核对历史权重、时间锚点及各项指标。逐条表中的预测 SHA-256 使用未裁剪预测的 C 序原始字节。"
        "逐拍表记录首步及集成 Y 偏差，单位 mm。开度指标在 0–90 mm 裁剪后计算，越界比例使用裁剪前结果。", "",
        "在相同专家观测上重放只能评价指令，无法推断闭环恢复、实物位移或抓取成功率。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    logger = configure_logging("tube_box_transfer", color=False)
    torch.set_num_threads(4)
    out = args.run / "eval"
    if out.exists():
        parser.error(f"Refusing to overwrite {out}")
    previous = history()
    records, curves, summary = [], [], {}
    for task in SOURCES:
        rows, points, summary[task] = evaluate(args.run, task, previous, logger)
        records.extend(rows)
        curves.extend(points)
    report = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    text = markdown(summary)
    out.mkdir(exist_ok=False)
    for name, table in (("per_trial.csv", records), ("profiles.csv", curves)):
        with (out / name).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in table for k in r)))
            writer.writeheader()
            writer.writerows(table)
    (out / "summary.json").write_text(report)
    (out / "README.md").write_text(text)
    logger.info("四组离线回放完成 | %d 条记录 | %d 拍 | %s", len(records), len(curves), out)


if __name__ == "__main__":
    main()
