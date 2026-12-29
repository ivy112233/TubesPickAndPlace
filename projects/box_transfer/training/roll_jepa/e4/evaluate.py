"""Replay E2 and the four E4 arms on paired held-out trajectories, using CPU only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from common.diagnostics import configure_logging
from ..e1_eval import PRIMARY, measure
from ..e2.evaluate import episodes, profile
from ..e2.events import E0, schedule
from ..e3.evaluate import E2, ENDPOINT, METRICS, check_baseline, history, means
from ..evaluate import paired
from ..inference import ReplayPolicy
from ..prepare import SOURCES, manifest, sha256
from ..train import SEEDS, split

MODELS = ("E2", "E4-0", "E4-A", "E4-B", "E4-C")
BASE = {m: (m, "E2") for m in MODELS[1:]}
STEPS = {f"{m}_minus_{ref}": (m, ref) for m, ref in zip(MODELS[2:], MODELS[1:])}
CONTRASTS = {**BASE, **STEPS}


@torch.inference_mode()
def evaluate(run, task, previous, logger):
    from .policy import Replay, check_pair

    _, rows, held = manifest(task)
    by_id = {r["trial"]: r for r in rows}
    cache = E0 / "cache" / task
    data = episodes(task, held, by_id, cache)
    train_ids, validation_ids = split(task, False)
    common = dict(variant="roll", steps=4000, train_trials=train_ids, validation_trials=validation_ids,
                  events_sha256=sha256(schedule(E2, task, False)), manifest_sha256=sha256(cache / "manifest.json"))
    records, curves = [], []
    for seed in SEEDS:
        for label in MODELS:
            is_e2 = label == "E2"
            root = E2 / "models" if is_e2 else run / "models" / label
            path = root / task / f"roll_{seed}" / "policy.pt"
            model = (ReplayPolicy if is_e2 else Replay)(path, task, "cpu")
            digest = sha256(path)
            expected = dict(common, experiment=label, seed=seed,
                            design_sha256=sha256((E2 if is_e2 else run) / "design.json"))
            if is_e2:
                baseline, baseline_hash = model, digest
            else:
                expected["e2_sha256"] = baseline_hash
                check_pair(baseline, model)
            for key, value in expected.items():
                if model.config.get(key) != value:
                    raise ValueError(f"Unexpected {key}: {path}")
            for trial, ep in data.items():
                x, state = (ep["x"], ep["state"]) if is_e2 else model.episode(run, trial, ep)
                raw = model.from_features(x, state)[0].numpy()
                tick, values = measure(task, by_id[trial], ep, raw)
                prediction = hashlib.sha256(raw.tobytes()).hexdigest()
                if is_e2:
                    check_baseline(previous[task, seed, trial], digest, tick, values, prediction)
                if task == "pick":
                    values["reach_miss"] = int(values["reach_delay_frames"] is None)
                points = profile(task, tick, raw, ep["y"].numpy())
                if not np.isclose(np.mean([p["ensemble_abs_mm"] for p in points]),
                                  values[PRIMARY], rtol=1e-7, atol=1e-8):
                    raise ValueError("Profile and push MAE disagree")
                keys = dict(task=task, model=label, trial=trial, seed=seed)
                curves.extend(dict(**keys, **p) for p in points)
                records.append(dict(**keys, push_tick=tick, policy_sha256=digest,
                                    prediction_sha256=prediction, **values))
            logger.info("%s | %s | 种子 %d | %d 条留出轨迹完成", task, label, seed, len(held))
    return records, curves, summarize(records, held)


def summarize(rows, held):
    lookup = {(r["model"], r["seed"], r["trial"]): r for r in rows}
    grid = {(m, s, t) for m in MODELS for s in SEEDS for t in held}
    if (set(lookup) != grid or len(rows) != len(grid) or len(held) != 5 or len(set(held)) != 5
            or len({r["task"] for r in rows}) != 1):
        raise ValueError("Expected five models on the same three seeds and five trials")
    task = rows[0]["task"]
    for row in rows:
        for event in (("jaw", "reach") if task == "pick" else ("jaw",)):
            signed = row[f"{event}_delay_frames"]
            absolute = row[f"{event}_abs_delay_frames"]
            if (absolute != (None if signed is None else abs(signed))
                    or (event == "reach" and row["reach_miss"] != int(signed is None))):
                raise ValueError(f"Inconsistent {event} detection and timing")
    result = {m: {} for m in MODELS}
    result.update(trials=held, seeds=SEEDS, primary=ENDPOINT[task], delta={c: {} for c in CONTRASTS})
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
        "# E4 留出验证与逐步对照", "",
        "E2 复用原目标提示。E4-0 将新增的 13 维状态置零，采用与 E4-A、B、C 相同的因果指令框。"
        "E4-A 加入目标框坐标，E4-B 再加入当前框和可见性，E4-C 再加入有符号剩余距离、速度、"
        "置信度和丢失时长。各组相对 E2 的差值包含提示变化，逐步对照在相同提示下比较相邻版本。", "",
        "放盒主指标为专家推送末拍前后 [−15, +15) 拍的集成 Y 指令平均绝对误差。"
        "先对齐完整的 16 拍动作块再截窗。沿推向偏差为正，放盒沿 +Y，取盒沿 −Y。"
        "取盒主指标为伸爪绝对时差。从 grasp 前 30 拍起至 close_on_box 前，寻找连续 3 拍"
        "目标 Y 超过专家 grasp 前一拍 Y 加 2 mm 的首拍。预测晚于专家时有符号时差为正，"
        "30 Hz 下每拍约 33.3 ms。", "",
        "每任务各组用 45 条示范训练，按相同 5 条留出轨迹和种子 42、43、44 配对。"
        "时差只统计检出的事件，括号内为检出数。漏检率以全部 15 次回放为分母。"
        "任一配对缺少事件时省略该时差的配对差和区间。出现新增伸爪漏检时不能判为改善。", "",
        "差值按表头左列模型减右列模型计算，主指标差值为负表示误差减小。"
        "每条轨迹先平均三个种子，再对五条轨迹的配对差等权平均。95% 区间取全部 3125 种"
        "有放回重采样均值的 2.5% 与 97.5% 分位数。留出集跨实验复用，区间仅供描述。", "",
        "[逐条记录](per_trial.csv) · [逐拍误差](profiles.csv) · [各轨迹、种子与差值](summary.json)", "",
    ]
    for task, title in (("place", "放盒"), ("pick", "取盒")):
        result = summary[task]
        names = {k: METRICS[k].strip("*") for k in result["E2"]}
        names[result["primary"]] = "**" + names[result["primary"]] + "**"
        lines += [f"## {title}", "", "| 指标 | " + " | ".join(MODELS) + " |",
                  "|---" + "|---:" * len(MODELS) + "|"]
        for key, name in names.items():
            cells = []
            for m in MODELS:
                rec = result[m][key]
                value = "未检出" if rec["mean"] is None else f"{rec['mean']:.4f}"
                if key.endswith("delay_frames"):
                    value += f" ({rec['n']}/15)"
                cells.append(value)
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        for title, contrasts in (("相对 E2", BASE), ("逐步对照", STEPS)):
            labels = [f"{m}−{ref}" for m, ref in contrasts.values()]
            lines += ["", f"### {title}的配对差与 95% 区间", "", "| 指标 | " + " | ".join(labels) + " |",
                      "|---" + "|---:" * len(labels) + "|"]
            for key, name in names.items():
                cells = []
                for contrast in contrasts:
                    d = result["delta"][contrast][key]
                    cells.append("—" if d is None else
                                 f"{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "E2 逐条核对原始预测哈希、策略哈希、指令时钟和全部历史指标。预测哈希使用未裁剪张量的"
        " C 序字节。专家已前伸的反馈可能帮助模型触发伸爪。离线回放无法确认自主启动、"
        "盒子实际位移或抓取成功率。", "",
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
        with (out / name).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in table for k in row)))
            writer.writeheader()
            writer.writerows(table)
    (out / "summary.json").write_text(data)
    (out / "README.md").write_text(report)
    logger.info("E4 五组留出验证完成 | %d 条记录 | %d 拍 | %s", len(rows), len(curves), out)


if __name__ == "__main__":
    main()
