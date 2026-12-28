"""E1 vs E0 on the original paired validation episodes, with a fixed command clock."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from common.diagnostics import configure_logging
from relative_tcp import tcp_poses
from . import metrics
from .evaluate import paired
from .inference import ReplayPolicy
from .prepare import PROJECT, SOURCES, manifest, sha256
from .train import SEEDS, split

E0 = PROJECT / "output/roll_jepa/20261227_white_table"
PRIMARY = "push_y_mae_mm"
LABELS = {
    PRIMARY: "**推送转折窗 Y MAE / mm**",
    "push_z_mae_mm": "转折窗 Z MAE / mm",
    "peak_signed_mm": "推向峰值差（带符号）/ mm",
    "peak_abs_mm": "推向峰值绝对差 / mm",
    "command_push_y_mm": "推送末拍 Y 绝对差 / mm",
    "reach_delay_frames": "伸爪时差（带符号）/ 拍",
    "reach_abs_delay_frames": "伸爪绝对时差 / 拍",
    "jaw_delay_frames": "松爪或闭爪时差（带符号）/ 拍",
    "jaw_abs_delay_frames": "松爪或闭爪绝对时差 / 拍",
    "command_xyz_mm": "松爪或闭爪时 XYZ 距离 / mm",
    "ensemble_xyz_mm": "整轨集成 XYZ 距离 / mm",
    "ensemble_gripper_mm": "整轨集成开度 MAE / mm",
    "xyz8_mm": "前 8 步 XYZ 距离 / mm",
    "xyz8_p95_mm": "前 8 步 XYZ 距离 P95 / mm",
    "so3_8_deg": "前 8 步姿态角误差 / °",
    "jaw_oob_rate": "原始开度越界比例",
}


def command_window(task, row, times, truth):
    """Index of the last push command, including the one-tick placement label lead."""
    closed = np.flatnonzero(np.diff(truth[:, 0, 6] > .070))[-1] + 1
    _, end = metrics._ticks(task, row, times, closed)
    tick = int(end) - int(task == "place")
    if tick < 15 or tick + 15 > len(times):
        raise ValueError("Incomplete transition window")
    return tick


def transition(task, tick, expert_y, errors_mm, stages):
    """Errors use aligned ensemble targets minus expert, with the same real anchors."""
    window = slice(tick - 15, tick + 15)
    sign = 1 if task == "place" else -1
    predicted = expert_y + errors_mm[:, 1]
    peak = np.max(sign * predicted[window]) - np.max(sign * expert_y[window])
    result = dict(push_y_mae_mm=float(np.mean(abs(errors_mm[window, 1]))),
                  push_z_mae_mm=float(np.mean(abs(errors_mm[window, 2]))),
                  peak_signed_mm=float(peak), peak_abs_mm=float(abs(peak)))
    if task == "pick":
        start, stop = stages["grasp"], stages["close_on_box"]
        if not tick < start - 30 < start < stop <= len(expert_y):
            raise ValueError("Invalid reach phase")
        threshold = expert_y[start - 1] + 2.
        actual, replay = (metrics._sustained(y[start - 30:stop] > threshold)
                          for y in (expert_y, predicted))
        if actual is None:
            raise ValueError("Expert reach not observed")
        result.update(reach_delay_frames=None if replay is None else replay - actual,
                      reach_abs_delay_frames=None if replay is None else abs(replay - actual))
    return result


def measure(task, row, ep, raw):
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite prediction")
    truth, qpos, times = (ep[key].numpy() for key in ("y", "qpos", "time_ns"))
    pred = raw.copy()
    pred[:, :, 6] = np.clip(pred[:, :, 6], 0., .090)
    stats = metrics.score(task, row, times, truth, pred, qpos)
    valid = np.arange(len(raw))[:, None] + np.arange(raw.shape[1]) < len(raw)
    width = raw[:, :, 6][valid]
    stats["jaw_oob_rate"] = float(np.mean((width < 0) | (width > np.float32(.090))))
    # At each destination all valid expert chunks decode to the same absolute target.
    expert_y = 1000 * (tcp_poses(qpos[:, :6])[0][:, 1] + truth[:, 0, 1])
    errors = 1000 * metrics._ensemble(pred[:, :, :3] - truth[:, :, :3])
    tick = command_window(task, row, times, truth)
    if not np.isclose(stats["command_push_y_mm"], abs(errors[tick, 1])):
        raise ValueError("Expert command clocks disagree")
    stats.update(transition(task, tick, expert_y, errors, row.get("stage_ticks")))
    return tick, stats


def summarize(rows, held, challenger="E1"):
    """No paired inference for incomplete event pairs. Never count frames as trials."""
    lookup = {(r["model"], r["seed"], r["trial"]): r for r in rows}
    grid = {(m, s, i) for m in ("E0", challenger) for s in SEEDS for i in held}
    if set(lookup) != grid or len(rows) != len(grid) or len(set(held)) != 5:
        raise ValueError("Expected one paired record per seed and validation trial")
    out = {"trials": held, "seeds": SEEDS, "E0": {}, challenger: {}, "delta": {}}
    for key in LABELS:
        if key not in rows[0]:
            if key.startswith("reach_") and rows[0]["task"] == "place":
                continue
            raise ValueError(f"Missing metric {key}")
        arrays = {}
        for model in ("E0", challenger):
            values = np.array([[lookup[model, s, i][key] for i in held] for s in SEEDS], dtype=float)
            present = np.isfinite(values)
            if not present.all() and not key.endswith("delay_frames"):
                raise ValueError(f"Missing non-event value {key}")
            arrays[model] = values
            means = [float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else None for x in values]
            out[model][key] = dict(mean=float(values[present].mean()) if present.any() else None,
                                   n=int(present.sum()), by_seed=means,
                                   seed_sd=float(np.std(means, ddof=1)) if present.all() else None)
        if all(np.isfinite(x).all() for x in arrays.values()):
            delta = paired(arrays[challenger], arrays["E0"])
            delta["by_seed"] = (arrays[challenger] - arrays["E0"]).mean(axis=1).tolist()
            out["delta"][key] = delta
        else:
            out["delta"][key] = None
    return out


@torch.inference_mode()
def evaluate(run, task, logger, challenger):
    _, rows, held = manifest(task)
    by_id = {r["trial"]: r for r in rows}
    cache = E0 / "cache" / task
    index = json.loads((cache / "manifest.json").read_text())
    if index["validation"] != held or index["audit_sha256"] != SOURCES[task][2]:
        raise ValueError("Unexpected E0 cache split or audit")
    episodes = {}
    for trial in held:
        path = cache / f"{trial:02d}.pt"
        meta = index["episodes"][trial - 1]
        if (meta["trial"] != trial or meta["source"] != by_id[trial]["source"]
                or sha256(path) != meta["cache_sha256"]):
            raise ValueError(f"Validation cache mismatch: {path}")
        episodes[trial] = torch.load(path, weights_only=True, map_location="cpu")
    records = []
    for seed in SEEDS:
        baseline = None
        for label, root in (("E0", E0), (challenger, run)):
            path = root / task / f"roll_{seed}" / "policy.pt"
            model = ReplayPolicy(path, task, "cpu")
            cfg = model.config
            if (cfg.get("experiment", "E0") != label or cfg["variant"] != "roll"
                    or cfg["seed"] != seed or cfg["steps"] != 4000
                    or (cfg["train_trials"], cfg["validation_trials"]) != split(task, False)
                    or cfg["manifest_sha256"] != sha256(cache / "manifest.json")):
                raise ValueError(f"Unexpected experiment or validation split: {path}")
            if baseline is None:
                baseline = model
            elif (any(cfg[k] != baseline.config[k] for k in
                      ("batch", "peak_lr", "weight_decay", "block", "width", "inference_parameters",
                       "training_frames", "pairs", "backbone_sha256"))
                  or any(not torch.equal(v, model.stats[k]) for k, v in baseline.stats.items())):
                raise ValueError(f"Mismatched paired budget or normalization: {path}")
            out = run / "eval" / "predictions" / task / f"{label}_{seed}"
            out.mkdir(parents=True, exist_ok=False)
            digest = sha256(path)
            for trial, ep in episodes.items():
                raw = model.from_features(ep["x"], ep["state"])[0].numpy()
                tick, values = measure(task, by_id[trial], ep, raw)
                target = out / f"{trial:02d}.npy"
                np.save(target, raw, allow_pickle=False)
                records.append(dict(task=task, model=label, seed=seed, trial=trial, push_tick=tick,
                                    policy_sha256=digest, prediction_sha256=sha256(target), **values))
            logger.info("%s | %s | 种子 %d | %d 条留出轨迹复核完成", task, label, seed, len(held))
    return records, summarize(records, held, challenger)


def markdown(summary, challenger="E1"):
    caption = "E1" if challenger == "E1" else "帧权重打乱对照 shuffle"
    lines = [
        f"# {caption} 与 E0 的配对离线评估", "",
        "主指标为推送末拍附近 30 拍的集成 Y 指令平均绝对误差，放盒与取盒分开报告。"
        f"每条轨迹使用相同的专家图像和状态，{challenger}−E0 为负表示绝对误差减小。"
        "带符号的峰值差和时差应结合方向和绝对值判断。", "",
        "每个任务 45 条训练、5 条验证，种子 42、43、44。每条先平均三个种子，"
        "再对 5 条配对差等权平均。95% 区间为有放回抽取 5 条的全部 3125 种组合的百分位数。"
        "只有 5 条复用的验证轨迹，区间仅作描述。未纳入全量 50 条权重。", "",
        "[逐条记录](per_trial.csv) · [汇总和各个种子](summary.json) · [未裁剪预测](predictions/)", "",
    ]
    for task, name in (("place", "放盒"), ("pick", "取盒")):
        result = summary[task]
        lines += [f"## {name}", "", f"| 指标 | E0 | {challenger} | {challenger}−E0 | 差值 95% 区间 |",
                  "|---|---:|---:|---:|---:|"]
        for key, diff in result["delta"].items():
            vals = []
            for model in ("E0", challenger):
                rec = result[model][key]
                value = "未检出" if rec["mean"] is None else f"{rec['mean']:.4f}"
                if key.endswith("delay_frames"):
                    value += f" ({rec['n']}/15)"
                vals.append(value)
            comp = "— | —" if diff is None else (
                f"{diff['mean']:+.4f} | [{diff['ci95'][0]:+.4f}, {diff['ci95'][1]:+.4f}]")
            lines.append(f"| {LABELS[key]} | {vals[0]} | {vals[1]} | {comp} |")
        diff = result["delta"][PRIMARY]
        lines += ["", "主指标配对差（mm）", "",
                  "- 按轨迹 " + "，".join(f"{t} 号 {v:+.4f}" for t, v in
                                       zip(result["trials"], diff["by_trial"])),
                  "- 按种子 " + "，".join(f"{s} 号 {v:+.4f}" for s, v in
                                       zip(result["seeds"], diff["by_seed"])), ""]
    lines += [
        "## 口径与限制", "",
        "- 采用控制指令时钟。放盒取观测时钟进入 clear 的前两拍，取盒取指令时钟进入 push_clear 的前一拍。"
        "窗口为 [末拍−15, 末拍+15)，30 Hz。通过完整历史先还原 16 拍时间集成，再截取窗口。"
        "同一拍的各项从旧到新按 exp(−0.01i) 加权。",
        "- 峰值差为窗口内预测指令沿推向的最大坐标减专家对应最大坐标。放盒取 +Y，取盒取 −Y，正值表示过推。"
        "前 8 步指标涵盖整条轨迹所有有效起点，P95 先逐条计算再平均。",
        "- 伸爪时差取 grasp 前 30 拍至 close_on_box 前，连续 3 拍超过专家 grasp 前一拍 Y 加 2 mm 的首拍差。"
        "夹爪以 70 mm 为阈值，连续 3 拍越过，取盒须先张开。时差为预测减专家，正值表示晚。"
        "缺失时仅汇总检出的事件并列出数量，任一缺失不算配对区间。",
        "- 开度在集成前按部署裁剪至 0–90 mm，越界比例单独用原始预测计算。"
        "连续反馈始终来自专家，无法从这些指标推断机械臂实际位置、盒子落点、恢复能力或真机成功率。", ""
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--placebo", action="store_true", help="Compare shuffled within-episode weights to E0")
    args = parser.parse_args()
    challenger, run = ("shuffle", args.run / "placebo") if args.placebo else ("E1", args.run)
    logger = configure_logging("tube_box_transfer", color=False)
    torch.set_num_threads(4)
    out = run / "eval"
    out.mkdir(exist_ok=False)
    rows, summary = [], {}
    for task in SOURCES:
        records, summary[task] = evaluate(run, task, logger, challenger)
        rows.extend(records)
    with (out / "per_trial.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (out / "README.md").write_text(markdown(summary, challenger))
    logger.info("E0/%s 配对评估已保存 %d 条记录至 %s", challenger, len(rows), out)


if __name__ == "__main__":
    main()
