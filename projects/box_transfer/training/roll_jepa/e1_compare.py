"""Paired shuffle contrast and exploratory per-tick stopping diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from common.diagnostics import configure_logging
from .e1_eval import PRIMARY
from .evaluate import paired
from .keyframes import E0
from .metrics import _ensemble
from .prepare import SOURCES, sha256
from .train import SEEDS

MODELS = ("E0", "E1", "shuffle")


def read_pairs(run):
    table = {}
    for root in (run, run / "placebo"):
        with (root / "eval" / "per_trial.csv").open() as f:
            for row in csv.DictReader(f):
                key = (row["task"], row["model"], int(row["seed"]), int(row["trial"]))
                if key in table and (key[1] != "E0" or table[key] != row):
                    raise ValueError("Reference replay changed between evaluations")
                table[key] = row
    if len(table) != len(SOURCES) * len(MODELS) * len(SEEDS) * 5:
        raise ValueError("Incomplete paired table")
    return table


def compare(run, task, table):
    trials = SOURCES[task][1]
    cache = E0 / "cache" / task
    labels = {t: torch.load(cache / f"{t:02d}.pt", weights_only=True,
                            map_location="cpu")["y"].numpy()[:, :, 1] for t in trials}
    # Signed Y errors along push direction. Summarize absolute errors AFTER ensembling.
    primary, profiles = {}, {}
    sign = 1 if task == "place" else -1
    for model in MODELS:
        base = run / "placebo" if model == "shuffle" else run
        errors = np.empty((len(SEEDS), len(trials), 2, 30))
        for i, seed in enumerate(SEEDS):
            for j, trial in enumerate(trials):
                row = table[task, model, seed, trial]
                t = int(row["push_tick"])
                if t != int(table[task, "E0", seed, trial]["push_tick"]):
                    raise ValueError("Mismatched command clocks")
                pred = base / "eval/predictions" / task / f"{model}_{seed}/{trial:02d}.npy"
                if sha256(pred) != row["prediction_sha256"]:
                    raise ValueError("Replay prediction changed")
                diff = np.load(pred, allow_pickle=False)[:, :, 1] - labels[trial]
                aligned = np.stack([diff[:, 0], _ensemble(diff[:, :, None])[:, 0]])
                errors[i, j] = sign * 1000 * aligned[:, t-15:t+15]
                if not np.isclose(abs(errors[i, j, 1]).mean(), float(row[PRIMARY]), atol=1e-7):
                    raise ValueError("Transition profile and original MAE disagree")
        primary[model] = abs(errors[:, :, 1]).mean(-1)
        profiles[model] = {}
        for k, label in enumerate(("first", "ensemble")):
            values = errors[:, :, k]
            profiles[model][label] = dict(
                mae_mm=float(abs(values).mean()), mae_by_tick_mm=abs(values).mean((0, 1)).tolist(),
                signed_by_tick_mm=values.mean((0, 1)).tolist(),
                signed_before_mm=float(values[:, :, :15].mean()),
                signed_from_end_mm=float(values[:, :, 15:].mean()))
    return dict(trials=trials, seeds=SEEDS, offsets=list(range(-15, 15)), profiles=profiles,
                E1_minus_shuffle=paired(primary["E1"], primary["shuffle"]),
                E1_minus_E0=paired(primary["E1"], primary["E0"]),
                shuffle_minus_E0=paired(primary["shuffle"], primary["E0"]))


def figure(data, coverage, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    ink, grey = "#153347", "#526C7A"
    colors = dict(E0="#155F9E", E1="#BD431B", shuffle="#738590")
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.8), gridspec_kw={"height_ratios": [2.1, 1]})
    fig.subplots_adjust(left=.075, right=.975, top=.79, bottom=.145, hspace=.74, wspace=.19)
    fig.text(.052, .94, "E1 关键帧加权对推送结束的影响", fontproperties=font, fontsize=20, color=ink)
    fig.text(.052, .882, "上图为各拍集成 Y 指令绝对误差均值（mm）   /   5 条验证轨迹 × 3 个种子   /   虚线为专家推送末拍",
             fontproperties=font, fontsize=10.5, color=grey)
    for col, (task, title) in enumerate((("place", "放盒"), ("pick", "取盒"))):
        ax, bar = axes[:, col]
        values = data[task]
        x = values["offsets"]
        ax.axvline(0, color=grey, linestyle=":", linewidth=1.3)
        for model in MODELS:
            profile = values["profiles"][model]["ensemble"]
            name = "打乱" if model == "shuffle" else model
            ax.plot(x, profile["mae_by_tick_mm"], label=f"{name}   {profile['mae_mm']:.3f}",
                    color=colors[model], linewidth=2, ls="--" if model == "shuffle" else "-")
        ax.set_title(title + "   /   图例为窗口均值", fontproperties=font, loc="left", color=ink, pad=9)
        ax.legend(prop=font, loc="upper left" if task == "place" else "upper right",
                  frameon=False, handlelength=2, labelcolor=ink)
        ax.set_xlim(-15, 14)
        ax.set_ylim(0, max(max(p["ensemble"]["mae_by_tick_mm"]) for p in values["profiles"].values())*1.17)
        ax.set_xticks([-15, -10, -5, 0, 5, 10, 14])
        ax.set_xlabel("距推送末拍的帧数   /   30 Hz", fontproperties=font, color=grey)
        labels = {"all": "全部", "push_end": "推送结束", "jaw": "松爪" if task == "place" else "闭爪",
                  "reach": "伸爪阶段起点", "reach_2mm": "前伸超 2 mm"}
        rows = coverage[task]["train45"]
        ratio = [100 * row["E1"] / row["frames"] for row in rows.values()]
        bar.bar(range(len(rows)), ratio, color=[grey] + [colors["E1"]] * (len(rows)-1), width=.52)
        bar.axhline(10, ls=":", color=grey, lw=1)
        bar.set_xticks(range(len(rows)), [labels[key] for key in rows], fontproperties=font)
        bar.set_ylim(0, 13.4)
        bar.set_yticks([0, 5, 10], ["0%", "5%", "10%"])
        for i, r in enumerate(ratio):
            bar.text(i, r+.45, f"{r:.2f}%", ha="center", color=ink, fontsize=10)
        bar.set_title(title+"   /   45 条训练轨迹中的高权重帧占比", loc="left", fontproperties=font, color=ink)
        for axis in (ax, bar):
            axis.spines[:].set_visible(False)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#DFE7EC")
            axis.tick_params(colors=grey, length=0, pad=6)
    fig.text(.052, .035, "事件统计窗口为 [−15, +15) 拍。上下图分别使用验证集和训练集。指令误差不反映盒子实际位移。",
             fontproperties=font, fontsize=10, color=grey)
    fig.savefig(dest / "stopping.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    logger = configure_logging("tube_box_transfer", color=False)
    rows = read_pairs(args.run)
    results = {task: compare(args.run, task, rows) for task in SOURCES}
    coverage = json.loads((args.run / "audit/coverage.json").read_text())
    out = args.run / "report"
    out.mkdir(exist_ok=True)
    (out / "contrasts.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    figure(results, coverage, out)
    for task, values in results.items():
        logger.info("%s | E1 minus shuffle | %s", task, values["E1_minus_shuffle"])


if __name__ == "__main__":
    main()
