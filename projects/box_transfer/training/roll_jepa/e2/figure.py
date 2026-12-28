"""Draw per-tick validation profiles and all ten paired episode differences."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from common.diagnostics import configure_logging
from ..e1_eval import PRIMARY
from .evaluate import MODELS, REFERENCES

COLORS = {"E0": "#315282", "E1": "#B75528", "E2": "#008074", "random_window": "#7B8190"}
NAMES = {k: "随机窗" if k == "random_window" else k for k in MODELS}
FONT = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
INK, GRAY = "#163344", "#506478"


def draw(folder):
    report = json.loads((folder / "summary.json").read_text())
    with (folder / "profiles.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.5), gridspec_kw={"height_ratios": [1.35, 1]})
    fig.subplots_adjust(left=.087, right=.969, top=.81, bottom=.123, hspace=.62, wspace=.25)
    fig.text(.045, .932, "E2   阶段加权对推送结束的影响", fontproperties=FONT, color=INK, fontsize=21)
    fig.text(.045, .877, "上图为集成 Y 指令绝对误差（mm），图例标注整窗均值。虚线标出专家推送末拍，两个任务纵轴独立。",
             fontproperties=FONT, color=GRAY, fontsize=11)
    for i, (task, title) in enumerate([("place", "放盒"), ("pick", "取盒")]):
        ax, dot = axes[:, i]
        task_data = report[task]
        offsets = np.arange(-15, 15)
        ax.axvline(0, color=GRAY, lw=1, ls=":")
        for model in MODELS:
            selected = [r for r in rows if r["task"] == task and r["model"] == model]
            a = np.array([[float(r["ensemble_abs_mm"]) for r in selected if int(r["offset"]) == t]
                          for t in offsets])
            if a.shape != (30, 15) or not np.isclose(a.mean(), task_data[model][PRIMARY]["mean"]):
                raise ValueError("Incomplete validation profile")
            ax.plot(offsets, a.mean(1), color=COLORS[model], label=f"{NAMES[model]}   {a.mean():.3f}",
                    lw=2.8 if model == "E2" else 1.9, ls="--" if model == "random_window" else "-",
                    zorder=4 if model == "E2" else 2)
        ax.set_title(title, loc="left", fontproperties=FONT, color=INK, fontsize=14)
        ax.set_xlim(-15, 14)
        ax.set_ylim(0, ax.get_ylim()[1]*1.08)
        ax.set_xticks([-15, -10, -5, 0, 5, 10, 14])
        ax.set_xlabel("距专家推送末拍的帧数   /   30 Hz", fontproperties=FONT, color=GRAY)
        ax.legend(loc="upper left" if i == 0 else "upper right", frameon=True, framealpha=.93,
                  edgecolor="none", ncol=2, prop=FONT, labelcolor=INK, columnspacing=1.1)
        dot.axvline(0, color=INK, lw=1, ls=":")
        for y, ref in enumerate(REFERENCES):
            stat = task_data["delta"][ref][PRIMARY]
            dot.scatter(stat["by_trial"], y+np.linspace(-.15,.15,5), s=23,
                        color=COLORS[ref], alpha=.6, edgecolors="none")
            dot.plot(stat["ci95"], [y+.28]*2, color=COLORS[ref], lw=2)
            dot.scatter(stat["mean"], y+.28, marker="D", color=COLORS[ref], s=36, zorder=4)
        dot.set_ylim(2.65, -.45)
        dot.set_yticks(range(3), [f"E2 − {NAMES[k]}" for k in REFERENCES], fontproperties=FONT)
        dot.set_title(title+"   /   配对差值（mm）", loc="left", fontproperties=FONT, color=INK)
        dot.margins(x=.12)
        dot.set_xlabel("负值表示 E2 误差更小", fontproperties=FONT, color=GRAY)
        for a, direction in ((dot, "x"), (ax, "y")):
            a.spines[:].set_visible(False)
            a.set_axisbelow(True)
            a.grid(axis=direction, color="#DFE7EC")
            a.tick_params(colors=GRAY, length=0, pad=6)
    fig.text(.045, .025, "圆点表示 5 条验证轨迹各自的三种子均值差，菱形和线段为配对平均差与描述性 95% 区间。固定专家反馈，未测真机落点。",
             fontproperties=FONT, fontsize=10.5, color=GRAY)
    fig.savefig(folder / "comparison.png", dpi=145)
    plt.close(fig)


def history(folder):
    """Show transient reversals separately from the sustained five-tick rule."""
    data = json.loads((folder / "summary.json").read_text())["place"]
    with (folder / "trace.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["task"] == "place" and 1085 <= int(r["tick"]) < 1153]
    fig, ax = plt.subplots(figsize=(11, 4.3))
    fig.subplots_adjust(left=.08, right=.974, top=.78, bottom=.21)
    fig.text(.06, .905, "历史放盒记录   /   集成目标相对当拍实测 TCP 的 ΔY（mm）",
             fontproperties=FONT, color=INK, fontsize=16)
    ax.axhspan(-2, 0, color="#F1F4F7")
    ax.axhline(0, color=GRAY, lw=1)
    ax.axvspan(1092, 1127, color="#D1EAE3", alpha=.43)
    for model in ("E0", "E1", "E2"):
        pairs = [(int(r["tick"]), float(r["ensemble_dy_mm"])) for r in rows if r["model"] == model]
        ax.plot(*zip(*pairs), color=COLORS[model], lw=2.4 if model == "E2" else 1.6, label=model)
    for model, name in (("E0", "E0 / E1"), ("E2", "E2")):
        tick = data[model]["first_five_nonpositive"]
        if tick is None:
            continue
        if model == "E0" and tick != data["E1"]["first_five_nonpositive"]:
            raise ValueError("E0 and E1 reversal ticks changed")
        ax.axvline(tick, color=COLORS[model], lw=1, ls="--")
        ax.text(tick, 2.1, f"{name}\n{tick}", ha="center", va="bottom", color=COLORS[model],
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.legend(loc="lower left", ncol=3, frameon=False)
    ax.set_ylim(-2, 2.76)
    ax.set_xlim(1085, 1152)
    ax.set_xticks([1085, 1092, 1100, 1105, 1115, 1127, 1136, 1144, 1152])
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#DCE5EB")
    ax.tick_params(colors=GRAY, length=0, pad=5)
    fig.text(.06, .048, "横轴为原 E0 记录拍号。绿色标出 [1092, 1127) 窗口，虚线为首次连续 5 拍不再向前的起点。相对指令不能累加成实际推送距离。",
             fontproperties=FONT, color=GRAY, fontsize=10)
    fig.savefig(folder / "place.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    logger = configure_logging("tube_box_transfer", color=False)
    draw(args.run / "eval")
    history(args.run / "live")
    logger.info("已保存 E2 逐拍误差与配对差值图")


if __name__ == "__main__":
    main()
