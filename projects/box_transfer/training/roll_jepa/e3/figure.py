"""Plot E3 paired validation data above the two fixed historical input sequences."""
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


COLORS = {"E2": "#263C58", "E3-A": "#9D71B4", "E3-B": "#138979",
          "E3-C": "#D35721", "C-random": "#8695A5"}
NAVY = "#162E47"
MUTED = "#50667C"


def font(bold=False):
    weight = "Bold" if bold else "Regular"
    return FontProperties(fname=f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc")


def layout(ax, title):
    ax.set_title(title, loc="left", fontproperties=font(True), fontsize=14, pad=13, color=NAVY)
    ax.tick_params(length=0, labelsize=10, pad=7, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)


def validation(ax, record, title, digits):
    layout(ax, title)
    ax.grid(axis="x", color="#E2E9F0")
    top = (0.46 if digits == 4 else 5.25)
    ax.set(xlim=(0, top), ylim=(-0.52, 4.52))
    for y, (name, color) in enumerate(reversed(COLORS.items())):
        metric = record[name][record["primary"]]
        trials = sorted(metric["by_trial"])
        ax.plot([min(trials), max(trials)], [y, y], lw=1.5, color=color, alpha=0.4)
        ax.scatter(trials, y + np.linspace(-.18, .18, 5), color=color, s=35, alpha=.55,
                   edgecolor="white", zorder=4)
        ax.scatter(metric["mean"], y, marker="D", s=90, color=color, edgecolor="white", zorder=5)
        ax.text(top * 1.02, y, f'{metric["mean"]:.{digits}f}', ha="left",
                va="center", weight="bold", color=color, fontsize=11)
    ax.set_yticks(range(5), list(reversed(COLORS)))
    for tick, color in zip(ax.get_yticklabels(), reversed(COLORS.values())):
        tick.set_color(color)
        tick.set_weight("bold")


def replay(ax, rows, task, title):
    layout(ax, title)
    place = task == "place"
    start, end = (1092, 1151) if place else (1633, 2055)
    ax.grid(axis="y", color="#E2E9F0")
    ax.axhline(0, lw=1, color="#899CAA")
    if place:
        ax.axvspan(start, 1127, color="#EEF2F6")
        ax.text(1093, -1.15, "统计窗口 35 拍", color=MUTED, fontproperties=font(), fontsize=10)
        ax.set_ylim(-1.3, 1.45)
    else:
        ax.axhline(1, ls="--", color="#677B8E", lw=1.4)
        ax.text(start+7, 1.055, "伸爪判据  连续 3 拍超过 1 mm", color=MUTED,
                fontproperties=font(), fontsize=10)
        ax.set_ylim(-.32, 1.20)
    for name, color in COLORS.items():
        if name == "C-random":
            continue
        points = [(int(r["tick"]), float(r["ensemble_dy_mm"])) for r in rows
                  if r["task"] == task and r["model"] == name and start <= int(r["tick"]) <= end]
        x, y = zip(*points)
        if list(x) != list(range(start, end+1)):
            raise ValueError("Trace incomplete")
        ax.plot(x, y, lw=2 if name in ("E2", "E3-C") else 1.35, color=color, label=name)
    ax.set_xlim(start, end)
    ax.set_xticks(np.linspace(start, end, 6).round())
    ax.set_xlabel("历史拍号  /  30 Hz", fontproperties=font(), color=MUTED, labelpad=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    logger = configure_logging("tube_box_transfer", color=False)
    data = json.loads((run / "eval/summary.json").read_text())
    with (run / "live/trace.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.5))
    fig.subplots_adjust(left=.098, right=.917, bottom=.13, top=.807, hspace=.72, wspace=.49)

    def note(y, value, size=11, bold=False):
        fig.text(.036, y, value, color=NAVY if bold else MUTED, fontproperties=font(bold), fontsize=size)

    note(.94, "E3   /   放盒与取盒的离线对比", 21, True)
    note(.89, "留出验证   ·   每个圆点代表一条示范在三个种子上的平均值，菱形为五条均值。两个指标均越低越好。")
    validation(axes[0, 0], data["place"], "放盒    推送末段 Y 指令平均绝对误差   /   mm", 4)
    validation(axes[0, 1], data["pick"], "取盒    伸爪起始绝对时差   /   拍", 2)
    note(.465, "历史失败回放   ·   每项一条记录，全量模型固定使用原始画面与反馈。", 11)
    replay(axes[1, 0], rows, "place", "放盒    正值表示仍给出前推指令   /   mm")
    replay(axes[1, 1], rows, "pick", "取盒    人工复位后的伸爪指令   /   mm")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, frameon=False, loc="center right",
               bbox_to_anchor=(.949, .47), fontsize=10, handlelength=2.1, columnspacing=1.5)
    note(.025, "下排为集成目标相对当前实测 TCP 的 Y 向差值。每拍都以对应时刻的反馈为参考，不能累加为盒子实际位移。", 10)
    with (run / "comparison.png").open("xb") as f:
        fig.savefig(f, format="png", dpi=130)
    plt.close(fig)
    logger.info("E3 figure | %s", run / "comparison.png")


if __name__ == "__main__":
    main()
