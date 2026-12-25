"""Static diagnostics for a chosen placement HSMM. No state-to-event remapping."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from discovery_data import TRAIN, VALID, HZ, reference, records
from discovery_hsmm import runs
from discover_states import METHODS

NAMES = dict(motion="关节与夹爪", tcp="末端速度与夹爪", pca="视觉 PCA", svtcn="视觉 svTCN",
             pseudo="伪标签 M2V-T", m2v="有标签 M2V", m2v_t="有标签 M2V-T")
EVENT_NAMES = ("搬运", "松爪", "退出", "收爪", "转正", "调宽", "接近", "初触", "推盒", "撤手", "等待")
COLORS = ["#26608c", "#c06037", "#387952", "#9b526e", "#615695", "#a27b2d", "#007977", "#596274",
          "#786146", "#5078ad", "#4b796b", "#b75152", "#4d6486", "#a4637f", "#327384", "#887435"]


def plot(run, method="motion", k=8, seed=42):
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    plt.rcParams.update({"text.color": "#192c40", "axes.labelcolor": "#33465c",
                         "xtick.color": "#33465c", "ytick.color": "#33465c",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.major.size": 0, "ytick.major.size": 0, "font.size": 11})
    folder = run / method / str(seed)
    with np.load(folder / f"model_{k}.npz") as f:
        model = dict(f)
    with np.load(folder / f"paths_{k}.npz") as f:
        data = dict(f)
    rows, _ = records()
    paths = {}
    for i in VALID:
        with np.load(run / "observations" / f"{i}.npz") as f:
            paths[i] = reference(rows[i], f["times"])

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(14, 8.5), height_ratios=[6, 5])
    fig.subplots_adjust(left=.135, right=.98, hspace=.54, top=.90, bottom=.09)

    def draw(ax, y, path, expert=False):
        t = 0
        for s, d in zip(*runs(path)):
            width = d / HZ
            color = ("#ccdadf" if s % 2 == 0 else "#9eb1bf") if expert else COLORS[s]
            ax.barh(y, width, left=t, height=.82, color=color, edgecolor="white", linewidth=.6)
            if width >= (1.45 if expert else .8):
                ax.text(t+width/2, y, EVENT_NAMES[s] if expert else str(s), ha="center", va="center",
                        color="#122d40" if expert else "white", fontsize=9)
            t += width

    for y, i in enumerate(VALID):
        draw(top, y*2, paths[i], True)
        draw(top, y*2+1, data[f"hsmm_{i}"])
    top.set_yticks(np.arange(0.5, 10, 2), [f"示范 {i:02}" for i in VALID])
    top.set_title(f"{NAMES[method]}  ·  灰色为专家事件，彩色为 HSMM 状态     K = {k}，种子 {seed}",
                  loc="left", fontsize=15, pad=14)
    trial = VALID[0]
    draw(bottom, 0, paths[trial], True)
    for y, name in enumerate(METHODS, 1):
        with np.load(run / name / str(seed) / f"paths_{k}.npz") as f:
            draw(bottom, y, f[f"hsmm_{trial}"])
    bottom.set_yticks(range(len(METHODS)+1), ["专家记录", *NAMES.values()])
    bottom.set_title(f"示范 {trial:02}  ·  每行独立编号，相同颜色仅在同一模型内有意义",
                     loc="left", fontsize=14, pad=12)
    for ax in (top, bottom):
        ax.set_xlim(0, np.ceil(max(map(len, paths.values()))/HZ))
        ax.invert_yaxis()
        ax.set_xlabel("时间（秒）")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e8ed")
    fig.savefig(run / f"timeline_{method}_{k}_{seed}.png", dpi=150)
    plt.close(fig)

    edge = np.zeros((k, k), dtype=int)
    for i in TRAIN:
        states, _ = runs(data[f"hmm_{i}"])
        np.add.at(edge, (states[:-1], states[1:]), 1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4), sharey=True, width_ratios=[.95, 1.4, 1.15])
    fig.subplots_adjust(top=.80, left=.06, right=.955, bottom=.18, wspace=.20)
    fig.suptitle(f"{NAMES[method]}  ·  训练集的状态分布、段间转移与持续时间     K = {k}，种子 {seed}",
                 x=.045, ha="left", fontsize=16, y=.963)
    z = np.concatenate([data[f"hsmm_{i}"] for i in TRAIN])
    frac = np.bincount(z, minlength=k) / len(z)*100
    y = np.arange(k)
    axes[0].barh(y, frac, color=COLORS[:k], height=.58)
    axes[0].set_yticks(y, [f"S{i}" for i in y])
    axes[0].set_xlim(0, frac.max()*1.34)
    axes[0].set_title("HSMM 帧占比", loc="left", pad=12)
    axes[0].set_xlabel("占比（%）")
    a = model["transition"].copy()
    a[edge.sum(axis=1) == 0] = np.nan
    axes[1].imshow(a, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axes[1].set_xticks(y, [str(i) for i in y])
    axes[1].set_title("当前状态 → 下一状态", loc="left", pad=12)
    axes[1].set_xlabel("下一状态编号")
    mean, sd = model["duration_mean"]/HZ, model["duration_std"]/HZ
    axes[2].barh(y, mean, color=COLORS[:k], xerr=sd, error_kw=dict(ecolor="#192c40", capsize=3), height=.58)
    axes[2].set_title("段长均值与标准差", loc="left", pad=12)
    axes[2].set_xlabel("持续时间（秒）")
    axes[2].set_xlim(0, (mean+sd).max()*1.25)
    for j in y:
        axes[0].text(frac[j]+.5, j, f"{frac[j]:.1f}", va="center", fontsize=10)
        axes[2].text(mean[j]+sd[j]+.3, j, f"{mean[j]:.2f}", va="center", fontsize=10)
        if np.isnan(a[j]).all():
            axes[1].text((k-1)/2, j, "训练中未观测到后续转移", va="center", ha="center", fontsize=9)
        for col in np.flatnonzero(a[j] >= .01):
            axes[1].text(col, j, f"{a[j,col]:.0%}", va="center", ha="center",
                         color="white" if a[j,col] >= .6 else "#192c40", fontsize=9)
    fig.savefig(run / f"states_{method}_{k}_{seed}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    plot(args.run)
