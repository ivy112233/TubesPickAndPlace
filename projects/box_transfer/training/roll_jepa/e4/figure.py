"""Compare the scored and extended replay intervals, keeping D455 distances separate."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.diagnostics import configure_logging
from ..e3.figure import font, layout, MUTED, NAVY
from ..e2.events import schedule
from .cache import E2

PALETTE = {"E2":"#1b365d", "E4-A":"#9071a8", "E4-B":"#31867c", "E4-C":"#d14e19"}


def series(rows, task, name, key):
    return np.array([float(r[key]) for r in rows if r["task"]==task and r.get("model")==name])


def diagnostics(run, rows, boxes):
    out = {}
    for m in PALETTE:
        y = series(rows,"place",m,"ensemble_dy_mm")
        tail = y[1127:1144]
        out[m] = dict(return_positive=int((tail>0).sum()), tail_mean_mm=float(tail.mean()),
                      tail_peak_mm=float(tail.max()), final_run_start=int(np.flatnonzero(y[1030:1168]>0)[-1]+1031))
    events = json.loads(schedule(E2,"pick",True).read_text())["episodes"]
    gaps = []
    for e in events:
        t = e["events"]["reach"]
        with np.load(run/"cache/pick"/f"{e['trial']:02d}.npz") as f:
            a = f["tracks"][t-15:t+15]
            gaps.append(float(np.median(292-a[a[:,4]>0,2])))
    mask = series(boxes,"pick",None,"valid")[1633:2056] > 0
    stall = series(boxes,"pick",None,"remaining")[1633:2056][mask]
    return dict(place=out, pick=dict(demonstration_medians_px=gaps,
                median_quantiles=np.percentile(gaps,[0,25,50,75,100]).tolist(),
                replay_quantiles=np.percentile(stall,[0,25,50,75,100]).tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    run = parser.parse_args().run
    logger = configure_logging("tube_box_transfer",color=False)
    with (run/"live/trace.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (run/"live/boxes.csv").open() as f:
        boxes = list(csv.DictReader(f))
    stats = diagnostics(run, rows, boxes)
    fig, axes = plt.subplots(2,2,figsize=(13,7.8),gridspec_kw={"height_ratios":[.65,1.]})
    fig.subplots_adjust(left=.068,right=.966,bottom=.147,top=.808,hspace=.49,wspace=.21)
    def text(x,y,s,bold=False,size=11):
        fig.text(x,y,s,color=NAVY if bold else MUTED,fontproperties=font(bold),fontsize=size)
    text(.036,.934,"E4    /    目标位置与模型指令",True,21)
    text(.036,.883,"上排为历史录像中的盒位，下排为各模型在相同观测下的指令。浅色区域为放盒主观察窗口。")
    for i, (task,x0,x1) in enumerate([("place",1052,1167),("pick",1633,2055)]):
        top,bottom=axes[:,i]
        ticks=np.arange(x0,x1+1)
        layout(top,("放盒    距目标左缘的余量   /   px","取盒    复位后距目标右缘的余量   /   px")[i])
        layout(bottom,("放盒    向前推为正   /   mm","取盒    向前伸为正   /   mm")[i])
        for ax in (top,bottom):
            ax.set_xlim(x0,x1)
            ax.grid(axis="y",color="#e5eaf0")
            ax.axhline(0,color="#96a5b1",lw=1)
            if not i:
                ax.axvspan(1092,1127,color="#f8ecdb",alpha=.8)
                ax.set_xticks([1052,1072,1092,1112,1127,1144,1167])
            else:
                ax.set_xticks([1633,1717,1802,1886,1971,2055])
        top.tick_params(labelbottom=False)
        bottom.set_xlabel("历史拍号   /   30 Hz",fontproperties=font(),color=MUTED,labelpad=8)
        gap=series(boxes,task,None,"remaining")[ticks]
        gap[series(boxes,task,None,"valid")[ticks]==0] = np.nan
        top.plot(ticks,gap,color="#286e8b",lw=1.8)
        for m,color in PALETTE.items():
            y=series(rows,task,m,"ensemble_dy_mm")[ticks]
            bottom.plot(ticks,y,color=color,lw=2.1 if m in ("E2","E4-C") else 1.25,label=m)
    axes[0,0].set_ylim(-18,28)
    axes[0,1].set_ylim(-2,11)
    axes[1,1].axhline(1, color=MUTED,ls="--")
    axes[1,1].text(1640,1.045,"判据为连续 3 拍超过 1 mm",fontproperties=font(),color=MUTED)
    axes[1,1].set_ylim(-.05,1.2)
    axes[1,0].set_ylim(-2.58,2.4)
    axes[1,0].annotate("首次连续 5 拍不向前", (1092,-.01), xytext=(1054,-1.43),color=NAVY,
                       fontproperties=font(),arrowprops={"arrowstyle":"->","color":MUTED})
    axes[1,0].annotate("再次向前",(1133,.39),xytext=(1132,1.48),color=NAVY,
                       fontproperties=font(),arrowprops={"arrowstyle":"->","color":MUTED})
    handles, labels=axes[1,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="center right",bbox_to_anchor=(.96,.949),ncol=4,frameon=False)
    text(.036,.03,"余量为负表示跟踪边缘已越过目标。集成指令以当拍实测 TCP 为基准，不能跨拍相加或当作盒子的实际位移。",size=10)
    with (run/"comparison.png").open("xb") as f:
        fig.savefig(f,format="png",dpi=120)
    plt.close(fig)
    with (run/"live/extended.json").open("x") as f:
        f.write(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    logger.info("E4 扩展窗口及图表已保存 | %s",run)


if __name__ == "__main__":
    main()
