"""Held-out object-edge audit on raw D455 recordings. Never imported by training."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from common.diagnostics import configure_logging
from ..e2.events import schedule
from ..prepare import SOURCES, manifest, sha256
from .cache import E2, source
from .features import target_box

WINDOWS = {("place", "push_end"): "放盒推送末拍", ("place", "tail"): "放盒末段",
           ("pick", "push_end"): "取盒反推末拍", ("pick", "reach"): "取盒伸爪"}


def reference(task, bgr, v):
    """Independent RGB scan-line vote, no prompt x, marked frame or prior track."""
    left = 53
    band = bgr[max(0, v-60):v+60, left:340]
    blue, green, red = cv2.split(band.astype(np.int16))
    # Exclude white, black and brown rails. The raw recording has no green ink.
    mask = (((red > 95) & (red-green > 45) & (blue+14 > green)) |
            ((green > 90) & (green-np.maximum(red, blue) > 27)) |
            ((green > 95) & (np.minimum(green, red)-blue > 44) & (green*4 > red*3)))
    # Each row votes at its first or last run of six adjacent pixels.
    sums = np.pad(np.cumsum(mask, axis=1), ((0, 0), (1, 0)))
    runs = sums[:, 6:] - sums[:, :-6] == 6
    rows = runs[runs.any(axis=1)]
    if len(rows) < 18:
        return None
    lo = rows.argmax(axis=1)
    hi = mask.shape[1] - rows[:, ::-1].argmax(axis=1)
    edges = lo if task == "place" else hi
    q = .1 if task == "place" else .9
    edge = int(np.quantile(edges, q, method="nearest"))
    if (np.count_nonzero(abs(edges-edge) <= 4) < 10 or
            not 12 <= np.median(hi-lo) <= 130 or edge in (0, mask.shape[1])):
        return None
    return left + edge


def windows(task, episode):
    n, events = episode["frames"], episode["events"]
    for kind, name in WINDOWS:
        if task != kind:
            continue
        start = n-30 if name == "tail" else events[name]-15
        if not (0 <= start <= n-30 and (name != "tail" or start > events["push_end"])):
            raise ValueError("Invalid event window")
        yield name, range(start, start+30)


def audit_video(task, episode, video, prompt, tracks, indices):
    """Use the exact raw index of each tick, including repeated source frames."""
    n = episode["frames"]
    if (tracks.shape != (n, 6) or indices.shape != (n,) or indices[0] < 0 or
            not np.issubdtype(indices.dtype, np.integer) or np.any(np.diff(indices) < 0) or
            not np.isfinite(tracks).all() or np.any((tracks[:, 4] < 0) | (tracks[:, 4] > 1))):
        raise ValueError("Invalid D455 cache")
    axis, sign = (0, 1) if task == "place" else (2, -1)
    goal = float(target_box(task, prompt)[axis])
    v = int((prompt[1]+prompt[3])//2)
    current = -1
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        for name, ticks in windows(task, episode):
            for tick in ticks:
                frame = int(indices[tick])
                if frame < current:
                    raise ValueError("Overlapping event windows")
                if frame > current:
                    while current < frame:
                        if not cap.grab():
                            raise ValueError(f"Missing D455 frame in {video}")
                        current += 1
                    ok, raw = cap.retrieve()
                    if not ok or raw.shape != (480, 640, 3):
                        raise ValueError(f"Invalid D455 image in {video}")
                    proxy = reference(task, raw, v)
                z = tracks[tick]
                obs = float(z[axis]) if z[4] > 0 else None
                paired = obs is not None and proxy is not None
                yield dict(task=task, trial=episode["trial"], window=name, tick=tick,
                           video_index=frame, edge="left" if axis == 0 else "right_exclusive",
                           goal_px=goal, raw_proxy_px=proxy, tracked_px=obs, confidence=float(z[4]),
                           age=int(z[5]), error_px=obs-proxy if paired else None,
                           remaining_raw_px=sign*(proxy-goal) if proxy is not None else None,
                           remaining_track_px=sign*(obs-goal) if obs is not None else None)
    finally:
        cap.release()


def inspect(run, task):
    folder = run/"cache"/task
    _, rows, held = manifest(task)
    meta = json.loads((folder/"manifest.json").read_text())
    split = json.loads(schedule(E2, task, False).read_text())
    full = json.loads(schedule(E2, task, True).read_text())
    if (meta["task"] != task or len(held) != 5 or split["validation_trials"] != held or
            meta["held"] != held or full["task"] != task or meta["audit_sha256"] != SOURCES[task][2] or
            meta["sources"]["tracker.py"] != sha256(Path(__file__).with_name("tracker.py"))):
        raise ValueError("Unexpected split, tracker, or manifest")
    for t in held:
        row = rows[t-1]
        episode = full["episodes"][t-1]
        info = meta["episodes"][t-1]
        data = folder/f"{t:02d}.npz"
        video = source(task, row)/"global_d455.mp4"
        if not (t == episode["trial"] == row["trial"] == info["trial"]
                and row["source"] == info["source"] and episode["frames"] == info["frames"]
                and info["tracks_sha256"] == sha256(data) and info["video_sha256"] == sha256(video)):
            raise ValueError(f"Mismatched episode for {task} {t}")
        with np.load(data, allow_pickle=False) as f:
            if not np.array_equal(f["prompt"], info["prompt"]):
                raise ValueError("Unexpected cached prompt")
            yield from audit_video(task, episode, video, f["prompt"], f["tracks"], f["indices"])


def mean(a):
    x = [v for v in a if v is not None]
    return float(np.mean(x)) if x else None


def summarize(rows):
    paired = [r for r in rows if r["error_px"] is not None]
    zero = [r for r in paired if r["remaining_track_px"] == 0]
    raw = [r["raw_proxy_px"] for r in rows if r["raw_proxy_px"] is not None]
    return dict(task=rows[0]["task"], trial=rows[0]["trial"], window=rows[0]["window"],
                ticks=len(rows), distinct_frames=len({r["video_index"] for r in rows}),
                tracked=sum(r["tracked_px"] is not None for r in rows), reference=len(raw),
                paired=len(paired), bias_px=mean(r["error_px"] for r in paired),
                mae_px=mean(abs(r["error_px"]) for r in paired),
                worst_px=max((abs(r["error_px"]) for r in paired), default=None),
                raw_median_px=float(np.median(raw)) if raw else None,
                raw_span_px=max(raw)-min(raw) if raw else None,
                tracked_mean_px=mean(r["tracked_px"] for r in paired),
                raw_mean_px=mean(r["raw_proxy_px"] for r in paired),
                zero_gap=len(zero), zero_raw_gt2=sum(abs(r["remaining_raw_px"]) > 2 for r in zero),
                max_age=max(r["age"] for r in rows))


def report(stats):
    def fmt(x):
        return "—" if x is None else f"{x:.2f}"

    lines = [
        "# D455 盒盖外缘的独立离线核对", "",
        "只核对每个任务原留出的 5 条专家示范，未将本表用于训练或模型选择。"
        "按 E2 命令时间轴在 push_end 和 reach 取 [−15, +15) 拍，另检查放盒最后 30 拍。"
        "末段是否稳定可从逐轨迹原片外缘极差判断。使用每拍缓存对应的原始视频帧，重复帧保留，"
        "相邻帧和重复帧均不作为独立试次。", "",
        "放盒取左缘，取盒取右侧半开边界。原片代理从未画框的 640×480 图像直接读数。"
        "仅用提示框纵坐标选取上下各 60 px 的带状区域，水平范围 [53, 340)。"
        "每行按 RGB 通道差寻找至少连续 6 个盒盖像素，放盒取最左点的第 10 百分位，"
        "取盒取最右边界的第 90 百分位。有效行不足 18、前缘附近 ±4 px 支持不足 10 行、"
        "色带宽度异常或触碰裁剪边界时留空。该读数不使用目标横坐标、跟踪结果、未来帧或颜色标签。", "",
        "跟踪有效要求置信度大于零。误差为跟踪值减原片代理，正数表示跟踪边缘偏右，"
        "仅在两者都有观测时统计。下表边缘位置、偏差和平均绝对误差先逐条取均值，再按有配对的轨迹等权平均。"
        "后两列检查跟踪剩余距离为零时，原片代理是否仍距离目标超过 2 px。", "",
        "| 窗口 | 配对轨迹 | 跟踪可见 | 原片可见 | 配对拍数 | 跟踪边缘 px | 原片边缘 px | 偏差 px | MAE px | 报零拍数 | 报零且原片差 >2 px |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, title in WINDOWS.items():
        group = [r for r in stats if (r["task"], r["window"]) == key]
        if len(group) != 5:
            raise ValueError("Incomplete trial grid")
        n = sum(r["ticks"] for r in group)
        pairs = sum(r["paired"] > 0 for r in group)
        counts = [f"{sum(r[k] for r in group)}/{n}" for k in ("tracked", "reference", "paired")]
        values = [fmt(mean(r[k] for r in group)) for k in ("tracked_mean_px", "raw_mean_px", "bias_px", "mae_px")]
        zeros = [str(sum(r[k] for r in group)) for k in ("zero_gap", "zero_raw_gt2")]
        lines.append("| " + " | ".join([title, f"{pairs}/5", *counts, *values, *zeros]) + " |")
    lines += [
        "", "原片代理和跟踪器来自同一台相机，均可能受反光、遮挡及透视影响。"
        "绿线恰好遮住前缘时，跟踪器用绿线中心估计边缘。合成直边测试中，放盒横向偏差在"
        " −4 至 +3 px 时可能报零。原片代理也可能偏向可见色带内部。"
        "本核对无法单独分离绿框造成的偏差，不提供真实接触位置、物理外伸量或闭环成功率。", "",
        "[逐条轨迹统计](per_trial.csv) · [逐拍边缘、剩余距离与缺失记录](per_tick.csv)", "",
        "逐拍 remaining 列沿推送方向为正时表示尚有距离，为负时表示已越过目标。空单元表示缺测。", "",
        f"核对脚本 SHA256 `{sha256(Path(__file__))}`", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    logger = configure_logging("tube_box_transfer", color=False)
    cv2.setNumThreads(1)
    records = [r for task in ("place", "pick") for r in inspect(run, task)]
    grouped = {}
    for row in records:
        grouped.setdefault((row["task"], row["window"], row["trial"]), []).append(row)
    stats = [summarize(rows) for rows in grouped.values()]
    text = report(stats)
    out = run/"quality"
    out.mkdir(exist_ok=False)
    for file, rows in (("per_tick.csv", records), ("per_trial.csv", stats)):
        with (out/file).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out/"README.md").write_text(text)
    logger.info("D455 盒盖边缘核对 | %d 个窗口、%d 拍 | %s", len(stats), len(records), out)


if __name__ == "__main__":
    main()
