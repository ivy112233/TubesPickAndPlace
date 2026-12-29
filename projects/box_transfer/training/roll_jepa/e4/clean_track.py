"""Exploratory E4 ablation. Measure on unmarked D455 frames before rendering."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from common.diagnostics import configure_logging
from ..prepare import sha256
from .cache import source
from .data import index
from .features import target_box
from .tracker import Tracker, _BRIDGE, _OPEN


class CleanTracker(Tracker):
    """Keep the frozen association logic, removing ink masking and snapping only."""

    def _contours(self, image):
        # Union of the station's lid hues. Reject white surfaces, dark hardware
        # and the orange-brown table rails independently of the lid identity.
        l, t, right, bottom = self.roi
        hsv = cv2.cvtColor(image[t:bottom, l:right], cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (20, 65, 65), (88, 255, 255))
        m |= cv2.inRange(hsv, (170, 75, 55), (179, 255, 255))
        m |= cv2.inRange(hsv, (0, 85, 80), (6, 255, 255))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _OPEN)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _BRIDGE)
        return cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                                offset=(l, t))[0]

    def _candidate(self, contour):
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if not (22 <= w <= 1.38*self.w and 20 <= h <= 1.38*self.h
                and area > max(550, .31*w*h)):
            return None
        a, t, c, b = self.prompt
        r, bottom = x+w, y+h
        edge = r if self.pick else x
        ref = self.prompt if self.last is None else self.last
        dx = abs(edge-ref[2 if self.pick else 0])
        support = min(1., area/(self.w*self.h*.83))
        if self.last is None:
            # A pick must appear at the source. A placement enters the table
            # from the right. Ignore parked boxes outside this transfer lane.
            if (support < .42 or abs(y+bottom-t-b) > 60 or
                    (dx > 14 if self.pick else not a-22 <= x <= max(a+30, 245))):
                return None
        elif dx > 14 + min(self.age*3, 105):
            return None
        # During approach the arm can obscure the entire leading side and
        # leave just the trailing fragment. A well-supported lid can move
        # either way, including back to the source after a reset.
        elif self.pick and support < .62 and (r < c-8 or r < ref[2]-5):
            return None
        if support < .42 and (dx > 12 or self.age > 7):
            return None
        # During partial occlusion avoid replacing a full lid by a fragment.
        if r-x < .93*self.w:
            if self.pick:
                x = max(0, r-self.w)
            else:
                r = min(640, x+self.w)
        if bottom-y < .9*self.h:
            y, bottom = ref[1], ref[3]
        if abs(y+bottom-t-b) > 76:
            return None
        score = support - .004*abs(y+bottom-t-b) - .003*dx
        return score, (x, y, r, bottom), support


def replay(video, task, prompt, indices):
    tracker = CleanTracker(task, prompt)
    tracks = np.empty((len(indices), 6), np.float32)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    current = -1
    try:
        for tick, frame in enumerate(indices):
            if frame > current:
                while current < frame:
                    if not cap.grab():
                        raise ValueError(f"Missing frame in {video}")
                    current += 1
                ok, raw = cap.retrieve()
                if not ok:
                    raise ValueError(f"Decode failure in {video}")
            tracks[tick] = tracker.step(raw)
    finally:
        cap.release()
    return tracks


def process(job):
    run, task, row = job
    name = f"{row['trial']:02d}.npz"
    original = run/"cache"/task/name
    video = source(task, row)/"global_d455.mp4"
    if sha256(original) != row["tracks_sha256"] or sha256(video) != row["video_sha256"]:
        raise ValueError(f"Changed cache or video for {task}/{name}")
    with np.load(original, allow_pickle=False) as f:
        indices, prompt = f["indices"], f["prompt"]
    if (indices.shape != (row["frames"],) or indices[0] < 0 or np.any(np.diff(indices) < 0)
            or not np.issubdtype(indices.dtype, np.integer) or prompt.tolist() != row["prompt"]):
        raise ValueError(f"Invalid metadata for {task}/{name}")
    tracks = replay(video, task, prompt, indices)
    dest = run/"clean"/"tracks"/task/name
    with dest.open("xb") as out:
        np.savez_compressed(out, tracks=tracks, prompt=prompt)
    return dict(task=task, trial=row["trial"], frames=len(tracks), prompt=row["prompt"],
                tracked=int((tracks[:, 4] > 0).sum()), tracks_sha256=sha256(dest),
                original_sha256=row["tracks_sha256"], video_sha256=row["video_sha256"])


def compare(run):
    # Only after all trajectory caches are complete, read diagnostic windows.
    out = run/"clean"
    with (run/"quality"/"per_tick.csv").open() as f:
        rows = list(csv.DictReader(f))
    lookup = {}
    groups = {}
    for row in rows:
        task, trial, tick = row["task"], int(row["trial"]), int(row["tick"])
        key = task, trial
        if key not in lookup:
            name = f"{trial:02d}.npz"
            with np.load(out/"tracks"/task/name) as f, np.load(run/"cache"/task/name) as old:
                lookup[key] = f["tracks"], target_box(task, f["prompt"]), old["indices"]
        tracks, target, indices = lookup[key]
        axis, sign = (0, 1) if task == "place" else (2, -1)
        if indices[tick] != int(row["video_index"]) or target[axis] != float(row["goal_px"]):
            raise ValueError("Quality windows disagree with D455 indices or goals")
        z = tracks[tick]
        edge = float(z[axis]) if z[4] > 0 else None
        gap = sign*(edge-float(target[axis])) if edge is not None else None
        row.update(clean_edge_px=edge, clean_gap_px=gap, clean_confidence=float(z[4]),
                   clean_age=int(z[5]), clean_error_px=None)
        if row["raw_proxy_px"] and edge is not None:
            row["clean_error_px"] = edge - float(row["raw_proxy_px"])
        groups.setdefault((task, row["window"]), []).append(row)
    with (out/"per_tick.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# 探索性消融：先跟踪再画框", "",
        "复用 E4 缓存的提示框、原片和每拍帧序号。取消绿线擦除、边缘吸附及对应降权，"
        "保持候选筛选、局部搜索、丢失处理和前缘定义。全部原片跟踪完成后才读取原有留出诊断。", "",
        "| 任务 | 窗口 | 原跟踪可见 | 原片跟踪可见 | 原跟踪报零 | 原片跟踪报零 | 同拍配对数 | 原 MAE px | 原片 MAE px |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if len(groups) != 4:
        raise ValueError("Missing quality windows")
    for (task, window), batch in groups.items():
        n = len(batch)
        if n != 150 or len({r["trial"] for r in batch}) != 5:
            raise ValueError("Expected 5×30 ticks")
        old = [float(r["remaining_track_px"]) for r in batch if r["remaining_track_px"]]
        new = [r["clean_gap_px"] for r in batch if r["clean_gap_px"] is not None]
        pairs = [r for r in batch if r["error_px"] and r["clean_error_px"] is not None]
        errors = ["%.2f" % np.mean([abs(float(r[k])) for r in pairs]) if pairs else "—"
                  for k in ("error_px", "clean_error_px")]
        lines.append(f"| {task} | {window} | {len(old)}/{n} | {len(new)}/{n} | {old.count(0)} | "
                     f"{new.count(0)} | {len(pairs)} | {errors[0]} | {errors[1]} |")
    lines += ["", "报零只统计可见且剩余像素恰好为零的拍。MAE 按三方均可见的拍计算，"
              "参考沿用独立 RGB 色带代理。相邻拍相关，读数不代表闭环停止精度或成功率。"
              "本消融在观察留出诊断后追加。[逐拍明细](per_tick.csv)", ""]
    (out/"README.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run = args.run
    logger = configure_logging("tube_box_transfer", color=False)
    cv2.setNumThreads(1)
    out = run/"clean"/"tracks"
    tasks = ("place", "pick")
    jobs = [(run, task, row) for task in tasks for row in index(run, task)]
    for task in tasks:
        (out/task).mkdir(exist_ok=False, parents=True)
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, record in enumerate(pool.map(process, jobs), start=1):
            records.append(record)
            if i % 10 == 0:
                logger.info("D455 原片跟踪 | %d/%d", i, len(jobs))
    manifest = dict(code_sha256=sha256(Path(__file__)),
                    tracker_sha256=sha256(Path(__file__).with_name("tracker.py")), episodes=records)
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    compare(run)
    logger.info("画框前后跟踪对照 | %s", out.parent)


if __name__ == "__main__":
    main()
