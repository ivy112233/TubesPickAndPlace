"""Offline time-aligned recording replay. No SDK, hardware or control imports."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from tube_sorting.common.calibration.camera.transforms import from_pose
from .policy import ROOT, require, STEPS

DATA = ROOT / "reference"
A = DATA / "A"
PAIR = ("AG4", "BE4")

def require_reference() -> None:
    require((A / "arm_state.csv").is_file(),
            "缺少 Grid02 A 臂原始录制，无法执行历史回放。实机模式使用当前标定和现场观测。")


def encode(data: dict) -> str:
    return json.dumps(data, default=lambda v: v.tolist(), ensure_ascii=False, allow_nan=False)


def save(path: Path, data: dict) -> None:
    with path.open("x") as f:
        f.write(json.dumps(json.loads(encode(data)), ensure_ascii=False, indent=2) + "\n")


def table(name: str) -> list[dict]:
    with (A / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def times(rows: list[dict]) -> np.ndarray:
    t = np.array([int(r["host_monotonic_ns"]) for r in rows])
    require((np.diff(t) > 0).all(), "Non-monotonic timestamps")
    return t


def frames(name: str, indices: set) -> dict:
    cap = cv2.VideoCapture(str(A / (name + ".mp4")))
    result = {}
    try:
        require(cap.isOpened(), "Missing recording " + name)
        for i in range(max(indices) + 1):
            require(cap.grab(), "Video truncated")
            if i in indices:
                ok, bgr = cap.retrieve()
                require(ok, "Frame decode failed")
                result[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return result


def schedule(states: list, w_times: np.ndarray, side_times: np.ndarray) -> dict:
    # Legacy MoveL/force regulation and V5 have different clocks. Anchor
    # correspondence to recorded events, using no states as actor features.
    with (DATA / "events.csv").open() as stream:
        evt = {r["event"]: int(r["wrist_index"]) for r in csv.DictReader(stream) if r["arm"] == "A"}
    lift = evt["lift"]
    z = np.array([float(s["flange_z_m"]) for s in states])
    indices = np.abs(times(states) - w_times[lift]).argmin()
    reached = indices + int(np.flatnonzero(z[indices:] >= z[indices] + .036)[0])
    hold = int(abs(w_times - int(states[reached]["host_monotonic_ns"])).argmin())
    knots = {
        "pick": ([0, 18, 39, 42, 68, 86],
                 [evt["descent"], evt["after_descent"], evt["after_close"], lift, hold, hold + 18]),
        "place": ([0, 66, 74, 81, 104],
                  [evt["before_release"] - 66, evt["before_release"], evt["after_release"],
                   evt["lift_after_release"], evt["close_for_press"] - 10]),
    }
    result = {}
    for stage, (k, i) in knots.items():
        values = np.rint(np.interp(np.arange(STEPS[stage]), k, i)).astype(int)
        # Skip gaps rather than reuse a camera or extrapolate a robot state.
        arm = times(states)
        chosen = []
        last_side = -1
        for index in values:
            start = max(int(index), chosen[-1] + 1 if chosen else 0)
            for candidate in range(start, start + 3):
                t = w_times[candidate]
                j = int(np.abs(side_times - t).argmin())
                if (j > last_side and abs(side_times[j] - t) <= 1e9 / 60
                        and np.min(abs(arm - t)) <= 1e9 / 60):
                    chosen.append(candidate)
                    last_side = j
                    break
            else:
                raise ValueError("Recording gap at wrist frame " + str(index))
        result[stage] = chosen
    return result


def pair_frames(selected: list, w: list, s: list, states: list) -> dict:
    wt, st, arm = map(times, (w, s, states))
    result = {}
    last = -1
    for i in selected:
        j = max(last + 1, int(abs(st - wt[i]).argmin()))
        n = int(abs(arm - wt[i]).argmin())
        for frame, index in ((w[i], i), (s[j], j)):
            require(frame["is_fill"] == "0" and int(frame["video_index"]) == index,
                    "Invalid/filler video frame")
        row = states[n]
        delta = float(st[j] - wt[i]) / 1e6
        arm_delta = float(arm[n] - wt[i]) / 1e6
        require(abs(delta) <= 1000 / 60 and abs(arm_delta) <= 1000 / 60, "Unsynchronized recording")
        require(row["arm_status"] == row["err_code"] == "0", "Recorded robot fault")
        pose = np.array([float(row[k]) for k in ("flange_x_m", "flange_y_m", "flange_z_m",
                                                "roll_rad", "pitch_rad", "yaw_rad")])
        result[i] = dict(wrist_index=i, side_index=j, state_index=n, side_ms=delta,
                         state_ms=arm_delta, measured_pose=pose, width_m=float(row["width_m"]),
                         force_n=float(row["force_n"]))
        last = j
    return result
