"""Causal 30 Hz alignment. Never compare a camera clock directly to the host clock."""
import json

import numpy as np

from .signals import (CAMERAS, CAMERA_TIMEOUT_NS, FPS, GRIP, IDS, J12, J34, J56, JOINTS, TOP,
                      JOINT_SPAN_NS, NS, ROBOT, RYRZ, STATUS, TIMEOUT_NS, XY, ZRX, previous,
                      robot_row, ticks, validate)

VERSION = "piperx_sync_v2"
TIMING = np.dtype([
    ("rx_mono_ns", "<i8"), ("pair_mono_ns", "<i8"), ("ready_mono_ns", "<i8"),
    ("device_ms", "<f8"), ("domain", "S48"), ("sensor_timestamp_us", "<i8"),
    ("exposure_us", "<i8"),
])
NO_DEVICE_TIME = (np.nan, b"unknown", -1, -1)
FEEDBACK = {
    STATUS: [("ctrl", "u1"), ("state", "u1"), ("teach", "u1"), ("error", "<u2")],
    XY: [("x_m", "<f8"), ("y_m", "<f8")],
    ZRX: [("z_m", "<f8"), ("rx_rad", "<f8")],
    RYRZ: [("ry_rad", "<f8"), ("rz_rad", "<f8")],
    J12: [("joint1_rad", "<f8"), ("joint2_rad", "<f8")],
    J34: [("joint3_rad", "<f8"), ("joint4_rad", "<f8")],
    J56: [("joint5_rad", "<f8"), ("joint6_rad", "<f8")],
    GRIP: [("gap_m", "<f8"), ("status", "u1"), ("mode", "u1"), ("force_n", "<f8")],
}


def save_feedback(raw, history: dict) -> None:
    """Keep every decoded sample, including ones between grid ticks or outside the overlap."""
    group = raw.create_group("feedback")
    for key in IDS:
        dtype = np.dtype([("rx_mono_ns", "<i8"), ("ready_mono_ns", "<i8")] + FEEDBACK[key])
        values = [(s.received, s.stamp, *s.values) for s in history[key]]
        group[f"0x{key:03X}"] = np.asarray(values, dtype=dtype)


def camera_times(group, offset: int) -> tuple[np.ndarray, np.ndarray]:
    t = group["timing"][:]
    rx, pair, ready = (t[k] for k in ("rx_mono_ns", "pair_mono_ns", "ready_mono_ns"))
    if (len(t) != len(group["robot"]) or not np.array_equal(rx + offset, group["time_ns"][:])
            or np.any(rx > pair) or np.any(pair > ready) or np.any(np.diff(rx) < 0)
            or np.any(np.diff(ready) < 0) or np.any(np.diff(rx) > CAMERA_TIMEOUT_NS)
            or np.any(np.diff(ready) > CAMERA_TIMEOUT_NS) or np.any(ready-rx > CAMERA_TIMEOUT_NS)):
        raise ValueError(f"{group.name} 图像与时间戳不一致")
    return rx, ready


def _phase(grid, slack, cameras, can, received):
    """Shift one rigid grid within its unused tail. No shortening or per-tick warping."""
    # Search within a single frame period at approximately 1 ms resolution.
    best = None
    for shift in np.linspace(0, slack, 1 + (slack + 999_999)//1_000_000, dtype=np.int64):
        t = grid + shift
        idx = np.column_stack([np.searchsorted(ready, t, side="right")-1 for _, ready in cameras])
        age = np.column_stack([t - rx[idx[:, j]] for j, (rx, _) in enumerate(cameras)])
        span = np.ptp(age, axis=1)
        repeats = np.count_nonzero(np.diff(idx, axis=0) == 0)
        selected = {k: np.searchsorted(can[k], t, side="right")-1 for k in IDS}
        can_age = np.column_stack([t - received[k][selected[k]] for k in IDS])
        motion_age = can_age[:, [IDS.index(k) for k in (*JOINTS, GRIP)]]
        combined = np.ptp(np.column_stack((age, motion_age)), axis=1)
        if shift == 0:
            base_span, base_repeats, base_combined = span.sum(), repeats, combined.sum()
        if (span.sum() > base_span or repeats > base_repeats or combined.sum() > base_combined
                or age.max() > CAMERA_TIMEOUT_NS or np.any(can_age > [TIMEOUT_NS[k] for k in IDS])):
            continue
        score = (age.max(axis=1).sum(), combined.sum(), span.sum(), repeats)
        if best is not None and score >= best[0]:
            continue
        joint_time = [can[k][selected[k]] for k in JOINTS]
        if (np.any(np.ptp(joint_time, axis=0) >= JOINT_SPAN_NS)
                or np.any(np.ptp(motion_age[:, :3], axis=1) >= JOINT_SPAN_NS)):
            continue
        best = score, shift, idx, age, span, can_age, combined
    if best is None:
        raise ValueError("图像或 CAN 反馈过期，或三组关节反馈时间差过大")
    return best[1:]


def align(raw, history: dict, offset: int) -> None:
    """Use only published samples, with an explicit map back to every source stream."""
    can = {k: np.asarray([s.stamp for s in history[k]], dtype=np.int64) for k in IDS}
    received = {k: np.asarray([s.received for s in history[k]], dtype=np.int64) for k in IDS}
    kind = raw.attrs.get("capture_kind")
    camera_keys = (TOP,) if kind == "d455_reference" else CAMERAS
    cameras = [camera_times(raw[k], offset) for k in camera_keys]
    streams = [*can.values(), *(ready for _, ready in cameras)]
    if any(not len(s) for s in streams):
        raise ValueError("示范不完整")
    start, stop = max(s[0] for s in streams), min(s[-1] for s in streams)
    # ticks() rounds each timestamp down to nanoseconds, including the last one.
    n = ((stop-start+1)*FPS-1)//NS + 1
    if n < 2:
        raise ValueError("没有完整的观测与下一拍标签")
    grid = ticks(start, n)
    shift, frames, ages, span, can_age, combined = _phase(grid, stop-grid[-1], cameras, can, received)
    grid += shift
    indices = np.column_stack([previous(can[k], grid, TIMEOUT_NS[k]) for k in IDS])
    rows = np.empty(n, dtype=ROBOT)
    for i, t in enumerate(grid):
        selected = {k: history[k][j] for k, j in zip(IDS, indices[i])}
        validate(selected, t, replay=kind in ("host_replay", "d455_reference"))
        rows[i] = robot_row(selected, offset)
    sync = raw.create_group("alignment")
    sync.attrs.update(camera_order=json.dumps(camera_keys),
                      feedback_order=json.dumps([f"0x{k:03X}" for k in IDS]),
                      phase_shift_ns=int(shift))
    sync["time_mono_ns"] = grid
    sync["feedback_index"] = indices
    sync["feedback_age_ns"] = can_age
    sync["vision_robot_span_ns"] = combined
    sync["frame_index"] = frames
    sync["frame_age_ns"] = ages
    sync["camera_span_ns"] = span
    sync["frame_reused"] = np.diff(frames, axis=0, prepend=frames[:1]-1) == 0
    raw["time_ns"] = grid + offset
    raw["robot"] = rows
