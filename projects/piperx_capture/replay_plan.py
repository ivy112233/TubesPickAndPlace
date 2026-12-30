"""Read native feedback, find contact plateaus and time-scale one shared path."""
from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import numpy as np

from .episode import aligned_views
from .recorded_mask import source_id
from .reset import GRASP_FORCE_THRESHOLD_N, RATE, SPEED
from .signals import (ADAPTER, FPS, GRIP, IDS, JOINTS, NS, ROBOT, SERIALS, STATUS,
                      TIMEOUT_NS, check_mode, previous, ticks)
from .synchronization import VERSION

STEP = NS // RATE
GAP_RATE_MM_S = 50.
STABLE_NS = 200_000_000


@dataclass
class Plan:
    source: Path
    origin_ns: int
    time_ns: np.ndarray  # Source offset, not wall time.
    q: np.ndarray
    gap: np.ndarray  # mm
    contact: np.ndarray  # Signed N. Zero means there is no confirmed hold.
    events: list
    simulated: bool
    speed: float
    reference: bool = False
    recording_id: str = ""


def read_source(path, *, live):
    with h5py.File(path, "r") as f:
        if f.attrs.get("sync_version") != VERSION or "feedback" not in f:
            raise ValueError("需要新版示教 raw.h5，旧片没有原始力和独立时间戳")
        if ("capture_kind" in f.attrs or "replay" in f or f.attrs.get("outcome") != "success"
                or f.attrs.get("fps") != FPS or f["robot"].dtype != ROBOT):
            raise ValueError("仅接受复核成功的新版人工示教")
        config = json.loads(f.attrs["calibration"])
        sim = f.attrs["sim"]
        if (not isinstance(sim, (bool, np.bool_)) or config.get("sim") is not bool(sim)
                or config.get("adapter") != ADAPTER or json.loads(f.attrs["serials"]) != SERIALS
                or (live and sim)):
            raise ValueError("来源工位不匹配或试图在实机运行模拟片段")
        grid = f["time_ns"][:]
        if (len(grid) < 2 or len(f["robot"]) != len(grid)
                or not np.array_equal(grid, ticks(grid[0], len(grid)))):
            raise ValueError("原片时间轴损坏")
        dict(aligned_views(f, grid))
        mono = f["alignment/time_mono_ns"][:]
        native = {}
        for col, key in enumerate(IDS):
            a = native[key] = f[f"feedback/0x{key:03X}"][:]
            rx, ready = a["rx_mono_ns"], a["ready_mono_ns"]
            if (len(rx) < 2 or np.any(np.diff(rx) <= 0) or np.any(rx > ready)
                    or np.any(np.diff(rx) > TIMEOUT_NS[key]) or np.any(ready-rx > TIMEOUT_NS[key])):
                raise ValueError(f"0x{key:X} 数据不连续或时间戳异常")
            ix = previous(ready, mono, TIMEOUT_NS[key])
            if (not np.array_equal(ix, f["alignment/feedback_index"][:, col])
                    or not np.array_equal(mono-rx[ix], f["alignment/feedback_age_ns"][:, col])):
                raise ValueError("原片 CAN 时间索引不一致")
            if key in (GRIP, STATUS):
                for row in a:
                    check_mode(key, tuple(row)[2:])
            if key in (*JOINTS, GRIP):
                fields = (("gap_m", "gripper_status", "gripper_mode", "gripper_force_n")
                          if key == GRIP else a.dtype.names[2:])
                for src, dest in zip(a.dtype.names[2:], fields, strict=True):
                    if not np.array_equal(a[src][ix], f["robot"][dest]):
                        raise ValueError("原片反馈与观测不一致")
        return native, bool(sim), source_id(f)


def holds(t, gap, force, enabled):
    """Only sustained negative feedback at a stationary, enabled, non-bottomed jaw."""
    valid = (force < -GRASP_FORCE_THRESHOLD_N) & enabled & (gap > 3.)
    runs = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    for a, b in runs:
        windows = []
        for i in range(a, b):
            j = np.searchsorted(t, t[i]+STABLE_NS)
            if j >= b:
                break
            if np.ptp(gap[i:j+1]) <= .4:
                if windows and windows[-1][1] >= i:
                    windows[-1][1] = j
                else:
                    windows.append([i, j])
        for lo, hi in windows:
            if np.ptp(gap[lo:hi+1]) > 1.5:
                raise ValueError("持续受力时开度漂移过大，无法确认稳定夹持")
            yield t[lo], t[hi], float(np.median(force[lo:hi+1]))


def make_plan(path, *, speed=1., live=False, reference=False):
    if not .05 <= speed <= 1:
        raise ValueError("时间倍率应在 0.05–1 之间")
    native, sim, recording_id = read_source(path, live=live)
    # Use the station's actual SDK joint limits. This import performs no device I/O.
    from .pickup_worker import load_backend
    limits = load_backend().offline_joint_limits()
    streams = JOINTS if reference else (*JOINTS, GRIP)
    start = int(max(native[k]["rx_mono_ns"][0] for k in streams))
    end = int(min(native[k]["rx_mono_ns"][-1] for k in streams)) - start
    if end < STABLE_NS:
        raise ValueError("没有足够的共同反馈区间")
    grip = native[GRIP]
    t = grip["rx_mono_ns"]-start
    gap = grip["gap_m"]*1000
    force = grip["force_n"]
    enabled = (grip["status"] & 64) != 0
    if reference:
        # Constant simulated empty width. The live transport binds the actual fixed width.
        gap, force, enabled = np.full_like(gap, 55.), np.zeros_like(force), np.ones_like(enabled)
    if (not np.isfinite(np.r_[gap, force]).all() or gap.min() < -2 or gap.max() > 90.001
            or np.max(abs(np.diff(gap))) > 10 or np.max(abs(force)) > 32.768):
        raise ValueError("夹爪反馈超出工位可复现范围或跳变")
    gap = np.clip(gap, 0, 90)
    spans = list(holds(t, gap, force, enabled))
    if live and (not enabled.all() or (np.any((force < -GRASP_FORCE_THRESHOLD_N) &
            (gap > 3.) & (t <= STABLE_NS)) and not any(a <= 0 <= b for a,b,_ in spans))):
        raise ValueError("示教存在未使能夹爪或起点夹持不确定，拒绝实机回放")
    # Retain native contact edges and local width extrema even between two control ticks.
    corners = np.flatnonzero(np.diff(np.sign(np.diff(gap))) != 0)+1
    edges = [int(x) for a,b,_ in spans for x in (a, b)]
    knots = np.unique(np.r_[np.arange(0, end, STEP, dtype=np.int64), end, t[corners],
                            np.asarray(edges, np.int64)])
    knots = knots[(knots >= 0) & (knots <= end)]
    axes = []
    for i in range(6):
        a = native[JOINTS[i//2]]
        x = a[f"joint{i+1}_rad"]
        low, high = limits[f"joint{i+1}"]
        if (not np.isfinite(x).all() or x.min() < low or x.max() > high
                or np.max(abs(np.diff(x))) > .12):
            raise ValueError(f"关节 {i+1} 超出限位或反馈跳变，实测 {x.min():.6f} 至 "
                             f"{x.max():.6f} rad，限位 {low} 至 {high} rad")
        axes.append(np.interp(knots, a["rx_mono_ns"]-start, x))
    axis = np.array(axes).T
    width = np.interp(knots, t, gap)
    # Integrate a local time dilation. Arm and jaw always advance on the same clock.
    costs = np.maximum.reduce((np.diff(knots)/NS/speed,
                               np.max(abs(np.diff(axis, axis=0)), axis=1)/SPEED,
                               abs(np.diff(width))/GAP_RATE_MM_S))
    elapsed = np.r_[0., np.cumsum(costs)]
    # Round event boundaries up to control ticks; do not lose a short release/regrasp.
    cuts = np.unique(np.r_[0, np.searchsorted(knots, np.clip(edges, 0, end)), len(knots)-1])
    clock = [0.]
    for a, b in zip(cuts, cuts[1:]):
        count = int(np.ceil((elapsed[b]-elapsed[a])*RATE))
        clock.extend(np.linspace(elapsed[a], elapsed[b], count+1)[1:])
    ref = np.rint(np.interp(clock, elapsed, knots)).astype(np.int64)
    q = np.column_stack([np.interp(clock, elapsed, x) for x in axes])
    w = np.interp(clock, elapsed, width)
    contact = np.zeros(len(ref))
    for a,b,target in spans:
        contact[(ref >= a) & (ref <= b)] = target
    events = []
    direction, extreme = 0, w[0]
    for i, mm in enumerate(w):
        def mark(kind):
            events.append(dict(kind=kind, step=i, source_ns=int(ref[i]), gap_mm=float(mm),
                               force_n=float(contact[i])))
        if contact[i] and (not i or not contact[i-1]):
            mark("hold")
        if contact[i]:
            direction, extreme = 0, mm
            continue
        if i and contact[i-1] and not contact[i]:
            mark("release")
            if live and np.max(w[i:np.searchsorted(ref, ref[i]+500_000_000)]) < w[i-1]+.5:
                raise ValueError("示教失去夹持反馈后没有明确张开，拒绝实机回放")
        if direction <= 0 and mm-extreme >= .5:
            direction, extreme = 1, mm
            mark("open")
        elif direction >= 0 and extreme-mm >= .5:
            direction, extreme = -1, mm
            mark("close")
        elif direction*(mm-extreme) > 0:
            extreme = mm
    return Plan(Path(path).resolve(), start, ref, q, w, contact, events, sim, speed, reference, recording_id)
