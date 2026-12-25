"""Inspect recorded multistage ACT proposals, including rejected queries. No arm I/O."""
import argparse
from collections import deque
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3

import numpy as np

from tube_box_transfer.motion.relative_tcp import decode_chunk, mean_target, tcp_poses


POSE = ("x_mm", "y_mm", "z_mm", "qx", "qy", "qz", "qw", "jaw_mm")
SOURCES = ("feedback", "first", "native", "controller", "sent")


def pose_mm(pose):
    if pose is None:
        return [None]*len(POSE)
    return [*(np.asarray(pose[:3])*1000), *pose[3:7], None if pose[7] is None else pose[7]*1000]


def joint_pose(joints, width):
    xyz, rot = tcp_poses(joints[None])
    return [*xyz[0], *rot[0], width]


def act_rows(directory):
    """Decode each chunk at its own anchor. A missing command stays missing."""
    report = json.loads((directory/"result.json").read_text())
    if "multistage" not in report or report["action_representation"] != "relative_tcp":
        raise ValueError("需要多阶段相对 TCP ACT 记录")
    entries = sorted((t, name) for name, t in report["multistage"]["entries"].items())
    horizon = report["action_horizon"]
    history = deque(maxlen=horizon)
    uri = (directory/"act_trace.sqlite3").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        has_native = db.execute("SELECT 1 FROM sqlite_master WHERE name='native_act'").fetchone()
        native_rows = dict()
        if has_native:
            for tick, name, raw in db.execute("SELECT * FROM native_act"):
                native_rows[tick] = name, np.frombuffer(raw, "<f8")
        last_stage = None
        for t, state, raw, control, sent, jaw, error in db.execute("""
                SELECT tick,qpos_f32,chunk_f32,xyz_quat_width_f64,sent_joints_f64,sent_gripper_m,error
                FROM ticks LEFT JOIN tcp_targets USING(tick) ORDER BY tick"""):
            stage = max((s for s in entries if s[0] <= t), default=(-1, "unknown"))[1]
            q = np.frombuffer(state, "<f4")
            first = native = chunk = plan = None
            if t in native_rows:
                stage, native = native_rows[t]
            if stage != last_stage:
                history.clear()
                last_stage = stage
            if raw is not None:
                chunk = np.frombuffer(raw, "<f4").reshape(horizon, 7)
                plan = decode_chunk(chunk, q[:6])
                first = plan[0]
                history.append((t, plan))
                while t-history[0][0] >= horizon:
                    history.popleft()
                if native is None:
                    aligned = np.stack([seq[t-i] for i, seq in history])
                    native = mean_target(aligned, np.exp(-.01*np.arange(len(aligned))))
            observed = joint_pose(q[:6], float(q[6]))
            controller = None if control is None else np.frombuffer(control, "<f8")
            sent_pose = None if sent is None else joint_pose(np.frombuffer(sent, "<f8"), jaw)
            yield t, stage, (observed, first, native, controller, sent_pose), chunk, plan, error


def export(directory):
    """Two CSV views of the original log. Never feed these files to an actuator."""
    summary, chunks = directory/"act_outputs.csv", directory/"act_chunks.csv"
    with summary.open("w", newline="") as dest, chunks.open("w", newline="") as full:
        per_tick, per_chunk = csv.writer(dest), csv.writer(full)
        per_tick.writerow(["tick", "stage", *(f"{s}_{k}" for s in SOURCES for k in POSE), "error"])
        per_chunk.writerow(["tick", "stage", "k", "dx_m", "dy_m", "dz_m", "rx_rad", "ry_rad", "rz_rad",
                            "jaw_m", *POSE])
        for t, stage, poses, chunk, plan, error in act_rows(directory):
            per_tick.writerow([t, stage, *(x for p in poses for x in pose_mm(p)), error])
            if chunk is not None:
                for k, (act, pose) in enumerate(zip(chunk, plan)):
                    per_chunk.writerow([t, stage, k, *act, *pose_mm(pose)])
    return summary, chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(*export(parser.parse_args().directory), sep="\n")
