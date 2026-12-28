"""Lossless per-query ACT evidence. A SQLite transaction publishes one complete tick."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from dataclasses import dataclass
from pathlib import Path
import sqlite3

import cv2
import numpy as np


class TickTiming:
    """Monotonic stage boundaries only. Compute and export durations after control exits."""
    stages = ("feedback", "capture", "preprocess", "ipc_send", "inference_wait",
              "decode_ensemble", "ik", "limits", "send_joints", "send_gripper", "action_log")

    def __init__(self, tick, scheduled, started, deadline):
        self.tick, self.scheduled, self.started, self.deadline = tick, scheduled, started, deadline
        self.starts = {"feedback": started}
        self.checked = None
        self.done = None
        self.error = None

    def row(self):
        row = dict(tick=self.tick, start_late_ms=(self.started-self.scheduled)*1000,
                   budget_ms=(self.deadline-self.started)*1000, error=self.error)
        if self.checked is not None:
            row.update(pre_dispatch_ms=(self.checked-self.started)*1000,
                       margin_ms=(self.deadline-self.checked)*1000)
        if self.done is not None:
            row["total_ms"] = (self.done-self.started)*1000
        stages = list(self.starts.items())
        for (stage, begin), end in zip(stages, [t for _, t in stages[1:]]+[self.done]):
            if end is not None:
                row[stage+"_ms"] = (end-begin)*1000
        return row


@dataclass
class ActTick:
    tick: int
    started_s: float
    camera_stamps_s: tuple
    joint_stamp_s: float
    grip_stamp_s: float
    frames: tuple
    state: np.ndarray
    chunk: np.ndarray | None = None
    ensemble: np.ndarray | None = None
    sent_joints: np.ndarray | None = None
    sent_width_m: float | None = None
    error: str | None = None
    ensemble_tcp: np.ndarray | None = None
    base_chunk: np.ndarray | None = None
    policy_stage: str | None = None
    native_tcp: np.ndarray | None = None
    pick_routes: np.ndarray | None = None
    ensemble_count: int | None = None


class ActTrace:
    def __init__(self, path: Path, horizon: int, *, relative_tcp=False, hybrid=False, multistage=False,
                 pick_routes=False):
        if hybrid and not relative_tcp:
            raise ValueError("双模型记录要求末端位姿")
        if multistage and (hybrid or not relative_tcp):
            raise ValueError("多阶段记录要求独立的相对末端 ACT")
        if pick_routes and (hybrid or multistage or not relative_tcp):
            raise ValueError("取盒阶段记录要求独立的相对末端 ACT")
        self.path = path
        self.horizon = horizon
        self.schema_version = 4 if multistage else 3 if hybrid else 2 if relative_tcp else 1
        if pick_routes:
            self.schema_version = 5
        self.pending = deque()
        self.saved = 0
        self.timings = []
        self.timing_path = path.with_name("timing.csv")

    def __enter__(self):
        # A run directory is unique. Never append another trial to an existing trace.
        self.path.touch(exist_ok=False)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")
            self.db.execute("""CREATE TABLE ticks (
                tick INTEGER PRIMARY KEY, started_mono_s REAL NOT NULL,
                d455_mono_s REAL NOT NULL, d435_mono_s REAL NOT NULL,
                joints_unix_s REAL NOT NULL, gripper_unix_s REAL NOT NULL,
                d455_png BLOB NOT NULL, d435_png BLOB NOT NULL, qpos_f32 BLOB NOT NULL,
                chunk_f32 BLOB, ensemble_f64 BLOB, sent_joints_f64 BLOB, sent_gripper_m REAL,
                error TEXT)""")
            if self.schema_version == 3:
                self.db.execute("CREATE TABLE base_chunks (tick INTEGER PRIMARY KEY, chunk_f32 BLOB NOT NULL)")
            if self.schema_version >= 2:
                self.db.execute("CREATE TABLE tcp_targets (tick INTEGER PRIMARY KEY, xyz_quat_width_f64 BLOB NOT NULL)")
            if self.schema_version == 4:
                self.db.execute("""CREATE TABLE native_act (
                    tick INTEGER PRIMARY KEY, stage TEXT NOT NULL, xyz_quat_width_f64 BLOB NOT NULL)""")
            if self.schema_version == 5:
                self.db.execute("""CREATE TABLE pick_routes (
                    tick INTEGER PRIMARY KEY, phase_mask_u8 BLOB NOT NULL, ensemble_count INTEGER)""")
            self.db.execute(f"PRAGMA user_version={self.schema_version}")
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="act-trace")
        except BaseException:
            self.db.close()
            raise
        return self

    def check_ready(self) -> None:
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()
        # Reserve a slot before starting the next query, outside the command path.
        if len(self.pending) >= 30:
            raise RuntimeError("ACT 逐拍记录写入积压，已停止验证")

    def submit(self, row: ActTick) -> None:
        self.pending.append(self.pool.submit(self._write, row))

    def _write(self, row: ActTick) -> None:
        images = []
        for frame in row.frames:
            # Set strategy after compression, which otherwise resets it to zlib's
            # default. RLE keeps both camera streams lossless at lower CPU cost.
            ok, png = cv2.imencode(".png", frame, [
                cv2.IMWRITE_PNG_COMPRESSION, 1,
                cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE,
            ])
            if not ok:
                raise OSError("无法编码 ACT 观测帧")
            images.append(png.tobytes())

        def blob(value, dtype):
            return None if value is None else np.asarray(value, dtype=dtype).tobytes()

        if row.chunk is not None and row.chunk.shape != (self.horizon, 7):
            raise ValueError("ACT 记录的动作块形状不匹配")
        if self.schema_version == 3 and row.chunk is not None:
            if row.base_chunk is None or row.base_chunk.shape != (self.horizon, 7):
                raise ValueError("双模型记录缺少原版动作块")
        with self.db:
            self.db.execute("INSERT INTO ticks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                row.tick, row.started_s, *row.camera_stamps_s, row.joint_stamp_s, row.grip_stamp_s,
                *images, blob(row.state, "<f4"), blob(row.chunk, "<f4"), blob(row.ensemble, "<f8"),
                blob(row.sent_joints, "<f8"), row.sent_width_m, row.error))
            if row.base_chunk is not None:
                self.db.execute("INSERT INTO base_chunks VALUES (?,?)", (row.tick, blob(row.base_chunk, "<f4")))
            if row.ensemble_tcp is not None:
                self.db.execute("INSERT INTO tcp_targets VALUES (?,?)", (row.tick, blob(row.ensemble_tcp, "<f8")))
            if self.schema_version == 4 and row.native_tcp is not None:
                self.db.execute("INSERT INTO native_act VALUES (?,?,?)", (
                    row.tick, row.policy_stage, blob(row.native_tcp, "<f8")))
            if self.schema_version == 5 and row.pick_routes is not None:
                self.db.execute("INSERT INTO pick_routes VALUES (?,?,?)", (
                    row.tick, blob(row.pick_routes, "u1"), row.ensemble_count))
        self.saved += 1

    def __exit__(self, exc_type, exc_value, traceback):
        # The caller leaves the arm/hold context before draining pending image writes.
        with closing(self.db):
            self.pool.shutdown(wait=True)
            if self.timings:
                columns = ["tick", "start_late_ms", "budget_ms", *[k+"_ms" for k in TickTiming.stages],
                           "pre_dispatch_ms", "margin_ms", "total_ms", "error"]
                with self.timing_path.open("x", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=columns)
                    writer.writeheader()
                    writer.writerows(t.row() for t in self.timings)
            for future in self.pending:
                future.result()
