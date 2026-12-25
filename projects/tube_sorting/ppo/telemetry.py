"""Bounded, ordered control log. Disk latency must not set the MoveJ cadence."""
from __future__ import annotations

from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic

from .spline import PERIOD


class StreamLog:
    """One producer, one writer. The producer sends only immutable JSON lines.

    Ordinary telemetry never waits for disk. A full queue or writer error
    aborts control. Jaw and press intent barriers run only while stationary.
    The caller checks the final drain before publishing a successful run.
    """

    def __init__(self, path):
        self.path = path
        self.pending = Queue(maxsize=32)
        self.closing = Event()
        self.error = None
        self.produced = self.written = self.slow = self.peak_depth = 0
        self.longest = 0.

    def __enter__(self):
        file = self.path.open("x", buffering=1, encoding="utf8")
        try:
            self.worker = Thread(name="ppo-jsonl", target=self._consume, args=(file,), daemon=True)
            self.worker.start()
        except BaseException:
            file.close()
            raise
        return self

    def _consume(self, file):
        try:
            with file:
                while True:
                    try:
                        row = self.pending.get(timeout=.025)
                    except Empty:
                        if self.closing.is_set() and self.pending.empty():
                            break
                        continue
                    if isinstance(row, Event):
                        file.flush()
                        row.set()
                        continue
                    t = monotonic()
                    if file.write(row) != len(row):
                        raise OSError("Incomplete JSONL write")
                    dt = monotonic() - t
                    self.longest = max(self.longest, dt)
                    self.slow += dt > 2 * PERIOD
                    self.written += 1
        except BaseException as exc:
            self.error = exc

    def check(self):
        if self.error is not None:
            raise RuntimeError("Control log writer failed") from self.error
        if self.closing.is_set() or not self.worker.is_alive():
            raise RuntimeError("Control log writer unavailable")

    def _submit(self, row):
        self.check()
        try:
            self.pending.put_nowait(row)
        except Full as exc:
            raise RuntimeError("Control log backlog exceeded 32 entries") from exc
        self.peak_depth = max(self.peak_depth, self.pending.qsize())

    def write(self, line: str):
        if not isinstance(line, str) or not line.endswith("\n"):
            raise ValueError("Expected one complete immutable log line")
        self._submit(line)
        self.produced += 1

    def flush(self):
        barrier = Event()
        self._submit(barrier)
        if not barrier.wait(timeout=.5):
            self.check()
            raise TimeoutError("Control log intent barrier timed out")
        self.check()

    def __exit__(self, kind, value, tb):
        self.closing.set()
        self.worker.join(timeout=1.)
        if kind is not None:
            return False  # preserve the primary stop reason
        if self.error is not None:
            raise RuntimeError("Control log writer failed") from self.error
        if self.worker.is_alive() or self.written != self.produced:
            raise RuntimeError("Incomplete control log at shutdown")

    def summary(self):
        return dict(rows=self.written, peak_queue=self.peak_depth,
                    peak_write_ms=self.longest*1000, writes_over_two_ticks=self.slow)
