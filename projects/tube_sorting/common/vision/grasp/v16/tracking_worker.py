"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

from collections import deque

from concurrent.futures import ThreadPoolExecutor, TimeoutError

from contextvars import copy_context

from dataclasses import dataclass, replace

from functools import wraps

import math

import threading

import time

from typing import Callable

from .execution_hooks import ExecutionCancelled, current_execution_hooks

class TrackingShutdownError(RuntimeError):
    """A stuck worker forbids model reuse and automatic recovery motion."""


class TrackingReanchorRequired(RuntimeError):
    """Request a current-position hold before rebuilding causal queries."""

    def __init__(self, session, reason: str) -> None:
        super().__init__(f"TAPIR stationary reanchor required: {reason}")
        self.session = session
        self.reason = reason


class TrackingWorker:
    """Keep preload, binding, reanchoring and inference on one model thread."""

    def __init__(self) -> None:
        self._local = threading.local()
        self._fault: TrackingShutdownError | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="piper-tapir",
            initializer=self._mark_thread,
        )

    def _mark_thread(self) -> None:
        self._local.owner = True

    def submit(self, operation):
        """Carry the caller's cancellation, camera and preview hook context."""
        if self._fault is not None:
            raise self._fault
        return self._executor.submit(copy_context().run, operation)

    def call(self, operation):
        """Run serially, avoiding recursive submissions from the model thread."""
        if self._fault is not None:
            raise self._fault
        if getattr(self._local, "owner", False):
            return operation()
        return self.submit(operation).result()

    def disable(self, error: TrackingShutdownError) -> None:
        """Latch a failed shutdown; only a fresh application may reuse TAPIR."""
        self._fault = error

    def close(self) -> None:
        """Release a worker after its tracking sessions have stopped."""
        self._executor.shutdown(wait=True, cancel_futures=True)


_WORKER = TrackingWorker()


def tracking_worker() -> TrackingWorker:
    """Return the process's single owner of the cached causal TAPIR model."""
    return _WORKER


def on_tracking_thread(method):
    """Dispatch model operations while keeping direct offline trackers usable."""
    @wraps(method)
    def dispatched(self, *args, **kwargs):
        worker = getattr(self, "worker", None)
        operation = lambda: method(self, *args, **kwargs)
        return operation() if worker is None else worker.call(operation)
    return dispatched


@dataclass(frozen=True)
class TrackingResult:
    """One coherent accepted image and target, never a mutable tracker view."""

    frame: object
    center: tuple[float, float]
    radius_px: float
    points: int
    completed_s: float
    processing_ms: float
    inference_ms: float
    close_debug: dict | None = None
    fps: float = 0.0
    reanchor_reason: str | None = None


class MotionTrackingSession:
    """Continuously track latest frames while motion polls only health.

    There is no frame backlog and no sleep tied to the GUI or motion poll.
    Only this worker reads the job's camera lease while the session is active.
    Exceptions and stale acquisition timestamps are latched until the session
    ends; a previous valid target cannot authorize continued motion.
    """

    def __init__(self, worker: TrackingWorker,
                 update: Callable[[], TrackingResult], maximum_age_s=0.25):
        if not math.isfinite(maximum_age_s) or not 0 < maximum_age_s <= 0.25:
            raise ValueError("tracking result timeout must be in (0, 0.25] s")
        self.worker = worker
        self.update = update
        self.maximum_age_s = float(maximum_age_s)
        self._stop = threading.Event()
        self._condition = threading.Condition()
        self._latest: TrackingResult | None = None
        self._error: BaseException | None = None
        self._future = None
        self._times = deque(maxlen=30)

    def _publish_status(self, result=None) -> None:
        hooks = current_execution_hooks()
        if hooks is not None:
            hooks.on_status({
                "tracking_active": result is not None,
                "tracking_fps": 0.0 if result is None else result.fps,
                "tracking_frame_timestamp_s": (
                    None if result is None else result.frame.timestamp
                ),
                "tracking_processing_ms": (
                    0.0 if result is None else result.processing_ms
                ),
            })

    def _run(self) -> None:
        last_status = float("-inf")
        previous_timestamp = None
        previous_number = None
        try:
            while not self._stop.is_set():
                result = self.update()
                timestamp = float(result.frame.timestamp)
                number = getattr(result.frame, "source_frame_number", None)
                now = time.monotonic()
                if (not math.isfinite(timestamp)
                        or not 0 <= now - timestamp <= self.maximum_age_s):
                    raise RuntimeError("TAPIR tracking result has a stale camera frame")
                if (previous_timestamp is not None
                        and (timestamp <= previous_timestamp
                             or (number is not None and previous_number is not None
                                 and number <= previous_number))):
                    raise RuntimeError("TAPIR tracking camera frame did not advance")
                previous_timestamp, previous_number = timestamp, number
                self._times.append(result.completed_s)
                fps = (len(self._times) - 1) / max(
                    1e-6, self._times[-1] - self._times[0]
                )
                result = replace(result, fps=fps)
                with self._condition:
                    self._latest = result
                    self._condition.notify_all()
                if now - last_status >= 0.1:
                    self._publish_status(result)
                    last_status = now
        except BaseException as error:
            with self._condition:
                if self._error is None:
                    self._error = error
                self._condition.notify_all()
        finally:
            self._publish_status()

    def _raise_error(self) -> None:
        if self._error is not None:
            if isinstance(self._error, ExecutionCancelled):
                raise self._error
            raise RuntimeError(
                f"TAPIR tracking worker failed: {self._error}"
            ) from self._error

    def check(self) -> TrackingResult:
        """Return a coherent latest result without waiting for GPU inference."""
        with self._condition:
            self._raise_error()
            result = self._latest
            if self._future is None or self._future.done():
                raise RuntimeError("TAPIR tracking worker is not running")
            if result is None:
                raise RuntimeError("TAPIR tracking worker has no accepted result")
            now = time.monotonic()
            if not (0 <= now - result.frame.timestamp <= self.maximum_age_s
                    and 0 <= now - result.completed_s <= self.maximum_age_s):
                camera_age_ms = 1000.0 * (now - result.frame.timestamp)
                result_age_ms = 1000.0 * (now - result.completed_s)
                number = getattr(result.frame, "source_frame_number", None)
                self._error = RuntimeError(
                    "TAPIR tracking result expired during motion; "
                    f"camera_age_ms={camera_age_ms:.1f} "
                    f"result_age_ms={result_age_ms:.1f} "
                    f"processing_ms={result.processing_ms:.1f} "
                    f"source_frame_number={number}"
                )
                self._stop.set()
                self._condition.notify_all()
                self._raise_error()
            return result

    def check_for_motion(self) -> TrackingResult:
        """Require a hold for model maintenance, after the freshness checks."""
        result = self.check()
        if result.reanchor_reason is not None:
            raise TrackingReanchorRequired(self, result.reanchor_reason)
        return result

    def start(self) -> None:
        """Require fresh accepted evidence before the caller commands motion."""
        if self._future is not None:
            raise RuntimeError("tracking session has already started")
        self._future = self.worker.submit(self._run)
        deadline = time.monotonic() + 2.0
        with self._condition:
            while self._latest is None and self._error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._future.done():
                    raise RuntimeError("TAPIR tracking worker did not become ready")
                self._condition.wait(min(0.05, remaining))
            self._raise_error()
        self.check()

    def stop(self) -> None:
        """Join before camera reuse, reanchor, recovery or diagnostic reads."""
        self._stop.set()
        if self._future is not None:
            try:
                self._future.result(timeout=2.0)
            except TimeoutError as error:
                failure = TrackingShutdownError(
                    "TAPIR tracking worker did not stop; restart the GUI before retrying"
                )
                self.worker.disable(failure)
                raise failure from error

    def __enter__(self):
        try:
            self.start()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, error_type, error, traceback):
        self.stop()
        if error_type is None:
            with self._condition:
                self._raise_error()


