"""Single-owner camera streams shared by live previews and robot jobs."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
import threading
import time

import numpy as np

from wrist_tube_sorter.execution_hooks import ExecutionCancelled
from wrist_tube_sorter.wrist_camera import WristCamera


@dataclass(frozen=True)
class PreviewFrame:
    """One image with its acquisition time and measured stream rate."""

    image: np.ndarray
    timestamp: float
    fps: float = 0.0
    source_frame_number: int | None = None


class PreviewMailbox:
    """Keep at most one raw and one annotated image per camera."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._raw: dict[str, PreviewFrame] = {}
        self._overlays: dict[str, PreviewFrame] = {}
        self._times: dict[str, deque] = {}

    def publish(self, role, image, timestamp=None, source_frame_number=None,
                *, annotated=False) -> None:
        timestamp = time.monotonic() if timestamp is None else timestamp
        with self._lock:
            if annotated:
                self._overlays[role] = PreviewFrame(
                    image.copy(), timestamp, source_frame_number=source_frame_number
                )
            else:
                times = self._times.setdefault(role, deque(maxlen=30))
                times.append(timestamp)
                fps = (len(times) - 1) / max(1e-6, times[-1] - times[0])
                self._raw[role] = PreviewFrame(
                    image, timestamp, fps, source_frame_number
                )

    def latest(self, now=None) -> dict[str, PreviewFrame]:
        """Expire overlays promptly so stopped perception cannot freeze video."""
        now = time.monotonic() if now is None else now
        with self._lock:
            frames = dict(self._raw)
            for role, overlay in self._overlays.items():
                raw = frames.get(role)
                if raw is None or (
                    0 <= now - overlay.timestamp <= 0.12
                    and abs(overlay.timestamp - raw.timestamp) <= 0.12
                    and (overlay.source_frame_number is None
                         or raw.source_frame_number is None
                         or overlay.source_frame_number <= raw.source_frame_number)
                ):
                    frames[role] = replace(
                        overlay, fps=0.0 if raw is None else raw.fps
                    )
            return frames


class _CameraStream:
    """Acquire fresh frames on one thread, with no competing pipeline reader."""

    def __init__(self, role, settings, frame_callback, status_callback, factory,
                 reconnect_attempts=0, reconnect_delay_s=0.3,
                 include_frame_numbers=False):
        self.role = role
        self.settings = settings
        self._on_frame = frame_callback
        self._include_frame_numbers = include_frame_numbers
        self._on_status = status_callback
        self._factory = factory
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._thread = None
        self._frame = None
        self._sequence = 0
        self._error = None
        self._last_failure = None
        self._generation = 0
        self._recovering = False
        self._reconnect_attempts = int(reconnect_attempts)
        self._reconnect_delay_s = float(reconnect_delay_s)
        if (not 0 <= self._reconnect_attempts <= 3
                or not np.isfinite(self._reconnect_delay_s)
                or not 0 <= self._reconnect_delay_s <= 2):
            raise ValueError("invalid preview camera reconnect bounds")
        self._closed = False
        self._release_failed = False

    def start(self) -> None:
        # A job can fail before the reader has finished pipeline.stop().
        # Wait outside the condition lock before reopening; otherwise the
        # immediate GUI retry inherits the dying owner's old error.
        with self._condition:
            previous = self._thread
            releasing = bool(
                previous is not None and previous.is_alive()
                and self._error is not None and not self._recovering
            )
        if releasing:
            previous.join(timeout=2.0)
            if previous.is_alive():
                raise RuntimeError(f"{self.role} previous camera pipeline is still releasing")
        with self._condition:
            if self._closed:
                raise RuntimeError("相机预览已关闭")
            if self._release_failed:
                raise RuntimeError("旧相机管线释放失败；需要重新启动 GUI 后再连接")
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._error = None
            self._frame = None
            self._thread = threading.Thread(
                target=self._read,
                name=f"gui-camera-{self.role}",
                daemon=True,
            )
            self._thread.start()

    def _read(self) -> None:
        for attempt in range(self._reconnect_attempts + 1):
            camera = None
            retry = False
            try:
                camera = self._factory(**self.settings)
                camera.start()
                while not self._stop.is_set():
                    frame = camera.capture()
                    with self._condition:
                        first_frame = self._frame is None
                        self._sequence += 1
                        self._frame = frame
                        self._error = None
                        self._recovering = False
                        self._condition.notify_all()
                    if self._include_frame_numbers:
                        self._on_frame(
                            self.role, frame.color, frame.timestamp,
                            getattr(frame, "source_frame_number", None),
                        )
                    else:
                        self._on_frame(self.role, frame.color, frame.timestamp)
                    if first_frame:
                        self._on_status(self.role, True, "")
            except Exception as error:
                retry = (isinstance(error, (RuntimeError, OSError))
                         and attempt < self._reconnect_attempts and not self._stop.is_set())
                with self._condition:
                    self._generation += 1
                    self._error = error
                    self._last_failure = error
                    self._frame = None
                    self._recovering = retry
                    self._condition.notify_all()
                if not self._stop.is_set():
                    detail = str(error)
                    if retry:
                        detail += f"；释放旧管线后重连（{attempt + 1}/{self._reconnect_attempts}）"
                    self._on_status(self.role, False, detail)
            finally:
                try:
                    if camera is not None:
                        camera.stop()
                except Exception as error:
                    # Reopening a serial with an unreleased owner would
                    # recreate the original competing-pipeline failure.
                    retry = False
                    with self._condition:
                        self._error = error
                        self._recovering = False
                        self._release_failed = True
                finally:
                    with self._condition:
                        self._condition.notify_all()
            if not retry or self._stop.wait(self._reconnect_delay_s):
                break
        with self._condition:
            self._recovering = False
            self._condition.notify_all()

    def wait_frame(self, after, cancel_event, timeout_s, *, generation=None,
                   reconnect=False, after_timestamp_s=None):
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise ExecutionCancelled("操作员已停止当前任务")
                if self._closed or self._stop.is_set():
                    raise RuntimeError(f"{self.role} camera stream is closed")
                # Even a fully recovered preview cannot silently resume a
                # job whose target evidence came from the failed pipeline.
                if generation is not None and generation != self._generation:
                    raise RuntimeError(
                        f"{self.role} stream restarted after failure: {self._last_failure}; "
                        "the current job must stop and observe again"
                    ) from self._last_failure
                if self._error is not None and not (reconnect and self._recovering):
                    raise RuntimeError(
                        f"{self.role} {self.settings['serial']} stream failed: "
                        f"{self._error}"
                    ) from self._error
                if (
                    self._frame is not None
                    and self._sequence > after
                    and 0 <= time.monotonic() - self._frame.timestamp <= 0.25
                    and (after_timestamp_s is None
                         or self._frame.timestamp > after_timestamp_s)
                ):
                    return self._sequence, self._frame, self._generation
                effective_deadline = deadline
                if after >= 0 and self._frame is not None:
                    # An active job cannot wait out a 2 s USB timeout while
                    # a previously commanded motion is still running.
                    effective_deadline = min(
                        deadline, self._frame.timestamp + 0.25
                    )
                remaining = effective_deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        f"{self.role} {self.settings['serial']} did not provide "
                        "a fresh frame within the capture timeout"
                    )
                self._condition.wait(min(0.05, remaining))

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._stop.set()
            self._condition.notify_all()

    @property
    def closed(self) -> bool:
        return self._thread is None or not self._thread.is_alive()


class _CameraLease:
    """Expose the existing camera interface without taking stream ownership."""

    def __init__(self, stream, frame_callback, cancel_event):
        self._stream = stream
        self._callback = frame_callback
        self._cancel_event = cancel_event
        self._started = False
        self._cursor = -1
        self._generation = None
        for key, value in stream.settings.items():
            setattr(self, key, value)

    def start(self) -> None:
        if self._started:
            return
        self._stream.start()
        settings = self._stream.settings
        timeout = settings['start_attempts'] * (
            (settings['warmup_frames'] + 1) * settings['frame_timeout_ms'] / 1000
            + settings['start_retry_delay_s']
        )
        self._cursor, _, self._generation = self._stream.wait_frame(
            -1, self._cancel_event, timeout * (self._stream._reconnect_attempts + 1),
            reconnect=True,
        )
        self._started = True

    def capture(self, *, after_timestamp_s=None):
        if not self._started:
            raise RuntimeError(f"{self.expected_model} is not started")
        self._cursor, frame, _ = self._stream.wait_frame(
            self._cursor, self._cancel_event,
            min(0.25, self.frame_timeout_ms / 1000),
            generation=self._generation,
            after_timestamp_s=after_timestamp_s,
        )
        # A detector may modify its image.  It must not modify the frame
        # retained by the camera owner or the displayed preview.
        frame = replace(frame, color=frame.color.copy(), depth_m=frame.depth_m.copy())
        if self._callback is not None:
            self._callback(frame.color)
        return frame

    def capture_after(self, timestamp_s):
        """Wait for one frame produced after a completed stationary wait."""
        if not np.isfinite(float(timestamp_s)):
            raise ValueError("camera timestamp boundary must be finite")
        return self.capture(after_timestamp_s=float(timestamp_s))

    def capture_sequence(self, count):
        if count < 1:
            raise ValueError("capture count must be positive")
        return [self.capture() for _ in range(count)]

    def stop(self) -> None:
        self._started = False


class CameraPreviewService:
    """Bind both physical cameras by serial for the lifetime of the GUI."""

    def __init__(self, config, on_frame, on_status, factory=None,
                 include_frame_numbers=False):
        factory = WristCamera if factory is None else factory
        self._streams = {}
        for role, config_key, model, depth in (
            ("D435", "camera", "D435", True),
            ("D415", "side_camera", "D415", False),
        ):
            camera = config.get(config_key)
            if not camera:
                continue
            settings = {
                "serial": str(camera['serial']),
                "width": int(camera.get('width', 640)),
                "height": int(camera.get('height', 480)),
                "fps": int(camera.get('fps', 30)),
                "warmup_frames": int(camera.get('warmup_frames', 20)),
                "expected_model": model,
                "role": "wrist camera" if depth else "side camera",
                "with_depth": depth,
                "auto_exposure": camera.get('auto_exposure'),
                "exposure": camera.get('exposure'),
                "gain": camera.get('gain'),
                "start_attempts": int(camera.get('start_attempts', 3)),
                "frame_timeout_ms": int(camera.get('frame_timeout_ms', 2000)),
                "start_retry_delay_s": float(camera.get('start_retry_delay_s', 0.15)),
            }
            serial = settings['serial']
            if serial in self._streams:
                raise ValueError("D435 和 D415 必须配置不同序列号")
            self._streams[serial] = _CameraStream(
                role, settings, on_frame, on_status, factory,
                reconnect_attempts=camera.get("preview_reconnect_attempts", 0),
                reconnect_delay_s=camera.get("preview_reconnect_delay_s", 0.3),
                include_frame_numbers=include_frame_numbers,
            )

    def start(self) -> None:
        """Begin both read-only streams without blocking the Tk thread."""
        for stream in self._streams.values():
            stream.start()

    def borrow(self, *, cancel_event=None, frame_callback=None, **settings):
        """Return a job's cursor into a matching serial-bound live stream."""
        serial = str(settings['serial'])
        if serial not in self._streams:
            raise RuntimeError(f"camera {serial} is not configured in the GUI")
        stream = self._streams[serial]
        defaults = {"expected_model": "D435", "with_depth": True}
        for key in (
            "width", "height", "fps", "expected_model", "with_depth",
            "auto_exposure", "exposure", "gain",
        ):
            requested = settings.get(key, defaults.get(key))
            if key in ("auto_exposure", "exposure", "gain") and key not in settings:
                requested = stream.settings[key]
            if requested != stream.settings[key]:
                raise RuntimeError(f"shared camera {serial} has mismatched {key}")
        return _CameraLease(stream, frame_callback, cancel_event)

    def close(self) -> None:
        """Request shutdown; callers can poll closed without blocking Tk."""
        for stream in self._streams.values():
            stream.close()

    @property
    def closed(self) -> bool:
        """Return whether both owners have finished releasing their pipelines."""
        return all(stream.closed for stream in self._streams.values())


class PreviewSchedule:
    """Maintain a 20 Hz deadline, subtract rendering time and skip late ticks."""

    def __init__(self, now=None, interval_s=0.05):
        self.interval_s = float(interval_s)
        self.deadline = (time.monotonic() if now is None else now) + self.interval_s

    def next_delay_ms(self, now=None) -> int:
        """Schedule the next future deadline without queuing catch-up redraws."""
        now = time.monotonic() if now is None else now
        self.deadline += self.interval_s
        if self.deadline <= now:
            skipped = math.floor((now - self.deadline) / self.interval_s) + 1
            self.deadline += skipped * self.interval_s
        return max(1, math.ceil((self.deadline - now) * 1000.0))
