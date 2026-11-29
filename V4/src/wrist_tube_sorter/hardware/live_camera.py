"""One RealSense capture thread shared by inference and the live display."""

import threading
import time


class LiveCamera:
    def __init__(self, driver, on_frame):
        self.driver, self.on_frame = driver, on_frame
        self.condition = threading.Condition()
        self.stopped = threading.Event()
        self.latest = self.error = None
        self.listeners = set()
        self.thread = threading.Thread(target=self._capture, daemon=True, name="v4-live-d435")
        self.thread.start()

    def __getattr__(self, name):
        return getattr(self.driver, name)

    def _capture(self):
        try:
            while not self.stopped.is_set():
                frame = self.driver.capture()
                self.on_frame(frame)
                with self.condition:
                    self.latest = frame
                    listeners = tuple(self.listeners)
                    self.condition.notify_all()
                for listener in listeners:
                    listener(frame)
        except Exception as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()

    def subscribe(self, callback):
        """Attach a nonblocking sink to the existing camera owner."""
        with self.condition:
            self.listeners.add(callback)

    def unsubscribe(self, callback):
        with self.condition:
            self.listeners.discard(callback)

    def capture(self):
        # Require a frame captured after this call, never stale buffered RGB.
        started = time.monotonic()
        deadline = started + 3.
        with self.condition:
            while True:
                if self.error is not None:
                    raise self.error
                if self.stopped.is_set():
                    raise RuntimeError("Camera stopped")
                if self.latest is not None and self.latest.timestamp > started:
                    return self.latest
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("No fresh live camera frame")
                self.condition.wait(min(.1, remaining))

    def stop(self):
        self.stopped.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=3.)
        try:
            self.driver.stop()
        finally:
            if self.thread.is_alive():
                self.thread.join(timeout=1.)
                if self.thread.is_alive():
                    raise RuntimeError("Live capture thread failed to stop")
