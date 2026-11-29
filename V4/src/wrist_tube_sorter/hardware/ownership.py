"""Cooperating V4 processes must not own the physical arm simultaneously."""

import fcntl

from ..workflow.errors import TaskError


class DeviceLease:
    def __init__(self, config):
        path = config.path("data/.physical-runtime.lock")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("a")
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.stream.close()
            raise TaskError("hardware", "device_busy", "Another V4 process owns the physical devices") from error

    def close(self):
        if not self.stream.closed:
            fcntl.flock(self.stream, fcntl.LOCK_UN)
            self.stream.close()
