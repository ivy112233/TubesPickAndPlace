"""SI-unit data contracts; commanded state never implies physical success."""

from dataclasses import dataclass, field
import threading
import time
import re

import numpy as np

from .errors import ExecutionCancelled, TaskError

ROW_LABELS = "ABCDEFGHJK"


def slot_indices(slot):
    """Return zero-based indices without accepting the nonexistent I row."""
    match = re.fullmatch(r"([A-HJK])(10|[1-9])", str(slot).upper())
    if match is None:
        raise ValueError(f"Invalid slot: {slot!r}; expected A1..K10, without I")
    return ROW_LABELS.index(match[1]), int(match[2]) - 1


def finite_vector(value, size, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} requires {size} finite values")
    return array.copy()


@dataclass(frozen=True)
class CameraSample:
    """Compatible with the inherited RealSense driver, before role binding."""

    color: np.ndarray
    depth_m: np.ndarray | None
    timestamp: float
    source_frame_number: int | None = None
    source_timestamp_ms: float | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Frame:
    role: str
    serial: str
    number: int
    captured_at: float
    color: np.ndarray
    source_timestamp_ms: float | None = None
    depth_m: np.ndarray | None = None


@dataclass(frozen=True)
class RobotSnapshot:
    joint_rad: np.ndarray
    tcp_pose: np.ndarray
    gripper_m: float
    captured_at: float
    source_stamps: dict = field(default_factory=dict)
    force_n: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "joint_rad", finite_vector(self.joint_rad, 6, "joints"))
        object.__setattr__(self, "tcp_pose", finite_vector(self.tcp_pose, 6, "TCP"))
        if not np.isfinite(self.gripper_m):
            raise ValueError("gripper position must be finite")


@dataclass(frozen=True)
class TubeCenter:
    center_px: np.ndarray
    radius_px: float
    frame_number: int
    captured_at: float
    source: str
    confidence: float = 1.0
    diagnostics: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "center_px", finite_vector(self.center_px, 2, "center"))
        if not np.isfinite(self.radius_px) or self.radius_px <= 0:
            raise ValueError("radius must be finite and positive")


@dataclass(frozen=True)
class TaskRequest:
    source_slot: str
    target_slot: str
    source_box: int = 1
    target_box: int = 2
    record_id: str | None = None

    def __post_init__(self):
        slot_indices(self.source_slot)
        slot_indices(self.target_slot)
        object.__setattr__(self, "source_slot", self.source_slot.upper())
        object.__setattr__(self, "target_slot", self.target_slot.upper())
        if self.source_box != 1 or self.target_box != 2:
            raise ValueError("V4 currently handles source box 1 to target box 2")


@dataclass(frozen=True)
class TeachingRequest:
    target_slot: str
    slot_clear_width_m: float
    target_box: int = 2
    kind: str = "slot_teaching"

    def __post_init__(self):
        slot_indices(self.target_slot)
        object.__setattr__(self, "target_slot", self.target_slot.upper())
        if not np.isfinite(self.slot_clear_width_m) or not 0 < self.slot_clear_width_m <= .07:
            raise ValueError("Teaching requires a measured slot width in (0, .07] m")


@dataclass
class TaskContext:
    request: TaskRequest | TeachingRequest
    recorder: object
    cancel: threading.Event = field(default_factory=threading.Event)
    phase: str = "CREATED"
    released: bool = False
    press_started: bool = False
    started_at: float = field(default_factory=time.monotonic)
    deadline: float | None = None

    def check_cancelled(self):
        if self.cancel.is_set():
            raise ExecutionCancelled()
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TaskError("motion", "phase_timeout", f"{self.phase} exceeded its motion time budget")

    def set_budget(self, seconds=None):
        self.deadline = None if seconds is None else time.monotonic()+seconds

    def command_timeout(self, maximum):
        self.check_cancelled()
        return maximum if self.deadline is None else min(maximum, max(.001, self.deadline-time.monotonic()))

    def stage(self, name):
        self.check_cancelled()
        self.deadline = None
        self.phase = name
        self.recorder.event("phase", phase=name)
        self.recorder.save_context(f"{name.lower()}_begin_cached")
