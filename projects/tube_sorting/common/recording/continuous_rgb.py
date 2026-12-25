"""Lossless experimental RGB journal fed by the existing camera owner."""

import hashlib
import json
import os
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np

from .storage import atomic_json, dumps, json_value
from ..workflow.errors import TaskError
from ..workflow.types import CameraSample


class CaptureRecordingError(TaskError):
    """Recording loss cancels the experiment without issuing hardware commands."""

    def __init__(self, message):
        super().__init__("hardware", "continuous_recording_failed", message)


class ContinuousRGBRecorder:
    """Nonblocking producers; one worker encodes images and writes both journals."""

    def __init__(self, output: Path, camera: dict, *, cancel_event=None,
                 queue_size: int = 128, record_frames: bool = True):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        (self.output / "rgb").mkdir()
        self.camera = dict(camera)
        self.cancel = cancel_event or threading.Event()
        self.queue = queue.Queue(maxsize=queue_size)
        if queue_size < 1:
            raise ValueError("Recording queue size must be positive")
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.closed = False
        self.error = None
        self.received = self.written = self.events_written = 0
        self.record_frames = record_frames
        self.excluded_frames = 0
        self.frame_windows = []
        self.last_number = self.last_stamp = self.first_stamp = None
        self.source_gaps = []
        self.stage = "camera_startup"
        self.settings = []
        self.manifest = {
            "schema_version": 1, "kind": "continuous_wrist_rgb",
            "status": "recording", "recording_complete": False,
            "camera": self.camera, "image_format": "lossless BGR PNG",
            "host_clock": "monotonic SDK receipt time, not exposure midpoint",
            "metadata_units": "SDK per-frame metadata stored raw; control exposure is in 100us units",
            "frame_selection": "all_received" if record_frames else "explicit_tracking_window",
        }
        atomic_json(self.output / "manifest.json", self.manifest)
        self.worker = threading.Thread(target=self._run, name="v4-rgb-writer", daemon=True)
        self.worker.start()

    def start_frames(self) -> None:
        """Open the selected image window before the original seed is captured."""
        with self.lock:
            self.check()
            if not self.record_frames:
                self.record_frames = True
                self.frame_windows.append({"start_host_monotonic_s": time.monotonic()})
                self.event("frame_window_start", phase=self.stage)

    def stop_frames(self) -> None:
        """Close the image window; keep recording events and drain queued PNGs."""
        with self.lock:
            if self.record_frames:
                self.record_frames = False
                if self.frame_windows:
                    self.frame_windows[-1]["end_host_monotonic_s"] = time.monotonic()
                self.event("frame_window_end", phase=self.stage)

    def _fail(self, error):
        with self.lock:
            if self.error is None:
                self.error = CaptureRecordingError(str(error))
            self.cancel.set()

    def check(self) -> None:
        with self.lock:
            if self.error is not None:
                raise self.error

    def _put(self, item):
        if self.closed:
            self._fail("RGB submitted after recorder closed")
            return False
        if self.error is not None:
            return False
        try:
            self.queue.put_nowait(item)
            return True
        except queue.Full:
            self._fail("Continuous RGB queue overflow; recording is incomplete")
            return False

    def camera_settings(self, info: dict) -> None:
        with self.lock:
            self.settings.append(json_value(info))
        self.event("camera_settings", settings=info)
        self.check()

    def event(self, kind: str, **values) -> bool:
        """Log source clocks separately from the journal enqueue clock."""
        with self.lock:
            if kind == "phase":
                self.stage = str(values["phase"])
            return self._put(("event", {"kind": kind, "host_monotonic_s": time.monotonic(),
                                        **json_value(values)}))

    def submit(self, sample: CameraSample) -> None:
        """Queue every returned native color frame before inference can discard it."""
        with self.lock:
            self.check()
            if not self.record_frames:
                self.excluded_frames += 1
                return
            self.received += 1
            number, stamp = sample.source_frame_number, sample.timestamp
            shape = (self.camera["height"], self.camera["width"], 3)
            if (number is None or not np.isfinite(stamp)
                    or sample.color.shape != shape or sample.color.dtype != np.uint8):
                self._fail("RGB source frame ID/time/shape/dtype invalid")
                self.check()
            if self.last_number is not None and (
                    number <= self.last_number or stamp <= self.last_stamp):
                self._fail("Native RGB frame number or host clock did not advance")
                self.check()
            if self.last_number is not None and number != self.last_number + 1:
                self.source_gaps.append({"after": self.last_number, "before": number,
                                         "missing_count": number-self.last_number-1})
            self.first_stamp = stamp if self.first_stamp is None else self.first_stamp
            self.last_number, self.last_stamp = int(number), float(stamp)
            index = self.received - 1
            row = {"index": index, "source_frame_number": int(number),
                   "source_timestamp_ms": sample.source_timestamp_ms,
                   "host_monotonic_s": float(stamp), "phase": self.stage,
                   "metadata": dict(getattr(sample, "metadata", {})),
                   "image": f"rgb/{index:08d}.png"}
            self._put(("frame", row, sample.color.copy()))
            self.check()

    def _write_frame(self, row, image, stream):
        ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise OSError("Cannot encode lossless RGB")
        payload = encoded.tobytes()
        with (self.output / row["image"]).open("xb") as handle:
            handle.write(payload)
        row["sha256"] = hashlib.sha256(payload).hexdigest()
        stream.write(dumps(row) + "\n")
        self.written += 1

    def _run(self):
        try:
            with (self.output / "frames.jsonl").open("x", buffering=1) as frames, (
                    self.output / "events.jsonl").open("x", buffering=1) as events:
                while not self.stop.is_set() or not self.queue.empty():
                    try:
                        item = self.queue.get(timeout=.05)
                    except queue.Empty:
                        continue
                    try:
                        if item[0] == "frame":
                            self._write_frame(item[1], item[2], frames)
                        else:
                            events.write(dumps(item[1]) + "\n")
                            self.events_written += 1
                    except Exception as error:
                        self._fail(error)
                        return
                    finally:
                        self.queue.task_done()
                for stream in (frames, events):
                    stream.flush()
                    os.fsync(stream.fileno())
        except Exception as error:
            self._fail(error)

    def close(self, outcome: str = "unknown") -> dict:
        """Camera producer must be stopped first; drain pending PNGs on cancellation."""
        with self.lock:
            if self.closed:
                return dict(self.manifest)
            self.closed = True
            self.stop.set()
        self.worker.join(timeout=30.)
        if self.worker.is_alive():
            self._fail("RGB writer did not drain within 30 seconds")
        self.manifest.update(
            status="closed", outcome=outcome, camera_settings=self.settings,
            received_frames=self.received, written_frames=self.written,
            excluded_frames=self.excluded_frames, frame_windows=self.frame_windows,
            events_written=self.events_written, source_gaps=self.source_gaps,
            first_host_monotonic_s=self.first_stamp, last_host_monotonic_s=self.last_stamp,
            error=None if self.error is None else str(self.error),
            recording_complete=(self.error is None and not self.source_gaps
                                and self.written == self.received and self.received > 0),
        )
        try:
            atomic_json(self.output / "manifest.json", self.manifest)
        except Exception as error:
            self._fail(error)
            raise self.error from error
        return dict(self.manifest)


def load_capture(path: Path) -> tuple[dict, list, list]:
    """Read only indexed originals; never invent missing or reordered samples."""
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("kind") != "continuous_wrist_rgb" or manifest.get("schema_version") != 1:
        raise ValueError("Expected continuous RGB schema 1")
    warnings = []

    def journal(filename):
        source = root / filename
        if not source.exists():
            warnings.append(f"Missing {filename}")
            return []
        lines = source.read_text(errors="replace").splitlines()
        values = []
        for i, line in enumerate(lines):
            if "\ufffd" in line:
                warnings.append(f"Invalid UTF-8 in {filename} line {i+1}")
            try:
                values.append(json.loads(line))
            except json.JSONDecodeError as error:
                if i != len(lines)-1:
                    raise ValueError(f"Corrupt {filename} at line {i+1}") from error
                warnings.append(f"Truncated final line of {filename}; only complete indexed rows loaded")
        return values

    rows = []
    for row in journal("frames.jsonl"):
        image = (root / row["image"]).resolve()
        if not image.is_relative_to(root.resolve()) or not image.is_file():
            raise ValueError("Indexed original RGB is missing or outside capture root")
        if rows and (row["index"] <= rows[-1]["index"]
                     or row["source_frame_number"] <= rows[-1]["source_frame_number"]
                     or row["host_monotonic_s"] <= rows[-1]["host_monotonic_s"]):
            raise ValueError("Continuous frame index is not strictly ordered")
        row["absolute_image"] = str(image)
        rows.append(row)
    events = journal("events.jsonl")
    if manifest.get("written_frames") != len(rows) or manifest.get("status") != "closed":
        warnings.append("Capture was not cleanly finalized or frame count does not match manifest")
    if warnings:
        manifest["load_warnings"] = warnings
        manifest["recording_complete"] = False
    return manifest, rows, events


def read_rgb(row: dict) -> np.ndarray:
    """Verify PNG bytes before using them as optical-flow evidence."""
    payload = Path(row["absolute_image"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["sha256"]:
        raise ValueError("Original RGB checksum mismatch")
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Original RGB cannot be decoded")
    return image
