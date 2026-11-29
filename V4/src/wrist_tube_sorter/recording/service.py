"""One task directory, asynchronous media, recoverable index and error chains."""

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import csv
import fcntl
import json
import os
import queue
import re
import threading
import time
import tempfile
import uuid

import cv2
import numpy as np

from .storage import atomic_json, dumps, json_value, locked_json
from .provenance import provenance
from .fallback import FallbackJournal, RecordingError
from ..workflow.errors import failure_dict


class TaskRecorder:
    def __init__(self, root, config, request, *, backend):
        self.root = Path(root)
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
        self.task_id = f"{stamp}_{uuid.uuid4().hex[:10]}"
        self.path = self.root / self.task_id
        self.backend, self.request = backend, json_value(request)
        self.started = time.monotonic()
        self.last_diagnostics = None
        self.lock = threading.RLock()
        self.closed = False
        self.failures = []
        self.media_errors = []
        self.storage_errors = []
        self.phase_timings = []
        self.current_phase = None
        self.phase_started = self.started
        self.last_telemetry = None
        self.on_phase = None
        self.owner = self.telemetry_stream = self.worker = None
        self.streams = {}
        fallback_root = config.path(config["recording"].get("fallback_root"))
        self.fallback = FallbackJournal(fallback_root or Path(tempfile.gettempdir())/"piper-v4-recording",
                                        self.task_id, self.path, backend, request)
        self.context = deque()
        self.context_s = float(config["recording"]["context_s"])
        self.quality = int(config["recording"]["jpeg_quality"])
        self.count = 0
        self.media_queue = queue.Queue(maxsize=config["recording"]["queue_size"])
        try:
            self.path.mkdir(parents=True, exist_ok=False)
            self.owner = (self.path/".owner.lock").open("a")
            fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            (self.path/"assets").mkdir()
            for name in ["events.jsonl", "frames.jsonl", "terminal.log"]:
                self.streams[name] = (self.path/name).open("a", encoding="utf-8", buffering=1)
            self.telemetry_stream = (self.path/"telemetry.csv").open("w", newline="")
            self.telemetry_writer = csv.writer(self.telemetry_stream)
            self.telemetry_writer.writerow([
                "monotonic_s", "phase", "command", "target", "joint_rad", "tcp_pose",
                "gripper_m", "force_n", "source_stamps",
            ])
            atomic_json(self.path/"manifest.json", {
                "schema_version": 4, "task_id": self.task_id, "backend": backend,
                "request": request, "config": config.values, "config_sources": config.sources,
                "config_hash": config.fingerprint, "provenance": provenance(config),
            })
            atomic_json(self.path/"summary.json", {
                "task_id": self.task_id, "execution_status": "running",
                "physical_outcome": "unverified", "backend": backend, "request": request,
            })
            self.event("created", request=request, backend=backend)
            self.worker = threading.Thread(target=self._write_media, daemon=True, name="v4-media")
            self.worker.start()
        except Exception as error:
            backup = self.fallback.write("initialize", error)
            self._close_handles()
            self.closed = True
            raise RecordingError("initialize", error, backup) from error

    def _storage_failure(self, operation, error, summary=None):
        with self.lock:
            self.storage_errors.append(failure_dict(error, operation))
            backup = self.fallback.write(operation, error, summary)
        return RecordingError(operation, error, backup)

    def _close_handles(self):
        for stream in [*self.streams.values(), self.telemetry_stream, self.owner]:
            if stream is not None and not stream.closed:
                try:
                    stream.close()
                except OSError as error:
                    self._storage_failure("close_handle", error)

    def event(self, kind, *, critical=False, **values):
        with self.lock:
            if self.closed:
                raise RuntimeError("Cannot append to a closed task")
            record = {
                "kind": kind, "utc": datetime.now(timezone.utc).isoformat(),
                "monotonic_s": time.monotonic(), **json_value(values),
            }
            if kind == "phase":
                self._finish_phase(record["monotonic_s"])
                self.current_phase = values["phase"]
                self.phase_started = record["monotonic_s"]
            stream = self.streams["events.jsonl"]
            try:
                stream.write(dumps(record) + "\n")
                if critical:
                    stream.flush()
                    os.fsync(stream.fileno())
                self.streams["terminal.log"].write(f"{kind}: {dumps(values)}\n")
            except OSError as error:
                raise self._storage_failure(f"event:{kind}", error) from error
        if kind == "phase" and self.on_phase is not None:
            self.on_phase(values["phase"])

    def _finish_phase(self, now):
        if self.current_phase is not None:
            self.phase_timings.append({"phase": self.current_phase,
                                       "duration_s": max(0., now-self.phase_started)})
            self.current_phase = None

    def telemetry(self, phase, command, target, snapshot):
        with self.lock:
            self.last_telemetry = json_value({"phase":phase, "command":command,
                                             "target":target, "feedback":snapshot})
            try:
                self.telemetry_writer.writerow([
                    time.monotonic(), phase, command, dumps(target),
                    dumps(snapshot.joint_rad), dumps(snapshot.tcp_pose),
                    snapshot.gripper_m, snapshot.force_n, dumps(snapshot.source_stamps),
                ])
                self.telemetry_stream.flush()
            except OSError as error:
                raise self._storage_failure("telemetry", error) from error

    def observe_frame(self, frame):
        """Cache owned images without performing an extra capture."""
        with self.lock:
            self.context.append(frame)
            cutoff = frame.captured_at - self.context_s
            while self.context and self.context[0].captured_at < cutoff:
                self.context.popleft()

    def save_frame(self, frame, phase, *, suffix="raw"):
        clean = lambda text: re.sub(r"[^A-Za-z0-9_-]", "_", str(text))
        with self.lock:
            self.count += 1
            name = f"{clean(phase)}__{clean(frame.role)}__{self.count:06d}_{clean(suffix)}.jpg"
            metadata = {
                "role": frame.role, "serial": frame.serial, "frame_number": frame.number,
                "captured_at": frame.captured_at, "source_timestamp_ms": frame.source_timestamp_ms,
                "phase": phase, "file": f"assets/{name}",
            }
        try:
            self.media_queue.put_nowait((frame.color.copy(), metadata))
        except queue.Full:
            with self.lock:
                self.media_errors.append({"file": name, "error": "media_queue_full"})
        return metadata["file"]

    def save_context(self, phase):
        """Persist already captured frames; do not insert a new observation."""
        with self.lock:
            latest = {frame.role: frame for frame in self.context}
        return [self.save_frame(frame, phase) for frame in latest.values()]

    def _write_media(self):
        while True:
            item = self.media_queue.get()
            try:
                if item is None:
                    return
                pixels, metadata = item
                path = self.path / metadata["file"]
                if metadata.get("encoding") == "npz":
                    np.savez_compressed(path, **pixels)
                elif not cv2.imwrite(str(path), pixels, [cv2.IMWRITE_JPEG_QUALITY, self.quality]):
                    raise OSError(f"Failed to encode {path}")
                with self.lock:
                    self.streams["frames.jsonl"].write(dumps(metadata) + "\n")
            except Exception as error:
                with self.lock:
                    self.media_errors.append({"error": str(error), "file": metadata["file"]})
            finally:
                self.media_queue.task_done()

    def failure(self, error, phase):
        record = failure_dict(error, phase)
        if self.last_diagnostics is not None:
            frame, diagnostics = self.last_diagnostics
            from dataclasses import replace
            arrays = {}
            for name in ["heatmap", "rim_logits"]:
                if name not in diagnostics:
                    continue
                values = np.asarray(diagnostics[name]).squeeze()
                if values.ndim != 2 or not np.isfinite(values).all():
                    continue
                arrays[name] = values.copy()
                pixels = cv2.normalize(values, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                self.save_frame(replace(frame, color=pixels), "failure", suffix=name)
            roi = diagnostics.get("roi")
            if roi is not None:
                x0, y0, x1, y1 = map(int, roi)
                arrays["roi_xyxy"] = np.array([x0, y0, x1, y1])
                if 0 <= x0 < x1 <= frame.color.shape[1] and 0 <= y0 < y1 <= frame.color.shape[0]:
                    self.save_frame(replace(frame, color=frame.color[y0:y1, x0:x1]), "failure", suffix="roi")
            if arrays:
                with self.lock:
                    self.count += 1
                    metadata = {"role":frame.role, "serial":frame.serial, "frame_number":frame.number,
                                "captured_at":frame.captured_at, "phase":phase, "encoding":"npz",
                                "file":f"assets/failure__diagnostics__{self.count:06d}.npz"}
                try:
                    self.media_queue.put_nowait((arrays, metadata))
                except queue.Full:
                    self.media_errors.append({"file":metadata["file"], "error":"media_queue_full"})
        self.failures.append(record)
        try:
            self.event("failure", critical=True, **record)
        except RecordingError:
            self.fallback.write("failure_evidence", None, self._summary("error"))
        with self.lock:
            frames = list(self.context)
        for frame in frames:
            self.save_frame(frame, "failure")

    def _summary(self, status, **extra):
        return {
            "schema_version": 4, "task_id": self.task_id, "backend": self.backend,
            "request": self.request, "execution_status": status,
            "physical_outcome": "unverified", "duration_s": time.monotonic() - self.started,
            "primary_failure": self.failures[0] if self.failures else None,
            "failures": self.failures, "recording_incomplete": bool(self.media_errors or self.storage_errors),
            "media_errors": self.media_errors, "storage_errors": self.storage_errors,
            "phase_timings": self.phase_timings, "last_telemetry": self.last_telemetry, **extra,
        }

    def cleanup_failure(self, error):
        """Append a late resource error without replacing the original failure."""
        if not self.closed:
            self.failure(error, "CLEANUP")
            return
        record = failure_dict(error, "CLEANUP")
        try:
            with (self.path/".owner.lock").open("a") as owner:
                fcntl.flock(owner, fcntl.LOCK_EX)
                with locked_json(self.path/"summary.json", {}) as summary:
                    summary.setdefault("motion_execution_status", summary["execution_status"])
                    summary["execution_status"] = "error"
                    summary["cleanup_status"] = "error"
                    summary.setdefault("failures", []).append(record)
                    if not summary.get("primary_failure"):
                        summary["primary_failure"] = record
                with (self.path/"events.jsonl").open("a", encoding="utf-8") as events:
                    events.write(dumps({"kind":"cleanup_failure", "utc":datetime.now(timezone.utc).isoformat(), **record})+"\n")
                    events.flush()
                    os.fsync(events.fileno())
            rebuild_index(self.root)
        except (OSError, ValueError, KeyError) as storage_error:
            self.fallback.write("cleanup_failure", storage_error,
                                {"execution_status":"error", "physical_outcome":"unverified",
                                 "late_cleanup_failure":record, "original_failures":self.failures})

    def close(self, status, **extra):
        if self.closed:
            return self.path
        try:
            self.media_queue.put(None, timeout=10)
            self.worker.join(timeout=10)
            if self.worker.is_alive():
                raise TimeoutError("Media writer did not finish; task remains recoverable")
        except (TimeoutError, queue.Full) as error:
            raise self._storage_failure("media_drain", error, self._summary(status, **extra)) from error
        self._finish_phase(time.monotonic())
        try:
            self.event("finished", critical=True, status=status)
        except RecordingError:
            pass
        summary = self._summary(status, **extra)
        error_to_raise = None
        try:
            atomic_json(self.path/"summary.json", summary)
        except OSError as error:
            error_to_raise = self._storage_failure("summary", error, self._summary(status, **extra))
        with self.lock:
            self.closed = True
            self._close_handles()
        if self.storage_errors:
            self.fallback.write("final_evidence", None, self._summary(status, **extra))
        if error_to_raise is not None:
            raise error_to_raise
        try:
            rebuild_index(self.root)
        except OSError as error:
            self._storage_failure("index", error, self._summary(status, **extra))
            try:
                atomic_json(self.path/"summary.json", self._summary(status, **extra))
            except OSError as summary_error:
                self._storage_failure("summary_after_index", summary_error, self._summary(status, **extra))
        return self.path


def recover_interrupted(root):
    """Mark abandoned runs only after acquiring their released process lock."""
    recovered = []
    for path in Path(root).glob("*/summary.json"):
        with (path.parent/".owner.lock").open("a") as owner:
            try:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            summary = json.loads(path.read_text())
            if summary.get("execution_status") != "running":
                continue
            events = []
            event_path = path.parent/"events.jsonl"
            for line in event_path.read_text().splitlines() if event_path.exists() else []:
                try:
                    events.append(json.loads(line))
                except ValueError:
                    continue
            failures = [e for e in events if e.get("kind") == "failure"]
            failure = {"category": "unknown", "code": "process_interrupted",
                       "phase": next((e.get("phase") for e in reversed(events) if e.get("phase")), "INITIALIZE"),
                       "message": "The task process ended before saving a final summary"}
            failures.append(failure)
            summary.update(execution_status="interrupted", physical_outcome="unverified",
                           primary_failure=failures[0], failures=failures,
                           recording_incomplete=True,
                           release_command_started=any(e.get("kind") == "release_intent" for e in events),
                           press_command_started=any(e.get("kind") == "press_intent" for e in events),
                           recovered_at=datetime.now(timezone.utc).isoformat())
            atomic_json(path, summary)
            recovered.append(summary["task_id"])
    rebuild_index(root)
    return recovered


def rebuild_index(root):
    """Reconstruct the index from task summaries, including interrupted runs."""
    root = Path(root)
    with locked_json(root / ".index-lock.json", {}):
        temporary = root / ".index.csv.tmp"
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["task_id", "backend", "execution_status", "physical_outcome", "source", "target", "category", "code"])
            for path in sorted(root.glob("*/summary.json")):
                try:
                    result = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue
                request = result.get("request", {})
                failure = result.get("primary_failure") or result.get("physical_failure") or {}
                writer.writerow([
                    result["task_id"], result.get("backend"), result["execution_status"],
                    result.get("physical_outcome", "unverified"),
                    request.get("source_slot"), request.get("target_slot"),
                    failure.get("category"), failure.get("code"),
                ])
        os.replace(temporary, root / "index.csv")
