"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

from collections import deque

from datetime import datetime, timezone

import json

from pathlib import Path

import shutil

import threading

import time

from typing import Any

import cv2

import numpy as np

DEFAULT_FAILURE_CONTEXT_SECONDS = 2.0


def _utc_timestamp(epoch_s: float) -> str:
    """Return an ISO-8601 UTC timestamp for a wall-clock sample."""
    return datetime.fromtimestamp(
        float(epoch_s), timezone.utc
    ).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    """Convert small diagnostic payloads into JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class FailureContextRecorder:
    """Keep a short in-memory history and persist it only on failure.

    Camera callbacks run on the acquisition thread, while hardware status
    callbacks and terminal writes can come from other threads in the GUI.
    The recorder therefore does not expose the mutable frame buffers and
    protects the bounded histories with one lock.  JPEG compression keeps a
    two-second dual-camera history small enough for normal operation.
    """

    def __init__(
        self,
        run_directory: str | Path,
        window_s: float = DEFAULT_FAILURE_CONTEXT_SECONDS,
    ) -> None:
        value = float(window_s)
        if not np.isfinite(value) or not 0.25 <= value <= 10.0:
            raise ValueError("failure context window must be between 0.25 and 10 s")
        self.run_directory = Path(run_directory)
        self.window_s = value
        self._started_mono = time.monotonic()
        self._started_epoch = time.time()
        self._frames: deque[dict[str, Any]] = deque()
        self._events: deque[dict[str, Any]] = deque()
        self._statuses: deque[dict[str, Any]] = deque()
        self._lock = threading.RLock()
        self._frame_sequence = 0
        self._saved = False

    @property
    def started_epoch(self) -> float:
        """Return the wall-clock time at which evidence capture started."""
        return self._started_epoch

    def _prune_locked(self, now_mono: float) -> None:
        cutoff = float(now_mono) - self.window_s - 0.25
        for history in (self._frames, self._events, self._statuses):
            while history and float(history[0]["monotonic_s"]) < cutoff:
                history.popleft()

    def _record_history_locked(
        self,
        history: deque[dict[str, Any]],
        kind: str,
        payload: Any,
        now_mono: float,
    ) -> None:
        history.append(
            {
                "monotonic_s": float(now_mono),
                "wall_time_utc": _utc_timestamp(
                    self._started_epoch + now_mono - self._started_mono
                ),
                "kind": str(kind),
                "payload": _json_safe(payload),
            }
        )
        self._prune_locked(now_mono)

    def record_frame(
        self,
        camera: str,
        color: np.ndarray,
        timestamp_s: float | None = None,
    ) -> None:
        """Record one raw color frame without affecting the camera loop."""
        try:
            image = np.asarray(color)
            if image.ndim != 3 or image.shape[2] != 3:
                return
            encoded_ok, encoded = cv2.imencode(
                ".jpg",
                image,
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
            if not encoded_ok:
                return
            now_mono = (
                float(timestamp_s)
                if timestamp_s is not None
                else time.monotonic()
            )
            with self._lock:
                self._frame_sequence += 1
                self._frames.append(
                    {
                        "sequence": self._frame_sequence,
                        "monotonic_s": now_mono,
                        "wall_time_utc": _utc_timestamp(
                            self._started_epoch
                            + now_mono
                            - self._started_mono
                        ),
                        "camera": str(camera),
                        "shape": [int(value) for value in image.shape],
                        "jpeg": bytes(encoded),
                    }
                )
                self._prune_locked(now_mono)
        except Exception:
            # Diagnostics must never interrupt acquisition or cause a motion
            # failure of their own.
            return

    def record_event(self, kind: str, payload: Any) -> None:
        """Record a stage, terminal, or other short-lived run event."""
        now_mono = time.monotonic()
        try:
            with self._lock:
                self._record_history_locked(
                    self._events, str(kind), payload, now_mono
                )
        except Exception:
            return

    def record_log(self, line: str) -> None:
        """Record one complete terminal line in the recent event history."""
        self.record_event("terminal", {"line": str(line)})

    def record_status(self, status: dict[str, Any]) -> None:
        """Record one hardware/gripper status callback."""
        now_mono = time.monotonic()
        try:
            with self._lock:
                self._record_history_locked(
                    self._statuses,
                    "hardware_status",
                    status,
                    now_mono,
                )
        except Exception:
            return

    def save_failure(
        self,
        reason: str,
        result_snapshot: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        failure_monotonic_s: float | None = None,
    ) -> dict[str, Any]:
        """Persist the recent context in ``failure_context/`` once."""
        failure_mono = (
            time.monotonic()
            if failure_monotonic_s is None
            else float(failure_monotonic_s)
        )
        if not np.isfinite(failure_mono):
            failure_mono = time.monotonic()
        with self._lock:
            if self._saved:
                return {
                    "directory": "failure_context",
                    "window_s": self.window_s,
                    "already_saved": True,
                }
            self._saved = True
            self._prune_locked(failure_mono)
            cutoff = failure_mono - self.window_s
            frames = [
                item for item in self._frames
                if cutoff <= float(item["monotonic_s"]) <= failure_mono
            ]
            events = [
                item for item in self._events
                if cutoff <= float(item["monotonic_s"]) <= failure_mono
            ]
            statuses = [
                item for item in self._statuses
                if cutoff <= float(item["monotonic_s"]) <= failure_mono
            ]

        context_directory = self.run_directory / "failure_context"
        image_directory = context_directory / "images"
        artifact_directory = context_directory / "artifacts"
        image_directory.mkdir(parents=True, exist_ok=True)
        artifact_directory.mkdir(parents=True, exist_ok=True)

        frame_records = []
        for index, item in enumerate(frames, start=1):
            before_s = failure_mono - float(item["monotonic_s"])
            camera_name = str(item["camera"]).lower().replace(" ", "_")
            filename = (
                f"pre_failure_{index:04d}_{camera_name}_"
                f"{before_s:.3f}s_before.jpg"
            )
            image_path = image_directory / filename
            try:
                image_path.write_bytes(item["jpeg"])
            except OSError as error:
                frame_records.append(
                    {
                        "sequence": int(item["sequence"]),
                        "camera": item["camera"],
                        "save_error": str(error),
                    }
                )
                continue
            frame_records.append(
                {
                    "sequence": int(item["sequence"]),
                    "camera": item["camera"],
                    "wall_time_utc": item["wall_time_utc"],
                    "monotonic_s": float(item["monotonic_s"]),
                    "seconds_before_failure": round(before_s, 6),
                    "shape": item["shape"],
                    "path": str(image_path.relative_to(context_directory)),
                }
            )

        _write_jsonl(context_directory / "events.jsonl", events)
        _write_jsonl(context_directory / "hardware_status.jsonl", statuses)
        _write_jsonl(context_directory / "frames.jsonl", frame_records)

        copied_artifacts = []
        for path in self.run_directory.iterdir():
            if not path.is_file() or path.name in {
                "result.json",
                "failure_context.json",
            }:
                continue
            if path.name not in {
                "terminal_full.log",
                "recovery_state.json",
                "v1_inventory_state.json",
                "v1_manifest.json",
                "side_pixel_servo_history.json",
                "column_pixel_servo_history.json",
            } and path.suffix not in {".csv", ".jsonl"}:
                continue
            destination = artifact_directory / path.name
            try:
                shutil.copy2(path, destination)
            except OSError:
                continue
            copied_artifacts.append(
                str(destination.relative_to(context_directory))
            )

        failure_payload = {
            "schema": "wrist_tube_sorter.failure_context.v1",
            "failure_time_utc": _utc_timestamp(
                self._started_epoch + failure_mono - self._started_mono
            ),
            "failure_monotonic_s": failure_mono,
            "window_s": self.window_s,
            "reason": str(reason),
            "frame_count": len(frame_records),
            "event_count": len(events),
            "hardware_status_count": len(statuses),
            "frames_file": "frames.jsonl",
            "events_file": "events.jsonl",
            "hardware_status_file": "hardware_status.jsonl",
            "copied_artifacts": copied_artifacts,
            "result_snapshot_file": "result_snapshot.json",
        }
        if extra:
            failure_payload["extra"] = _json_safe(extra)
        (context_directory / "failure_context.json").write_text(
            json.dumps(failure_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (context_directory / "result_snapshot.json").write_text(
            json.dumps(
                _json_safe(result_snapshot or {}),
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return {
            "directory": "failure_context",
            "manifest": "failure_context/failure_context.json",
            "window_s": self.window_s,
            "frame_count": len(frame_records),
            "event_count": len(events),
            "hardware_status_count": len(statuses),
        }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write one JSON object per line for easy post-run replay."""
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(
                json.dumps(_json_safe(row), ensure_ascii=False) + "\n"
            )


