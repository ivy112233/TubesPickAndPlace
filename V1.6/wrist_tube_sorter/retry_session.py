"""Persistent records for GUI automatic retry sessions."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .failure_classification import classify_failure
from .result_directories import new_run_directory


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class RetrySessionRecorder:
    """Write append-only attempt records and a small session manifest."""

    def __init__(
        self,
        results_root: str | Path,
        source: str,
        destination: str,
        tube_id: str,
    ) -> None:
        self.directory = new_run_directory(results_root)
        self.attempts_root = self.directory / "attempts"
        self.attempts_root.mkdir(parents=True, exist_ok=False)
        self.attempts_path = self.directory / "attempts.jsonl"
        self.manifest_path = self.directory / "session.json"
        self.payload: dict[str, Any] = {
            "schema": "wrist_tube_sorter.retry_session.v1",
            "created_at_utc": _timestamp(),
            "status": "running",
            "source": str(source),
            "destination": str(destination),
            "tube_id": str(tube_id),
            "attempt_count": 0,
            "failure_categories": {},
            "attempts_file": "attempts.jsonl",
        }
        self._write_manifest()

    def _write_manifest(self) -> None:
        temporary = self.manifest_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.manifest_path)

    def record_attempt(
        self,
        attempt: int,
        run_directory: str | Path | None,
        result: dict[str, Any] | None,
        exception: str | None = None,
    ) -> None:
        result = result or {}
        failure = dict(result.get("failure") or {})
        if exception is not None and not failure:
            failure = classify_failure(exception, result).as_dict()
        category = str(failure.get("category", "unknown"))
        categories = self.payload.setdefault("failure_categories", {})
        if category != "unknown" or exception is not None:
            categories[category] = int(categories.get(category, 0)) + 1
        record = {
            "at_utc": _timestamp(),
            "attempt": int(attempt),
            "run_directory": (
                None if run_directory is None else str(run_directory)
            ),
            "outcome": result.get("outcome", "FAIL"),
            "failure": failure,
            "reason": result.get("reason") or exception,
            "failure_context": result.get("failure_context"),
            "diagnostic_images": result.get("diagnostic_images", []),
            "diagnostic_csv": result.get("diagnostic_csv", []),
            "recovery": result.get("recovery"),
            "recovery_result": result.get("recovery_result"),
            "inventory_state": result.get("inventory_state"),
            "exception": exception,
        }
        with self.attempts_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.payload["attempt_count"] = int(attempt)
        self._write_manifest()

    def finish(self, status: str, reason: str | None = None) -> None:
        self.payload["status"] = str(status)
        self.payload["finished_at_utc"] = _timestamp()
        if reason:
            self.payload["reason"] = str(reason)
        self._write_manifest()
