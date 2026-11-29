"""Best-effort fallback on a separate path when the primary record cannot write."""

from datetime import datetime, timezone
from pathlib import Path
import sys
import threading

from .storage import atomic_json, json_value
from ..workflow.errors import TaskError, failure_dict


class RecordingError(TaskError):
    def __init__(self, operation, error, fallback_path=None):
        super().__init__("unknown", "recording_write_failed",
                         f"Cannot persist {operation}: {error}", operation=operation,
                         fallback_path=None if fallback_path is None else str(fallback_path))


class FallbackJournal:
    """One JSON per task; stderr remains available if both filesystems fail."""

    def __init__(self, root, task_id, primary_path, backend, request):
        self.path = Path(root)/f"{task_id}.json"
        self.lock = threading.RLock()
        self.data = {"schema_version": 4, "task_id": task_id,
                     "primary_path": str(primary_path), "backend": backend,
                     "request": json_value(request), "physical_outcome": "unverified",
                     "recording_incomplete": True, "storage_errors": []}

    def write(self, operation, error, summary=None):
        with self.lock:
            self.data["updated_at"] = datetime.now(timezone.utc).isoformat()
            if error is not None:
                self.data["storage_errors"].append(failure_dict(error, operation))
            if summary is not None:
                self.data["summary"] = json_value(summary)
            try:
                atomic_json(self.path, self.data)
            except Exception as backup_error:
                print(f"V4 RECORDING FAILURE: {operation}: {error}; "
                      f"fallback also failed: {backup_error}", file=sys.stderr, flush=True)
                return None
            if error is not None:
                print(f"V4 RECORDING FAILURE: {operation}: {error}; "
                      f"fallback saved at {self.path}", file=sys.stderr, flush=True)
            return self.path
