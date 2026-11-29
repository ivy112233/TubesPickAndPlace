"""Explicit human outcome labels, separate from software completion status."""

from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

from .storage import locked_json
from .service import rebuild_index
from ..workflow.errors import CATEGORIES


def label_result(task, outcome, *, note, category=None, code=None):
    task = Path(task)
    if outcome not in {"success", "failed"} or not note.strip():
        raise ValueError("A manual outcome requires success/failed and an observation note")
    if outcome == "failed" and (category not in CATEGORIES or not code):
        raise ValueError("A manual failure requires one of the eight categories and a failure code")
    with (task/".owner.lock").open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Wait until the task has ended before labeling its outcome") from error
        with locked_json(task/"summary.json", {}) as summary:
            if not summary or summary["execution_status"] == "running":
                raise ValueError("Finish or recover the task before labeling its outcome")
            label = {"source":"manual", "outcome":outcome, "note":note,
                     "category":category, "code":code, "utc":datetime.now(timezone.utc).isoformat()}
            summary.setdefault("manual_annotations", []).append(label)
            summary["physical_outcome"] = outcome
            summary["physical_outcome_source"] = "manual"
            summary["physical_failure"] = label if outcome == "failed" else None
    rebuild_index(task.parent)
    return label
