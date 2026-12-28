"""Per-run metadata and a plain-text copy of the operator console."""
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock
from zoneinfo import ZoneInfo

from .terminal_logging import plain_text


def run_path(parent: Path, label: str) -> Path:
    """Choose a sortable name. The caller must reserve it with exclusive mkdir."""
    if not label or Path(label).name != label or label in (".", ".."):
        raise ValueError("Invalid run label")
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    return Path(parent) / f"{stamp}_{label}"


def revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
            text=True, stderr=subprocess.DEVNULL, timeout=2).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def model_info(path: Path) -> dict:
    path = Path(path)
    data = {"checkpoint": str(path)}
    if path.is_file():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        data["sha256"] = digest.hexdigest()
    return data


def event(directory: Path, kind: str, **fields) -> None:
    entry = dict(time=datetime.now(timezone.utc).isoformat(), event=kind, **fields)
    with (directory / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


class _Mirror:
    """Leave protocol lines, interactive input checks and terminal colours intact."""

    def __init__(self, stream, log, lock):
        self.stream, self.log, self.lock = stream, log, lock

    def __getattr__(self, key):
        return getattr(self.stream, key)

    def write(self, text):
        with self.lock:
            count = self.stream.write(text)
            self.log.write(plain_text(text))
            return count

    def flush(self):
        with self.lock:
            self.stream.flush()
            self.log.flush()


@contextmanager
def record_run(directory: Path, *, task: str, config: dict) -> Iterator[None]:
    """Add a common index without changing native evidence or control messages."""
    snapshot = {"task": task, "run_id": directory.name, "git_commit": revision(), **config}
    with (directory / "config_snapshot.json").open("x", encoding="utf-8") as stream:
        json.dump(snapshot, stream, indent=2, ensure_ascii=False, default=str)
    event(directory, "started", task=task)
    failure = None
    try:
        lock = Lock()
        with (directory / "console.log").open("x", buffering=1, encoding="utf-8") as log:
            with redirect_stdout(_Mirror(sys.stdout, log, lock)), redirect_stderr(_Mirror(sys.stderr, log, lock)):
                yield
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # A native report (notably box result.json) remains authoritative.
        try:
            result = directory / "result.json"
            report = next((directory / name for name in ("result.json", "complete.json", "run_report.json")
                           if (directory / name).is_file()), None)
            data = json.loads(report.read_text()) if report else {}
            status = data.get("status") or data.get("outcome") or ("failed" if failure else "interrupted")
            if not result.exists():
                summary = dict(task=task, status=status, report=report.name if report else None,
                               error=data.get("error") or failure, physical_outcome="unverified")
                with result.open("x", encoding="utf-8") as stream:
                    json.dump(summary, stream, ensure_ascii=False, indent=2)
            event(directory, "finished", status=status, error=data.get("error") or failure)
        except (OSError, ValueError):
            if failure is None:
                raise
