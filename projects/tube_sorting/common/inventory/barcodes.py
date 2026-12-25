"""Durable barcode identity, separate from visually measured rack occupancy."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import sqlite3

from ..recording.storage import dumps, json_value
from ..workflow.errors import TaskError


def validate_barcode(value: str) -> str:
    """Keep identity text and leading zeros exactly as emitted by the scanner."""
    if (not isinstance(value, str) or not value or len(value) > 256
            or value != value.strip() or not all(char.isprintable() for char in value)):
        raise ValueError("编号须为1～256个可打印字符，不能含首尾空格或控制字符")
    return value


class BarcodeStore:
    """Commit each attempt before placement, preserving legacy and repeated scans."""

    def __init__(self, config, backend: str):
        if backend not in {"physical", "simulation"}:
            raise ValueError("Unknown barcode backend")
        self.path = config.path(f"data/gui/{backend}_barcodes.sqlite3")
        self.backend = backend

    @contextmanager
    def connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=5.)
        try:
            connection.execute("PRAGMA synchronous=FULL")
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("CREATE TABLE IF NOT EXISTS tubes ("
                                   "barcode TEXT PRIMARY KEY, attempt_path TEXT UNIQUE NOT NULL, "
                                   "record_json TEXT NOT NULL)")
                connection.execute("CREATE TABLE IF NOT EXISTS scan_records ("
                                   "id INTEGER PRIMARY KEY, barcode TEXT NOT NULL, "
                                   "attempt_path TEXT UNIQUE NOT NULL, record_json TEXT NOT NULL)")
                connection.execute("CREATE INDEX IF NOT EXISTS scan_records_barcode ON scan_records(barcode)")
                # Copy old records without deleting or rewriting the original table.
                connection.execute("INSERT OR IGNORE INTO scan_records (barcode, attempt_path, record_json) "
                                   "SELECT barcode, attempt_path, record_json FROM tubes ORDER BY rowid")
                yield connection
        finally:
            connection.close()

    def register(self, record: dict, *, allow_duplicate: bool = False) -> dict:
        code = validate_barcode(record["barcode"])
        if record["backend"] != self.backend:
            raise ValueError("Barcode backend mismatch")
        if type(allow_duplicate) is not bool:
            raise ValueError("allow_duplicate must be a boolean")
        record = json_value(record)
        record["duplicate_barcode_check_enabled"] = not allow_duplicate
        try:
            with self.connection() as connection:
                if not allow_duplicate and connection.execute(
                        "SELECT 1 FROM scan_records WHERE barcode=?", (code,)).fetchone():
                    raise TaskError("operator", "duplicate_barcode", "编号已入库；请人工核对，未放置", barcode=code)
                connection.execute("INSERT INTO scan_records (barcode, attempt_path, record_json) VALUES (?, ?, ?)",
                                   (code, record["attempt_path"], dumps(record)))
        except sqlite3.IntegrityError as error:
            raise TaskError("operator", "duplicate_attempt", "本次运行已入库，不能重复提交同一次运行；未放置",
                            barcode=code) from error
        return record

    def finish(self, barcode: str, attempt_path: str, report: dict) -> dict:
        """A finished command sequence still makes no claim of physical success."""
        with self.connection() as connection:
            row = connection.execute("SELECT record_json FROM scan_records WHERE barcode=? AND attempt_path=?",
                                     (barcode, attempt_path)).fetchone()
            if row is None:
                raise ValueError("Registered barcode/attempt missing")
            record = json.loads(row[0])
            status = ("simulation_completed" if report.get("status") == "demo_completed" else
                      "placement_command_completed" if report.get("placement_executed") else "needs_review")
            record.update(status=status,
                          finished_at_utc=datetime.now(timezone.utc).isoformat(),
                          run_status=report.get("status"), error=report.get("error"),
                          release_command_started=report.get("release_command_started", False),
                          placement_state=report.get("placement_state"), physical_outcome="unverified")
            record = json_value(record)
            connection.execute("UPDATE scan_records SET record_json=? WHERE barcode=? AND attempt_path=?",
                               (dumps(record), barcode, attempt_path))
        return record

    def recent(self, limit: int = 200) -> list[dict]:
        if not self.path.exists():
            return []
        with self.connection() as connection:
            return [json.loads(row[0]) for row in connection.execute(
                "SELECT record_json FROM scan_records ORDER BY id DESC LIMIT ?", (limit,))]
