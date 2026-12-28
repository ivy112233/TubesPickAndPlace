"""Persistent GUI inventory, episode manifests and conservative retry decisions."""

from datetime import datetime, timezone
import json
from pathlib import Path

from common.diagnostics.run_record import event, revision
from tube_sorting.common.recording.storage import atomic_json, json_value, locked_json
from tube_sorting.common.workflow.types import slot_indices

SPEED_DEFAULTS_REVISION = "2026-10-23-movel10-servo20"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class CycleState:
    """Physical and simulated inventories never share a state file."""

    def __init__(self, config, backend):
        self.path = config.path(f"data/gui/{backend}_state.json")
        self.backend = backend
        self.data = {"schema_version": 1, "backend": backend, "boxes": {"1": {}, "2": {}}}
        self.error = None
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text())
                if not isinstance(data, dict) or data.get("schema_version") != 1 or data.get("backend") != backend:
                    raise ValueError("Unsupported GUI inventory")
                if not isinstance(data.get("boxes"), dict) or set(data["boxes"]) != {"1", "2"}:
                    raise ValueError("Inventory requires both racks")
                for box, slots in data["boxes"].items():
                    if not isinstance(slots, dict):
                        raise ValueError("Invalid rack slots")
                    if box not in ("1", "2"):
                        raise ValueError("Invalid rack")
                    for slot, value in slots.items():
                        slot_indices(slot)
                        if value is not None and type(value) is not bool:
                            raise ValueError("Invalid occupancy")
                self.data = data
            except (ValueError, KeyError, TypeError) as error:
                self.error = str(error)  # Never replace corrupt evidence on load.

    def update(self, records, *, evidence):
        with locked_json(self.path, self.data) as data:
            for box, slots in records.items():
                for slot, value in slots.items():
                    slot_indices(slot)
                    if value is not None and type(value) is not bool:
                        raise ValueError("Occupancy must be true, false or unknown")
                data["boxes"].setdefault(str(box), {}).update(slots)
            data.update(updated_at_utc=utc_now(), evidence=str(evidence))
            self.data = data

    def preferences(self, source, target, speeds):
        with locked_json(self.path, self.data) as data:
            data["preferences"] = dict(source=source, target=target, speed=speeds[0],
                                       grasp_speed=speeds[1], place_speed=speeds[2], movel_speed=speeds[3],
                                       speed_defaults_revision=SPEED_DEFAULTS_REVISION)
            self.data = data

    def invalidate(self, source, target, *, evidence):
        self.update({1: {source: None}, 2: {target: None}}, evidence=evidence)


def retry_decision(report):
    """Retry only a pre-grasp recognition failure after a confirmed hold."""
    if report.get("status") != "failed":
        return False, "非可重试失败状态"
    if any(report.get(key) for key in ("grasp_command_started", "grasp_executed",
                                      "release_command_started", "placement_executed")):
        return False, "已开始抓取或放置，需人工检查实物"
    if report.get("cleanup"):
        return False, "设备清理异常"
    if not report.get("failure_hold", {}).get("requested"):
        return False, "没有确认当前位姿保持"
    recovery = report.get("retry_recovery") or {}
    if not recovery.get("succeeded") or not recovery.get("retry_eligible"):
        return False, "未通过静止、反馈时效、关节/TCP一致性恢复检查"
    failure = report.get("failure") or {}
    if failure.get("category") != "recognition":
        return False, "仅识别失败可自动重试；运动、硬件与停止不自动重试"
    return True, "抓取前识别失败且已保持；下次从观察位1重新定位"


class Episode:
    """Each operator run owns all attempt images/reports and an append-only history."""

    def __init__(self, directory, config, *, backend, source, target, speeds):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.manifest = {"schema_version": 1, "kind": "cycle_episode", "created_at_utc": utc_now(),
                         "status": "running", "backend": backend, "source": source,
                         "target": target, "speeds": speeds, "attempts": []}
        atomic_json(self.directory / "config_snapshot.json", config.values)
        self.manifest["git_commit"] = revision()
        event(self.directory, "started", backend=backend, source=source, target=target)
        self.write()

    def write(self):
        atomic_json(self.directory / "episode.json", self.manifest)

    def attempt(self, number):
        return self.directory / "attempts" / f"attempt_{number:03d}"

    def record(self, number, directory, report):
        eligible, reason = retry_decision(report)
        # Index all evidence without duplicating large camera/tracker data.
        files = [str(p.relative_to(directory)) for p in Path(directory).rglob("*") if p.is_file()]
        entry = json_value({"number": number, "directory": str(Path(directory).relative_to(self.directory)),
                 "status": report.get("status"), "phase": report.get("phase"),
                 "error": report.get("error"), "failure": report.get("failure"),
                 "barcode_record": report.get("barcode_record"),
                 "retry_eligible": eligible, "retry_reason": reason,
                 "images": [p for p in files if p.endswith((".png", ".jpg"))]})
        self.manifest["attempts"].append(entry)
        event(self.directory, "attempt", number=number, status=entry["status"],
              phase=entry["phase"], attempt_dir=entry["directory"])
        atomic_json(Path(directory) / "evidence_index.json", {"files": files})
        with (self.directory / "attempts.jsonl").open("a") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        # Experience records explain failures; they never silently change gains.
        experience = self.config.path(f"data/gui/{self.manifest['backend']}_experience.json")
        with locked_json(experience, {"schema_version": 1, "records": []}) as data:
            data["records"].append({"at_utc": utc_now(), "episode": str(self.directory), **entry})
        self.write()
        return eligible

    def finish(self, report):
        self.manifest.update(status=report.get("status", "failed"), finished_at_utc=utc_now())
        if report.get("barcode_record"):
            self.manifest["barcode_record"] = report["barcode_record"]
        self.write()
        atomic_json(self.directory / "run_report.json", report)
        atomic_json(self.directory / "result.json", {
            "status": self.manifest["status"], "backend": self.manifest["backend"],
            "source": self.manifest["source"], "target": self.manifest["target"],
            "error": report.get("error"), "attempts": len(self.manifest["attempts"]),
            "physical_outcome": "unverified", "report": "run_report.json"})
        event(self.directory, "finished", status=self.manifest["status"], error=report.get("error"))
