"""Numbered capture groups with resume and recoverable replacement of one group."""

from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
from uuid import uuid4

from .records import file_reference, load_sample, sample_paths
from .targets import sample_observation
from tube_sorting.common.recording.storage import atomic_json


class CaptureSession:
    """Own a capture directory; only complete groups enter the solver's inputs."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.lock = None
        self.records = {}
        self.journal = self.directory / ".retake_transaction.json"

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = (self.directory / ".capture.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._recover_retake()
            self.records = {path.parent.name: load_sample(path)
                            for path in sample_paths(self.directory)}
        except Exception:
            self.lock.close()
            raise
        return self

    def __exit__(self, *args):
        if self.lock is not None:
            self.lock.close()

    @property
    def next_name(self):
        numbers = [int(match.group(1)) for path in self.directory.iterdir()
                   if (match := re.fullmatch(r"pose_(\d+)", path.name))]
        return f"pose_{max(numbers, default=0) + 1:02d}"

    def summary(self):
        return {"count": len(self.records), "next_name": self.next_name,
                "groups": [{"name": name,
                            "reprojection_rms_px": sample_observation(record)["reprojection_rms_px"]}
                           for name, record in self.records.items()]}

    def _journal_path(self, key, data):
        path = (self.directory / data[key]).resolve()
        if not path.is_relative_to(self.directory) or path == self.directory:
            raise ValueError("Retake recovery path is outside this session")
        return path

    def _recover_retake(self):
        """Restore the previous group if interrupted between the two renames."""
        if not self.journal.exists():
            return
        data = json.loads(self.journal.read_text())
        target = self._journal_path("target", data)
        backup = self._journal_path("backup", data)
        if target.exists():
            load_sample(target / "sample.json")
            digest = file_reference(target / "sample.json")["sha256"]
            if digest not in {data["previous_sha256"], data["replacement_sha256"]}:
                raise ValueError("Retake recovery found an unexpected sample; preserve and inspect it")
        else:
            load_sample(backup / "sample.json")
            if file_reference(backup / "sample.json")["sha256"] != data["previous_sha256"]:
                raise ValueError("Retake backup hash mismatch")
            backup.rename(target)
        self.journal.unlink()

    def save(self, writer, *, replace_name=None):
        """Validate the new group fully before touching an existing capture."""
        if self.lock is None or self.lock.closed:
            raise RuntimeError("Capture session is not locked")
        if replace_name is not None and replace_name not in self.records:
            raise ValueError("Select an existing group to retake")
        name = replace_name or self.next_name
        target = self.directory / name
        stage = self.directory / ".pending" / uuid4().hex
        writer(stage)
        replacement = load_sample(stage / "sample.json")
        if self.records:
            reference = next(iter(self.records.values()))
            if any(replacement[key] != reference[key] for key in ("camera_signature", "arm", "frames")):
                raise ValueError("Camera/robot settings changed; start a new capture session")
            if sample_observation(replacement)["target"] != sample_observation(reference)["target"]:
                raise ValueError("Target identity/size changed; start a new capture session")
        backup = None
        if replace_name is not None:
            backup = self.directory / ".retakes" / (
                f"{name}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{uuid4().hex[:8]}"
            )
            backup.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(self.journal, {
                "target": name, "backup": str(backup.relative_to(self.directory)),
                "previous_sha256": file_reference(target / "sample.json")["sha256"],
                "replacement_sha256": replacement["source"]["sha256"],
            })
            try:
                target.rename(backup)
                stage.rename(target)
                self.journal.unlink()
            except Exception:
                self._recover_retake()
                raise
        else:
            if target.exists():
                raise FileExistsError(f"Capture destination already exists: {target}")
            stage.rename(target)
        self.records[name] = dict(replacement, source=file_reference(target / "sample.json"))
        return {"name": name, "replaced": replace_name is not None,
                "backup": None if backup is None else str(backup), **self.summary()}
