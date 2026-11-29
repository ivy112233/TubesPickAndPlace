"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

from datetime import datetime, timezone

from hashlib import sha256

import json

from pathlib import Path

from typing import Any, Mapping

STATES = {
    "UNKNOWN",
    "SOURCE_VERIFIED",
    "IN_GRIPPER",
    "RELEASED_UNVERIFIED",
    "PLACED_VERIFIED",
}


TRANSITIONS = {
    "UNKNOWN": {
        "SOURCE_VERIFIED", "IN_GRIPPER", "RELEASED_UNVERIFIED", "UNKNOWN"
    },
    "SOURCE_VERIFIED": {"IN_GRIPPER", "UNKNOWN"},
    "IN_GRIPPER": {"RELEASED_UNVERIFIED", "UNKNOWN"},
    "RELEASED_UNVERIFIED": {"PLACED_VERIFIED", "UNKNOWN"},
    "PLACED_VERIFIED": set(),
}


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    """Replace a small evidence file without exposing a partial write."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def save_run_manifest(run_directory: Path, arguments: Any, config: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze only this private grasp snapshot and its effective inputs."""
    package = Path(__file__).resolve().parent
    payload = {
        "schema": "v4-isolated-v16-grasp",
        "created_at_utc": _timestamp(),
        "arguments": vars(arguments).copy(),
        "effective_config": dict(config),
        "code_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                        for p in sorted(package.glob("*.py"))},
        "provenance": json.loads((package / "provenance.json").read_text()),
        "placement_executed": False,
    }
    _write_json(run_directory / "v1_manifest.json", payload)
    return payload


class InventoryState:
    """Persist evidence before and after every irreversible tube transfer."""

    def __init__(
        self,
        run_directory: Path,
        source: str | None,
        destination: str | None,
    ) -> None:
        self.path = run_directory / "v1_inventory_state.json"
        self.source = source
        self.destination = destination
        self.state = "UNKNOWN"
        self.timeline: list[dict[str, Any]] = []
        self.record("UNKNOWN", "task-created")

    def record(
        self,
        new_state: str,
        reason: str,
        evidence: Mapping[str, Any] | None = None,
    ) -> None:
        if new_state not in STATES:
            raise ValueError(f"invalid inventory state: {new_state}")
        if new_state != self.state and new_state not in TRANSITIONS[self.state]:
            raise RuntimeError(
                f"inventory transition {self.state} -> {new_state} is invalid"
            )
        self.state = new_state
        self.timeline.append(
            {
                "at_utc": _timestamp(),
                "state": new_state,
                "reason": reason,
                "evidence": dict(evidence or {}),
            }
        )
        _write_json(
            self.path,
            {
                "schema": "wrist-inventory-v1",
                "source": self.source,
                "destination": self.destination,
                "state": self.state,
                "timeline": self.timeline,
            },
        )


