"""Run evidence and inventory state for the isolated V1 grasp-place flow."""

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


def save_run_manifest(
    run_directory: Path,
    arguments: Any,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Freeze effective inputs before connecting to either camera or arm."""
    package = Path(__file__).resolve().parent
    hashes = {}
    for name in (
        "grasp_interpolated.py",
        "side_place_servo.py",
        "pixel_placement.py",
        "side_clearance.py",
        "wrist_frame_anchor.py",
        "wrist_upper_tip.py",
        "perception.py",
        "source_rack.py",
        "sparse_rack.py",
        "piper_hardware.py",
        "v1_runtime.py",
        "failure_classification.py",
        "failure_context.py",
        "retry_session.py",
        "result_directories.py",
        "placement_entry.py",
        "entry_geometry.py",
        "placement_control.py",
        "execution_response.py",
        "adaptive_learning.py",
        "v1_placement_geometry.py",
        "fixed_side_grid.py",
        "successful_positions.py",
        "workflow.py",
        "tracking_worker.py",
        "execution_hooks.py",
    ):
        hashes[name] = sha256((package / name).read_bytes()).hexdigest()
    hashes["gui/camera_preview.py"] = sha256(
        (package.parent / "gui" / "camera_preview.py").read_bytes()
    ).hexdigest()
    for name in ("gui/app.py", "gui/controller.py"):
        hashes[name] = sha256((package.parent / name).read_bytes()).hexdigest()
    hashes["scripts/annotate_d415_entry.py"] = sha256(
        (package.parent/"scripts"/"annotate_d415_entry.py").read_bytes()).hexdigest()
    payload = {
        "schema": "wrist-grasp-place-v1",
        "created_at_utc": _timestamp(),
        "arguments": vars(arguments).copy(),
        "effective_config": dict(config),
        "code_sha256": hashes,
        "camera_serials": {
            "wrist": config.get("camera", {}).get("serial"),
            "side": config.get("side_camera", {}).get("serial"),
        },
        "arm_model": config.get("arm", {}).get("model"),
        "arm_firmware": config.get("arm", {}).get("firmware"),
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
