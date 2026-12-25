"""Record one operator-aligned empty tool using measured joint/TCP feedback."""

from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import numpy as np

from tube_sorting.common.recording.storage import locked_json, json_value
from tube_sorting.common.workflow.errors import TaskError
from tube_sorting.common.workflow.types import slot_indices


class SlotStore:
    def __init__(self, path):
        self.path = Path(path)

    def save(self, box, slot, snapshot, *, width_m, backend, rack_id, tool_id,
             evidence=(), task_id=None):
        slot_indices(slot)
        slot = slot.upper()
        if not str(rack_id).strip() or not str(tool_id).strip():
            raise ValueError("A slot record requires explicit rack and tool identities")
        if box != 2 or not np.isfinite(width_m) or not 0 < width_m <= .07:
            raise ValueError("Teaching requires box 2 and a measured width in (0, .07] m")
        record = {
            "record_id": uuid.uuid4().hex, "box_id": box, "slot_id": slot,
            "joint_rad": snapshot.joint_rad, "tcp_pose": snapshot.tcp_pose,
            "taught_z_m": float(snapshot.tcp_pose[2]),
            "gripper_target_m": width_m, "gripper_actual_m": snapshot.gripper_m,
            "slot_clear_width_m": width_m, "rack_id": rack_id, "tool_id": tool_id,
            "source_stamps": snapshot.source_stamps, "captured_at": snapshot.captured_at,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "backend": backend, "origin": "measured_feedback", "evidence": list(evidence),
            "task_id": task_id,
        }
        with locked_json(self.path, {"schema_version": 4, "records": {}}) as data:
            history = data["records"].setdefault(f"{box}:{slot}", [])
            record["revision"] = len(history) + 1
            history.append(json_value(record))
        return json_value(record)

    def get(self, box, slot, *, record_id=None, backend=None):
        slot_indices(slot)
        slot = slot.upper()
        data = json.loads(self.path.read_text()) if self.path.exists() else {"records": {}}
        history = data["records"].get(f"{box}:{slot}", [])
        matches = [r for r in history if (record_id is None or r["record_id"] == record_id)
                   and (backend is None or r["backend"] == backend)]
        if not matches:
            raise TaskError("motion", "slot_record_missing", f"Teach slot {box}:{slot} before transfer", record_id=record_id)
        return matches[-1]


class SlotTeaching:
    def __init__(self, hardware, transport, config, store):
        self.hardware, self.transport, self.config, self.store = hardware, transport, config, store

    def approach(self, slot, width_m):
        if not np.isfinite(width_m) or not 0 < width_m <= .07:
            raise ValueError("Enter the measured clear slot width in metres")
        target = self.transport.slot_pose(2, slot)
        target[2] = self.config["teaching"]["z_m"]
        self.transport.approach(target)
        self.hardware.move_gripper(width_m, self.config["grasp"]["force_n"], tolerance_m=.001)

    def jog(self, dx_m, dy_m):
        step = np.asarray([dx_m, dy_m], dtype=float)
        if not np.isfinite(step).all() or np.linalg.norm(step) > .01:
            raise ValueError("XY teaching jog must be finite and at most 10 mm")
        before = self.hardware.snapshot()
        target = before.tcp_pose.copy()
        target[:2] += step
        self.transport.move_linear(target, self.config["teaching"]["speed_percent"])

    def save(self, slot, width_m, *, rack_id, tool_id, recorder=None, evidence=()):
        measured = self.hardware.snapshot()
        if recorder:
            recorder.event("teach_save", critical=True, slot=slot, feedback=measured)
        return self.store.save(2, slot, measured, width_m=width_m,
                               backend=self.hardware.backend, rack_id=rack_id,
                               tool_id=tool_id, evidence=evidence,
                               task_id=None if recorder is None else recorder.task_id)
