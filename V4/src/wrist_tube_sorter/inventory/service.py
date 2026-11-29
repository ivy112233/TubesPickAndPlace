"""Command-derived inventory; no inference of verified physical success."""

from ..recording.storage import locked_json


class Inventory:
    def __init__(self, path):
        self.path = path

    def begin(self, task_id, request):
        """Mark both slots uncertain before motion, including a process crash."""
        with locked_json(self.path, {"schema_version": 4, "slots": {}, "applied_tasks": []}) as inventory:
            for box, slot in [(request.source_box, request.source_slot),
                              (request.target_box, request.target_slot)]:
                inventory["slots"][f"{box}:{slot}"] = {
                    "expected": "unknown", "basis": "commanded",
                    "physical_outcome": "unverified", "task_id": task_id,
                    "execution_status": "running",
                }

    def apply(self, task_id, request, *, completed, released=False):
        default = {"schema_version": 4, "slots": {}, "applied_tasks": []}
        with locked_json(self.path, default) as inventory:
            if task_id in inventory["applied_tasks"]:
                return
            for box, slot, expected in [
                (request.source_box, request.source_slot, "empty"),
                (request.target_box, request.target_slot, "occupied"),
            ]:
                inventory["slots"][f"{box}:{slot}"] = {
                    "expected": expected if completed else "unknown",
                    "basis": "commanded", "physical_outcome": "unverified",
                    "task_id": task_id, "release_command_started": released,
                    "execution_status": "completed" if completed else "error_or_cancelled",
                }
            inventory["applied_tasks"].append(task_id)
