"""One simplified task: no verification state, regrasp or inferred success."""

from contextlib import nullcontext
import threading

from tube_sorting.common.vision.grasp.service import Grasp
from tube_sorting.common.inventory.service import Inventory
from ..placement.service import Placement
from tube_sorting.common.pressing.service import Pressing
from tube_sorting.common.recording.paths import recording_root
from tube_sorting.common.recording.service import TaskRecorder
from ..recovery.service import end_attempt
from tube_sorting.common.motion.service import Transport, RouteStore
from tube_sorting.common.workflow.errors import ExecutionCancelled
from tube_sorting.common.workflow.types import TaskContext


class TaskRunner:
    def __init__(self, config, hardware, cameras, observer, center, tracker):
        self.config, self.hardware, self.cameras = config, hardware, cameras
        self.observer, self.center, self.tracker = observer, center, tracker
        self.cancel = hardware.cancel
        self.busy = threading.Lock()

    def run(self, request, record, profile, *, require_prepared=True, recorder=None):
        if not self.busy.acquire(blocking=False):
            raise RuntimeError("One action task is already active")
        status = "error"
        context = None
        try:
            recorder = recorder or TaskRecorder(
                recording_root(self.config, self.hardware.backend), self.config, request,
                backend=self.hardware.backend)
            recorder.on_phase = getattr(self, "phase_callback", None)
            context = TaskContext(request, recorder, self.cancel)
            if record["slot_id"] != request.target_slot or record["box_id"] != request.target_box:
                raise ValueError("Selected record does not belong to the requested target slot")
            if record["backend"] != self.hardware.backend:
                raise ValueError("Physical execution cannot use a simulated teaching record")
            prepared = RouteStore(self.config.path(self.config["transport"]["routes_path"])).get(
                record, profile, backend=self.hardware.backend, config_hash=self.config.route_fingerprint,
            ) if require_prepared else None
            recorder.event("slot_binding", record_id=record["record_id"],
                           route_id=None if prepared is None else prepared["route_id"],
                           record=record, prepared_route=prepared, profile=profile)
            def on_frame(frame):
                recorder.observe_frame(frame)
                callback = getattr(self, "frame_callback", None)
                if callback:
                    callback(frame)
            self.cameras.on_frame = on_frame
            transport = Transport(self.hardware, self.config, context)
            Inventory(self.config.path(self.config["inventory"]["path"])).begin(recorder.task_id, request)
            manager = getattr(self.hardware, "monitor", nullcontext)
            with manager():
                Grasp(self.config, self.hardware, self.cameras, self.observer,
                      self.center, self.tracker, transport, context).execute()
            with manager():
                context.stage("TRANSFER")
                Placement(self.config, self.hardware, transport, context).execute(record, prepared)
                Pressing(self.config, self.hardware, transport, context).execute(record, profile, prepared)
            with manager():
                survey = self.config["survey_seed"]["tcp_pose"]
                transport.approach(survey, speed_percent=self.config["arm"]["observation_speed_percent"])
                context.stage("FINISH")
                status = "completed"
        except Exception as error:
            status = "cancelled" if isinstance(error, ExecutionCancelled) else "error"
            if context is not None:
                end_attempt(self.hardware, context, error)
            else:
                raise
        finally:
            self.cameras.on_frame = None
            try:
                if context is not None:
                    try:
                        Inventory(self.config.path(self.config["inventory"]["path"])).apply(
                            recorder.task_id, request, completed=status == "completed", released=context.released,
                        )
                    except Exception as storage_error:
                        status = "error"
                        recorder.failure(storage_error, "INVENTORY")
                    recorder.close(status, release_command_started=context.released,
                                   press_command_started=context.press_started)
            finally:
                self.busy.release()
        return recorder.path
