"""A recorded operator teaching attempt, with deterministic resource cleanup."""

from contextlib import nullcontext

from .service import SlotStore, SlotTeaching
from tube_sorting.common.recording.paths import recording_root
from tube_sorting.common.recording.service import TaskRecorder
from tube_sorting.common.motion.service import Transport
from tube_sorting.common.workflow.errors import ExecutionCancelled
from tube_sorting.common.workflow.types import TaskContext, TeachingRequest


class TeachingSession:
    def __init__(self, config, backend, cancel, *, on_frame=None,
                 hardware_factory=None, camera_factory=None):
        self.config, self.backend, self.cancel = config, backend, cancel
        self.on_frame = on_frame
        self.hardware_factory, self.camera_factory = hardware_factory, camera_factory
        self.hardware = self.cameras = self.recorder = self.service = None
        self.lease = None
        self.closed = False

    def start(self, slot, width_m):
        self.request = TeachingRequest(slot, width_m)
        self.recorder = TaskRecorder(recording_root(self.config, self.backend),
                                     self.config, self.request, backend=self.backend)
        self.context = TaskContext(self.request, self.recorder, self.cancel)
        self.context.phase = "TEACH_INITIALIZE"
        try:
            if self.backend == "physical":
                from tube_sorting.common.hardware.ownership import DeviceLease
                self.lease = DeviceLease(self.config)
            if self.hardware_factory is None:
                from ..interface.runtime import teaching_hardware
                self.hardware_factory = teaching_hardware
            self.hardware = self.hardware_factory(self.config, self.backend, self.cancel)
            self.hardware.connect()
            if self.camera_factory is not None:
                self.cameras = self.camera_factory(self.config, self.receive_frame)
            elif self.backend == "physical":
                from tube_sorting.common.hardware.cameras import CameraHub
                self.cameras = CameraHub(self.config, self.receive_frame)
            if self.cameras is not None:
                self.cameras.start()
            path = (self.config["teaching"]["records_path"] if self.backend == "physical"
                    else "data/simulation/slot_teaching.json")
            transport = Transport(self.hardware, self.config, self.context)
            self.service = SlotTeaching(self.hardware, transport, self.config,
                                        SlotStore(self.config.path(path)))
            self.context.stage("TEACH_APPROACH")
            with getattr(self.hardware, "monitor", nullcontext)():
                self.service.approach(self.request.target_slot, width_m)
        except Exception as error:
            self.fail(error)
            raise
        return self

    def receive_frame(self, frame):
        self.recorder.observe_frame(frame)
        if self.on_frame:
            self.on_frame(frame)

    def jog(self, dx_m, dy_m):
        if self.closed:
            raise RuntimeError("Teaching session is closed")
        try:
            self.context.stage("TEACH_ALIGN")
            with getattr(self.hardware, "monitor", nullcontext)():
                return self.service.jog(dx_m, dy_m)
        except Exception as error:
            self.fail(error)
            raise

    def save(self, *, rack_id, tool_id):
        if self.closed:
            raise RuntimeError("Teaching session is closed")
        try:
            self.context.stage("TEACH_SAVE")
            # Use the slot/width selected at approach, not edited GUI fields.
            evidence = self.recorder.save_context("teach")
            record = self.service.save(self.request.target_slot, self.request.slot_clear_width_m,
                                       rack_id=rack_id, tool_id=tool_id,
                                       recorder=self.recorder, evidence=evidence)
        except Exception as error:
            self.fail(error)
            raise
        self.close("completed", record_id=record["record_id"])
        return record

    def fail(self, error):
        if self.closed:
            return
        try:
            if self.recorder is not None:
                self.recorder.failure(error, self.context.phase)
        finally:
            try:
                if self.hardware is not None:
                    self.hardware.hold()
            finally:
                self.close("cancelled" if isinstance(error, ExecutionCancelled) else "error", raise_cleanup=False)

    def close(self, status="cancelled", *, raise_cleanup=True, **extra):
        if self.closed:
            return
        self.closed = True
        cleanup_errors = []
        try:
            for resource in [self.cameras, self.hardware]:
                if resource is None:
                    continue
                try:
                    resource.close()
                except Exception as error:
                    cleanup_errors.append(error)
                    if self.recorder is not None:
                        try:
                            self.recorder.failure(error, "CLEANUP")
                        except Exception as recording_error:
                            self.recorder.fallback.write("cleanup_logging", recording_error,
                                                         {"cleanup_error":str(error)})
        finally:
            try:
                if self.recorder is not None:
                    self.recorder.close("error" if cleanup_errors else status, **extra)
            finally:
                if self.lease is not None:
                    self.lease.close()
        if cleanup_errors and raise_cleanup:
            raise cleanup_errors[0]
