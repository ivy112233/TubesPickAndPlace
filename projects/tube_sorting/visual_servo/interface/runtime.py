"""Construct the physical runtime only after selecting its explicit inputs."""

import json

from ..recording.service import TaskRecorder
from ..workflow.errors import ExecutionCancelled


def physical_run(config, request, cancel=None, on_frame=None, on_phase=None):
    """This is an operator-invoked entry point; tests use the simulator."""
    recorder = TaskRecorder(config.path(config["recording"]["root"]), config, request, backend="physical")
    hardware = cameras = lease = None
    delegated = False
    try:
        from ..slot_teaching.service import SlotStore
        from ..pressing.service import load_profile
        from ..transport.service import RouteStore
        record = SlotStore(config.path(config["teaching"]["records_path"])).get(
            request.target_box, request.target_slot, record_id=request.record_id, backend="physical")
        profile = load_profile(config)
        if profile["tool_id"] != record["tool_id"] or profile["rack_id"] != record["rack_id"]:
            raise ValueError("Selected tool/rack profile does not match the selected slot record")
        RouteStore(config.path(config["transport"]["routes_path"])).get(
            record, profile, backend="physical", config_hash=config.route_fingerprint)
        from ..grasp.center import LearnedCenter
        from ..grasp.service import TapirTracker
        from ..hardware.cameras import CameraHub
        from ..observation.service import Observation
        # Model/configuration errors are recorded before enabling hardware.
        center = LearnedCenter(config.path(config["grasp"]["center_model"]))
        tracker = TapirTracker(config)
        cameras = CameraHub(config)
        observer = Observation(config, cameras, center)
        if str(request.source_box) not in observer.racks:
            from ..workflow.errors import TaskError
            raise TaskError("recognition", "rack_geometry_missing", "Import source rack geometry before connecting devices")
        from ..hardware.ownership import DeviceLease
        lease = DeviceLease(config)
        from ..hardware.piper import PiperAdapter
        hardware = PiperAdapter(config, cancel)
        hardware.connect()
        cameras.start()
        from ..workflow.runner import TaskRunner
        runner = TaskRunner(config, hardware, cameras, observer, center, tracker)
        runner.frame_callback = on_frame
        runner.phase_callback = on_phase
        delegated = True
        return runner.run(request, record, profile, recorder=recorder)
    except Exception as error:
        if not delegated:
            recorder.failure(error, "INITIALIZE")
            recorder.close("cancelled" if isinstance(error, ExecutionCancelled) else "error")
            return recorder.path
        raise
    finally:
        try:
            for resource in [cameras, hardware]:
                if resource is None:
                    continue
                try:
                    resource.close()
                except Exception as error:
                    try:
                        recorder.cleanup_failure(error)
                    except Exception as recording_error:
                        recorder.fallback.write("cleanup_logging", recording_error,
                                                {"cleanup_error":str(error)})
        finally:
            if lease is not None:
                lease.close()


def teaching_hardware(config, backend, cancel=None):
    if backend == "simulation":
        from ..hardware.simulation import SimulatedHardware
        return SimulatedHardware(config, cancel)
    if backend == "physical":
        from ..hardware.piper import PiperAdapter
        return PiperAdapter(config, cancel)
    raise ValueError("Unknown hardware backend")
