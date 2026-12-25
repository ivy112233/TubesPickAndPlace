"""Continuous original evidence for a single insertion loading."""

from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from tube_sorting.common.source_tree import __version__
from tube_sorting.common.calibration.camera.records import BASE_FRAME, file_reference
from tube_sorting.common.vision.observation.capture import color_intrinsics
from .placement import PlacementRecorder


@contextmanager
def record_group(config, settings, devices, output, calibration, *, source_slot, target_slot, hz, origin):
    """Subscribe to the active camera and share one CAN recorder across all phases."""
    output = Path(output)
    frame = devices.camera.capture()
    intrinsics = color_intrinsics(devices.camera, frame, config["camera"])
    metadata = {
        "kind": "insertion_capture",
        "group_id": uuid4().hex,
        "session_id": settings.get("cycle", {}).get("insertion_capture_session_id", output.parent.name),
        "trial_origin": origin,
        "streams": {"arm_feedback": "telemetry.jsonl", "motor_feedback": "motors.csv",
                    "wrist_frames": "images.jsonl", "commands_and_events": "events.jsonl"},
        "flange_pose": {"frame": BASE_FRAME, "translation_unit": "metres",
                        "rotation_unit": "radians", "order": "XYZ roll pitch yaw (Rz Ry Rx)"},
        "camera_intrinsics": intrinsics,
        "calibration": file_reference(config.path(settings["handeye_path"])),
        "flange_from_color_optical": calibration["T_flange_camera"],
        "sdk_firmware": config["arm"]["firmware"],
        "controller_software_version": __version__,
    }
    with PlacementRecorder(config, devices, output, window="insertion_capture",
                           source_slot=source_slot, target_slot=target_slot, hz=hz,
                           run_settings=settings, group_metadata=metadata) as recorder:
        previous = getattr(devices, "placement_recorder", None)
        devices.placement_recorder = recorder
        try:
            yield recorder
        finally:
            devices.placement_recorder = previous
