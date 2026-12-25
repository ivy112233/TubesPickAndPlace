"""Camera-only survey. No arm SDK, CAN socket, enable or motion."""
from __future__ import annotations


from tube_sorting.common.hardware.realsense_driver import WristCamera
from tube_sorting.common.vision.observation.capture import color_intrinsics

from .policy import require
from .vision import SERIAL, check_camera


def camera(config, side: bool) -> WristCamera:
    options = config["side_camera" if side else "camera"]
    require(options["serial"] == SERIAL[int(side)], "Incorrect camera serial")
    keys = ("serial", "width", "height", "fps", "warmup_frames", "start_attempts", "frame_timeout_ms",
            "start_retry_delay_s", "auto_exposure", "exposure", "gain")
    return WristCamera(**{k: options[k] for k in keys if k in options},
                       with_depth=False, expected_model="D415" if side else "D435",
                       role="side" if side else "wrist", strict_manual_settings=not side)


def intrinsics(config, driver, sample, side: bool) -> dict:
    result = color_intrinsics(driver, sample, config["side_camera" if side else "camera"])
    require(result["fps"] == 30, "Expected 30 fps")
    return check_camera(result, side)
