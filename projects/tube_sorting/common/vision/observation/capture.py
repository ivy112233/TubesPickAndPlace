"""Save one serial-bound wrist image and its color intrinsics, without CAN."""

from datetime import datetime, timezone
from pathlib import Path

import cv2

from .inputs import normalize_camera
from tube_sorting.common.recording.storage import atomic_json


def color_intrinsics(driver, sample, settings):
    """Read intrinsics of the actual color stream associated with a sample."""
    profile = driver.pipeline.get_active_profile()
    stream = profile.get_stream(driver.rs.stream.color).as_video_stream_profile()
    intrinsics = stream.get_intrinsics()
    return normalize_camera({
        "serial": driver.serial, "width": intrinsics.width, "height": intrinsics.height,
        "fps": stream.fps(), "stream": "color", "coordinate_system": "raw_color_pixels",
        "matrix": [[intrinsics.fx, 0., intrinsics.ppx],
                   [0., intrinsics.fy, intrinsics.ppy], [0., 0., 1.]],
        "distortion_model": str(intrinsics.model).split(".")[-1],
        "distortion": list(intrinsics.coeffs),
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_frame_number": sample.source_frame_number,
        "source_timestamp_ms": sample.source_timestamp_ms,
    }, serial=settings["serial"], image_size=(settings["width"], settings["height"]))


def capture_observation(config, output):
    """Open only the wrist camera; never construct or enable a robot."""
    from tube_sorting.common.hardware.ownership import DeviceLease
    from tube_sorting.common.hardware.realsense_driver import WristCamera

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    settings = config["camera"]
    names = [
        "serial", "width", "height", "fps", "warmup_frames", "start_attempts",
        "frame_timeout_ms", "start_retry_delay_s", "auto_exposure", "exposure", "gain",
    ]
    lease = DeviceLease(config)
    driver = None
    try:
        driver = WristCamera(
            **{name: settings[name] for name in names if name in settings},
            expected_model="D435", role="wrist", with_depth=False,
        )
        driver.start()
        sample = driver.capture()
        camera = color_intrinsics(driver, sample, settings)
        if not cv2.imwrite(str(output / "wrist_original.png"), sample.color):
            raise OSError("Could not save wrist image")
        atomic_json(output / "camera_intrinsics.json", camera)
        return {"image": str(output / "wrist_original.png"),
                "camera": str(output / "camera_intrinsics.json")}
    finally:
        try:
            if driver is not None:
                driver.stop()
        finally:
            lease.close()
