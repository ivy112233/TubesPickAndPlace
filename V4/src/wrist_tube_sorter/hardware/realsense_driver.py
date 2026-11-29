"""Serial-bound D435 color and aligned-depth acquisition."""

from __future__ import annotations

import time

import numpy as np

from ..workflow.types import CameraSample as WristFrame
from ..workflow.errors import TaskError


class CameraSettingsError(TaskError):
    """An experimental exposure must never silently clamp or enable motion."""

    def __init__(self, code, message, **details):
        super().__init__("hardware", code, message, **details)


def apply_manual_color_settings(sensor, rs, exposure, gain, notify):
    """Validate native RGB controls and report actual values before arm startup."""
    info = {"requested": {"auto_exposure": False, "exposure": exposure, "gain": gain},
            "ranges": {}, "readback": {}, "exposure_control_unit": "100 microseconds",
            "status": "checking"}
    for name, value in (("exposure", exposure), ("gain", gain)):
        option = getattr(rs.option, name)
        if not sensor.supports(option):
            info.update(status="unsupported", unsupported_option=name)
            notify(info)
            raise CameraSettingsError("camera_setting_unsupported", f"RGB {name} unsupported", **info)
        bounds = sensor.get_option_range(option)
        info["ranges"][name] = {key: float(getattr(bounds, key)) for key in ("min", "max", "step", "default")}
        on_step = bounds.step <= 0 or np.isclose(
            (value - bounds.min) / bounds.step, round((value - bounds.min) / bounds.step),
            rtol=0, atol=1e-6)
        if not np.isfinite(value) or not bounds.min <= value <= bounds.max or not on_step:
            info.update(status="unsupported", unsupported_option=name)
            notify(info)
            raise CameraSettingsError("camera_setting_unsupported", f"RGB {name}={value} outside supported range/step", **info)
    if not sensor.supports(rs.option.enable_auto_exposure):
        info.update(status="unsupported", unsupported_option="enable_auto_exposure")
        notify(info)
        raise CameraSettingsError("camera_setting_unsupported", "Cannot disable RGB auto exposure", **info)
    sensor.set_option(rs.option.enable_auto_exposure, 0.)
    sensor.set_option(rs.option.exposure, float(exposure))
    sensor.set_option(rs.option.gain, float(gain))
    for name in ("enable_auto_exposure", "exposure", "gain", "white_balance", "enable_auto_white_balance"):
        option = getattr(rs.option, name, None)
        if option is not None and sensor.supports(option):
            info["readback"][name] = float(sensor.get_option(option))
    values = info["readback"]
    matched = (values.get("enable_auto_exposure") == 0.
               and np.isclose(values.get("exposure", np.nan), exposure, rtol=0, atol=1e-6)
               and np.isclose(values.get("gain", np.nan), gain, rtol=0, atol=1e-6))
    info["status"] = "verified" if matched else "readback_mismatch"
    info["readback_exposure_ms"] = values.get("exposure", 0.) * .1
    notify(info)
    if not matched:
        raise CameraSettingsError("camera_setting_readback_mismatch", "RGB controls did not match requested manual settings", **info)
    return info


class WristCamera:
    """Own exactly one configured D435 and return aligned BGR/depth frames."""

    def __init__(
        self,
        serial: str,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        warmup_frames: int = 20,
        rs_module=None,
        frame_callback=None,
        expected_model: str = "D435",
        role: str = "wrist camera",
        with_depth: bool = True,
        auto_exposure: bool | None = None,
        exposure: float | None = None,
        gain: float | None = None,
        start_attempts: int = 3,
        frame_timeout_ms: int = 2000,
        start_retry_delay_s: float = 0.15,
        sample_callback=None,
        settings_callback=None,
        strict_manual_settings: bool = False,
    ) -> None:
        if rs_module is None:
            try:
                import pyrealsense2 as rs_module
            except ImportError as error:
                raise RuntimeError("pyrealsense2 is required") from error
        self.rs = rs_module
        self.serial = str(serial)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.warmup_frames = int(warmup_frames)
        self.pipeline = None
        self.align = None
        self.depth_scale = None
        self.frame_callback = frame_callback
        self.sample_callback = sample_callback
        self.settings_callback = settings_callback or (lambda info: None)
        self.strict_manual_settings = strict_manual_settings
        self.expected_model = str(expected_model).upper()
        self.role = str(role)
        self.with_depth = bool(with_depth)
        self.auto_exposure = auto_exposure
        self.exposure = exposure
        self.gain = gain
        self.start_attempts = int(start_attempts)
        self.frame_timeout_ms = int(frame_timeout_ms)
        self.start_retry_delay_s = float(start_retry_delay_s)
        if self.start_attempts < 1:
            raise ValueError("camera start_attempts must be positive")
        if self.frame_timeout_ms < 100:
            raise ValueError("camera frame_timeout_ms must be at least 100 ms")
        if self.start_retry_delay_s < 0.0:
            raise ValueError("camera start_retry_delay_s cannot be negative")
        self._last_color_frame_number: int | None = None

    def start(self) -> None:
        """Discover the configured D435 and start color plus depth streams."""
        if self.pipeline is not None:
            # Placement uses the side camera after the initial preflight.  A
            # second start must be an idempotent check, not a second RealSense
            # pipeline competing for the same USB device.
            return
        context = self.rs.context()
        matches = []
        for device in context.query_devices():
            serial = str(device.get_info(self.rs.camera_info.serial_number))
            name = str(device.get_info(self.rs.camera_info.name))
            if serial == self.serial:
                matches.append((device, name))
        if len(matches) != 1:
            raise RuntimeError(
                f"configured {self.role} {self.serial} was not found exactly once"
            )
        device, name = matches[0]
        if self.expected_model not in name.upper():
            raise RuntimeError(
                f"configured {self.role} is not a {self.expected_model}: {name}"
            )
        last_error = None
        for attempt in range(1, self.start_attempts + 1):
            pipeline = self.rs.pipeline()
            config = self.rs.config()
            config.enable_device(self.serial)
            config.enable_stream(
                self.rs.stream.color,
                self.width,
                self.height,
                self.rs.format.bgr8,
                self.fps,
            )
            if self.with_depth:
                config.enable_stream(
                    self.rs.stream.depth,
                    self.width,
                    self.height,
                    self.rs.format.z16,
                    self.fps,
                )
            try:
                profile = pipeline.start(config)
                self.pipeline = pipeline
                self._last_color_frame_number = None
                self.align = (
                    self.rs.align(self.rs.stream.color)
                    if self.with_depth
                    else None
                )
                self.depth_scale = (
                    float(
                        profile.get_device()
                        .first_depth_sensor()
                        .get_depth_scale()
                    )
                    if self.with_depth
                    else None
                )
                if any(
                    value is not None
                    for value in (self.auto_exposure, self.exposure, self.gain)
                ):
                    color_sensor = profile.get_device().first_color_sensor()
                    if self.strict_manual_settings:
                        try:
                            firmware = device.get_info(self.rs.camera_info.firmware_version)
                        except (RuntimeError, AttributeError):
                            firmware = None
                        self.settings_callback({"status": "device_identified", "serial": self.serial,
                                                "model": name, "firmware": firmware, "width": self.width,
                                                "height": self.height, "fps": self.fps})
                        if self.auto_exposure is not False or self.exposure is None or self.gain is None:
                            raise CameraSettingsError("camera_manual_settings_required", "Experiment requires manual exposure and gain")
                        apply_manual_color_settings(color_sensor, self.rs, self.exposure,
                                                    self.gain, self.settings_callback)
                    elif self.auto_exposure is not None:
                        color_sensor.set_option(
                            self.rs.option.enable_auto_exposure,
                            1.0 if self.auto_exposure else 0.0,
                        )
                    if self.exposure is not None and not self.strict_manual_settings:
                        color_sensor.set_option(
                            self.rs.option.exposure, float(self.exposure)
                        )
                    if self.gain is not None and not self.strict_manual_settings:
                        color_sensor.set_option(
                            self.rs.option.gain, float(self.gain)
                        )
                for _ in range(self.warmup_frames):
                    self._wait_frames(self.frame_timeout_ms)
                if self.strict_manual_settings:
                    # Read again after warmup, without resetting the controls.
                    actual = {name: float(color_sensor.get_option(getattr(self.rs.option, name)))
                              for name in ("enable_auto_exposure", "exposure", "gain")}
                    self.settings_callback({"status": "after_warmup", "readback": actual})
                    if (actual["enable_auto_exposure"] != 0.
                            or not np.isclose(actual["exposure"], self.exposure, rtol=0, atol=1e-6)
                            or not np.isclose(actual["gain"], self.gain, rtol=0, atol=1e-6)):
                        raise CameraSettingsError("camera_setting_readback_mismatch", "RGB settings changed during warmup", readback=actual)
                return
            except Exception as error:
                last_error = error
                try:
                    pipeline.stop()
                except Exception:
                    pass
                self.pipeline = None
                self.align = None
                self.depth_scale = None
                self._last_color_frame_number = None
                if isinstance(error, CameraSettingsError):
                    raise
                if attempt < self.start_attempts:
                    time.sleep(self.start_retry_delay_s)
        raise RuntimeError(
            f"{self.expected_model} {self.serial} did not produce frames "
            f"after {self.start_attempts} start attempts; "
            "close realsense-viewer, check the USB link, and retry"
        ) from last_error

    def _wait_frames(self, timeout_ms: int = 2000):
        if self.pipeline is None:
            raise RuntimeError(f"{self.expected_model} is not started")
        frames = self.pipeline.wait_for_frames(timeout_ms)
        return self.align.process(frames) if self.align is not None else frames

    def capture(self) -> WristFrame:
        """Capture one aligned color/depth pair on the local monotonic clock."""
        deadline = time.monotonic() + 2.0
        while True:
            if self.pipeline is None:
                raise RuntimeError(f"{self.expected_model} is not started")
            raw_frames = self.pipeline.wait_for_frames(self.frame_timeout_ms)
            captured_at = time.monotonic()
            raw_color_frame = raw_frames.get_color_frame()
            if not raw_color_frame:
                raise RuntimeError(
                    f"{self.expected_model} requested color frame is incomplete"
                )
            # Alignment may produce a synthetic color-frame wrapper whose
            # frame number is fixed (commonly zero or the first aligned
            # number).  Freshness must therefore be checked on the original
            # hardware color frame before align.process().
            frames = (
                self.align.process(raw_frames)
                if self.align is not None
                else raw_frames
            )
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame() if self.with_depth else None
            if not color_frame or (
                self.with_depth and (not depth_frame or self.depth_scale is None)
            ):
                raise RuntimeError(
                    f"{self.expected_model} requested frame is incomplete"
                )
            try:
                frame_number = int(raw_color_frame.get_frame_number())
            except (AttributeError, TypeError, ValueError):
                frame_number = None
            if (
                frame_number is None
                or frame_number != self._last_color_frame_number
            ):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"{self.expected_model} color stream is stalled at "
                    f"frame {frame_number}; reconnect the camera and restart"
                )
        self._last_color_frame_number = frame_number
        try:
            source_timestamp_ms = float(raw_color_frame.get_timestamp())
        except (AttributeError, TypeError, ValueError):
            source_timestamp_ms = None
        color = np.asanyarray(color_frame.get_data()).copy()
        depth_raw = (
            np.asanyarray(depth_frame.get_data()).copy()
            if self.with_depth
            else np.zeros((self.height, self.width), dtype=np.uint16)
        )
        expected_color = (self.height, self.width, 3)
        expected_depth = (self.height, self.width)
        if color.shape != expected_color or depth_raw.shape != expected_depth:
            raise RuntimeError(
                f"unexpected D435 shapes: color={color.shape}, depth={depth_raw.shape}"
            )
        frame = WristFrame(
            color=color,
            depth_m=(
                depth_raw.astype(np.float32) * float(self.depth_scale)
                if self.with_depth
                else np.zeros((self.height, self.width), dtype=np.float32)
            ),
            timestamp=captured_at,
            source_frame_number=frame_number,
            source_timestamp_ms=source_timestamp_ms,
            metadata=self._frame_metadata(raw_color_frame) if self.sample_callback is not None else {},
        )
        if self.sample_callback is not None:
            self.sample_callback(frame)
        if self.frame_callback is not None:
            self.frame_callback(frame.color)
        return frame

    def _frame_metadata(self, raw_frame):
        """Keep SDK metadata raw; host timestamp is receipt time, not exposure time."""
        values = {}
        enum = getattr(self.rs, "frame_metadata_value", None)
        for name in ("actual_exposure", "gain_level", "auto_exposure", "actual_fps", "frame_counter"):
            field = getattr(enum, name, None)
            try:
                values[name] = (raw_frame.get_frame_metadata(field)
                                if field is not None and raw_frame.supports_frame_metadata(field) else None)
            except (RuntimeError, AttributeError):
                values[name] = None
        try:
            values["timestamp_domain"] = str(raw_frame.get_frame_timestamp_domain())
        except (RuntimeError, AttributeError):
            values["timestamp_domain"] = None
        return values

    def capture_sequence(self, count: int) -> list[WristFrame]:
        """Capture a positive number of consecutive aligned frames."""
        if count < 1:
            raise ValueError("capture count must be positive")
        return [self.capture() for _ in range(count)]

    def capture_after(self, timestamp_s: float) -> WristFrame:
        """Drop pending and in-flight images before a post-settle observation.

        Direct CLI acquisition pauses during motion. Its host read timestamp
        alone cannot distinguish an old SDK-buffered image from a new image.
        Drain the pending set and discard the next in-flight frame before
        measuring one newly acquired frame. GUI leases use their live owner's
        monotonic frame timestamp instead.
        """
        if not np.isfinite(timestamp_s) or timestamp_s > time.monotonic():
            raise ValueError("camera boundary must be a finite past timestamp")
        if self.pipeline is None:
            raise RuntimeError(f"{self.expected_model} is not started")
        self.pipeline.poll_for_frames()
        discarded = self.pipeline.wait_for_frames(self.frame_timeout_ms)
        color = discarded.get_color_frame()
        if not color:
            raise RuntimeError(f"{self.expected_model} discarded frame is incomplete")
        try:
            self._last_color_frame_number = int(color.get_frame_number())
        except (AttributeError, TypeError, ValueError):
            self._last_color_frame_number = None
        frame = self.capture()
        if not np.isfinite(frame.timestamp) or frame.timestamp <= timestamp_s:
            raise RuntimeError(f"{self.expected_model} frame predates the stationary wait")
        return frame

    def stop(self) -> None:
        """Release the D435 pipeline."""
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            finally:
                self.pipeline = None
                self.align = None
                self.depth_scale = None
                self._last_color_frame_number = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        del exc_type, exc_value, traceback
        self.stop()
