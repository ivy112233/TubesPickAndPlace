"""Freeze a paired clear frame and restore its causal state on the vision owner."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from tube_sorting.common.workflow.types import Frame, TubeCenter
from .contour_rim import contour_ellipse

from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.calibration.camera.records import file_reference
from tube_sorting.common.workflow.errors import TaskError

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


class TrackingRecovery:
    def __init__(self, tracker, devices, control, output=None):
        self.tracker, self.devices, self.control = tracker, devices, control
        self.output = None if output is None else Path(output) / "tracking_recovery"
        self.lock = threading.Lock()
        self.latest = self.frozen = None
        self.restore_after = None
        self.low = self.reseed_request = None
        self.pitch_override = None
        self.action_diagnostics = None
        self.saved = set()
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tracking-evidence")
        self.writes = []

    def capture_low(self, frame: Frame, pitch: float) -> None:
        """Vision owner pairs the trigger before publishing a recovery request."""
        checkpoint = {"frame": replace(frame, color=frame.color.copy()),
                      "feedback": deepcopy(self.devices.tracking_pair(frame)),
                      "diagnostics": deepcopy(self.tracker.diagnostics), "pitch_px": pitch,
                      "base_pitch_px": pitch/self.tracker.scale}
        with self.lock:
            self.low = checkpoint

    def low_anchor(self) -> tuple[dict, int]:
        with self.lock:
            if self.low is None:
                raise TaskError("recognition", "ams_trigger_missing", "No paired low-count frame")
            if time.monotonic()-self.low["frame"].captured_at > self.control.options["checkpoint_max_age_s"]:
                raise TaskError("recognition", "ams_trigger_old", "Low-count trigger frame is too old")
            return deepcopy(self.low["feedback"]), self.low["frame"].number

    def request_reseed(self, number: int) -> None:
        with self.lock:
            self.reseed_request = (time.monotonic(), number)

    def _reseed(self, frame, number):
        """Use a newly captured held frame, then reset CUDA state on its owner."""
        trigger = self.low
        diagnostics = {"center_semantics": "ams_contour_reseed", "pitch_px": trigger["pitch_px"],
                       "trigger_frame": trigger["frame"].number,
                       "trigger_tracking": trigger["diagnostics"],
                       "trigger_paired_feedback": trigger["feedback"]}
        feedback = self.devices.tracking_pair(frame)
        diagnostics["paired_feedback"] = feedback
        if np.max(np.abs(np.asarray(feedback["joint_rad"])-trigger["feedback"]["joint_rad"])) > .003:
            raise TaskError("motion", "ams_pose_mismatch", "Fresh reseed frame is not at the trigger pose")
        try:
            try:
                hint = self.tracker.advance(frame)
                hint_source = "fresh_tapir_center"
            except RuntimeError:
                if self.tracker.diagnostics.get("frame_number") != frame.number:
                    raise
                # A failed constellation still exposes the current frame's queries.
                query = self.tracker.diagnostics.get("query_points", {})
                points = np.asarray(query.get("points_px"), float)
                mask = np.asarray(query.get("visible_mask"), bool)
                if (points.shape != (17, 2) or mask.shape != (17,)
                        or not np.isfinite(points).all()):
                    raise RuntimeError("No finite fresh TAPIR queries for AMS hint")
                hint = np.median(points[mask] if mask.any() else points, axis=0)
                hint_source = "fresh_visible_query_median" if mask.any() else "fresh_all_query_median"
            diagnostics.update(hint_px=np.asarray(hint), hint_source=hint_source,
                               tracking=deepcopy(self.tracker.diagnostics))
            pitch = trigger["base_pitch_px"]*self.tracker.scale
            diagnostics["pitch_px"] = pitch
            diagnostics["scale_semantics"] = "latest_valid_constellation_scale"
            found = contour_ellipse(frame.color, hint, pitch)
            diagnostics.update(found)
            center = TubeCenter(found["center_px"], max(1.01, .3*pitch),
                                frame.number, frame.captured_at, "ams_contour_reseed",
                                diagnostics=diagnostics)
            self.tracker.initialize(frame, center)
            diagnostics["tracking_before_reset"] = diagnostics["tracking"]
            diagnostics["tracking"] = deepcopy(self.tracker.diagnostics)
            checkpoint = {"frame": replace(frame, color=frame.color.copy()), "center": center,
                          "feedback": feedback, "tracker": self.tracker.checkpoint()}
            self._persist(checkpoint, f"reseed_{number:03d}")
        except Exception as error:
            diagnostics["error"] = str(error)
            self._persist_reseed_images(trigger, frame, diagnostics, number)
            self.action_diagnostics = (frame.number, diagnostics)
            raise TaskError("recognition", "ams_reseed_failed", str(error)) from error
        self._persist_reseed_images(trigger, frame, diagnostics, number)
        self.action_diagnostics = (frame.number, diagnostics)
        self.pitch_override = pitch  # initialize resets tracker.scale to 1.
        with self.lock:
            self.reseed_request = None
            self.low = None
        self.control.restored(frame, reinitialized=True)
        logger.debug(f"[tracking-reseed] AMS center={found['center_px']}; TAPIR reinitialized; confirming fresh track")

    def _persist_reseed_images(self, trigger, frame, diagnostics, number):
        if self.output is None:
            return
        self.writes.append(self.writer.submit(self._write_reseed_images,
                           trigger, replace(frame, color=frame.color.copy()), deepcopy(diagnostics), number))

    def _write_reseed_images(self, trigger, frame, diagnostics, number):
        from .rim import draw_measurement
        output = self.output / f"reseed_{number:03d}_detection"
        output.mkdir(parents=True, exist_ok=False)
        for name, image in (("trigger.png", trigger["frame"].color), ("held.png", frame.color),
                            ("overlay.png", draw_measurement(frame, diagnostics))):
            if not cv2.imwrite(str(output / name), image):
                raise OSError("Cannot save AMS recovery evidence")
        atomic_json(output / "detection.json", diagnostics)

    def remember(self, frame, center):
        """Vision owner only: pair actual feedback and clone a bounded latest state."""
        feedback = self.devices.tracking_pair(frame)
        center.diagnostics["paired_feedback"] = feedback
        with self.control.lock:
            eligible = (not self.control.recovering and not self.control.switching
                        and not self.control.pending and self.control.bad == 0
                        and self.control.occluded == 0)
        if not eligible or self.tracker.diagnostics.get("inlier_points", 0) < 6:
            return
        checkpoint = {"frame": replace(frame, color=frame.color.copy()),
                      "center": deepcopy(center), "feedback": deepcopy(feedback),
                      "tracker": self.tracker.checkpoint()}
        with self.lock:
            self.latest = checkpoint

    def freeze(self, *, captured_after=None):
        """Workflow owner only reads the paired pose; never accesses CUDA tensors."""
        with self.lock:
            checkpoint = self.latest
            if captured_after is not None and (checkpoint is None or checkpoint["frame"].captured_at < captured_after):
                raise TaskError("recognition", "tracking_checkpoint_not_ready", "Waiting for a settled clear frame")
            if checkpoint is None:
                raise TaskError("recognition", "tracking_checkpoint_missing",
                                "No valid unoccluded frame with paired actual pose was saved")
            if time.monotonic()-checkpoint["frame"].captured_at > self.control.options["checkpoint_max_age_s"]:
                raise TaskError("recognition", "tracking_checkpoint_old", "Last clear checkpoint is too old")
            self.frozen = checkpoint
            self.restore_after = None
            return deepcopy(checkpoint["feedback"]), checkpoint["frame"].number

    def request_restore(self):
        with self.lock:
            if self.frozen is None:
                raise RuntimeError("No frozen TAPIR state")
            self.restore_after = time.monotonic()

    def before_frame(self, frame):
        """Return False while switching/backtracking; inference resumes after restore."""
        for future in self.writes:
            if future.done():
                future.result()
        with self.lock:
            request = self.reseed_request
            frozen, after = self.frozen, self.restore_after
        if request is not None and frame.captured_at >= request[0]:
            self._reseed(frame, request[1])
            return False  # The seed frame is not a fresh tracking prediction.
        if frozen is not None:
            self._persist(frozen, f"anchor_{frozen['frame'].number:06d}")
        if after is not None and frame.captured_at >= after:
            self.tracker.restore(frozen["tracker"])
            with self.lock:
                self.restore_after = None
                self.frozen = None
            self.control.restored(frame)
            logger.debug(f"[tracking-jaws] restored TAPIR clear frame={frozen['frame'].number}; confirming fresh track")
        with self.control.lock:
            return not self.control.pending and not self.control.switching

    def _persist(self, checkpoint, name):
        """Copy GPU to CPU on vision; PNG/PT/fsync work stays off that thread."""
        if self.output is None or name in self.saved:
            return
        state = self.tracker.cpu_checkpoint(checkpoint["tracker"])
        self.saved.add(name)
        self.writes.append(self.writer.submit(self._write, checkpoint, state, name))

    def _write(self, checkpoint, state, name):
        output = self.output / name
        output.mkdir(parents=True, exist_ok=False)
        if not cv2.imwrite(str(output / "raw.png"), checkpoint["frame"].color):
            raise OSError("Cannot save recovery anchor image")
        from .rim import draw_measurement
        if not cv2.imwrite(str(output / "overlay.png"), draw_measurement(
                checkpoint["frame"], checkpoint["center"].diagnostics)):
            raise OSError("Cannot save recovery anchor overlay")
        self.tracker.save_checkpoint(output / "tapir_state.pt", state)
        atomic_json(output / "checkpoint.json", {
            "kind": "ams_seed_tapir_checkpoint" if checkpoint["center"].source == "ams_contour_reseed" else "clear_frame_tapir_checkpoint", "frame_number": checkpoint["frame"].number,
            "captured_at": checkpoint["frame"].captured_at,
            "camera_serial": checkpoint["frame"].serial,
            "image": file_reference(output / "raw.png"),
            "tapir_state": file_reference(output / "tapir_state.pt"),
            "center_px": checkpoint["center"].center_px,
            "diagnostics": checkpoint["center"].diagnostics,
            "paired_actual_feedback": checkpoint["feedback"],
            "state_semantics": ("Post-initialization AMS seed; requires fresh tracking confirmation"
                                if checkpoint["center"].source == "ams_contour_reseed" else
                                "Post-inference clear frame; resume on a newly captured frame after pose return")})

    def persist_latest(self):
        with self.lock:
            checkpoint = self.latest
        if checkpoint is not None:
            self._persist(checkpoint, f"last_clear_{checkpoint['frame'].number:06d}")

    def close(self):
        self.writer.shutdown(wait=True)
        for future in self.writes:
            future.result()
