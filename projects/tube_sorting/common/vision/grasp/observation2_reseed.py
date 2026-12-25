"""Hold, remeasure the identified mouth, and reset TAPIR on its visual owner."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from tube_sorting.common.calibration.camera.transforms import from_pose, inverse, pose_distance, rigid, transform_points
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.errors import TaskError
from tube_sorting.common.workflow.types import Frame, TubeCenter
from .jaw_switch import JawSwitch

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


def projected_hint(
    prior: dict, camera: dict, geometry: dict, flange_pose: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Reproject the selected slot and pitch with image-paired actual feedback."""
    slots = geometry["racks"]["1"]["slots_m"]
    points = np.asarray(list(slots.values()), float)
    points[:, 2] += geometry["racks"]["1"]["tube_mouth_height_m"]
    camera_rack = inverse(from_pose(flange_pose) @ rigid(prior["T_flange_camera"])) @ rigid(prior["T_base_rack"])
    xyz = transform_points(camera_rack, points)
    index = list(slots).index(prior["slot"])
    if xyz[index, 2] <= 0:
        raise ValueError("Selected mouth is behind the current camera")
    pixels = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3),
                               np.asarray(camera["matrix"]), np.asarray(camera["distortion"]))[0].reshape(-1, 2)
    hint = pixels[index]
    distances = np.linalg.norm(pixels - hint, axis=1)
    distances[index] = np.inf
    distances[xyz[:, 2] <= 0] = np.inf
    pitch = float(distances.min())
    if (not np.isfinite(hint).all() or not np.isfinite(pitch) or pitch < 4
            or not 0 <= hint[0] < camera["width"] or not 0 <= hint[1] < camera["height"]):
        raise ValueError("Selected mouth has no usable current image geometry")
    return hint, pitch


class ReseedOnlyControl(JawSwitch):
    """Return to the last stable actual pose, then remeasure without jaw changes."""

    suppress_pending_predictions = True

    def __init__(self, devices: Any, options: dict) -> None:
        super().__init__(devices, options)
        self.reseed_busy_started = None
        self.reseed_completed_at = None
        self.awaiting_publication = False
        self.measurement_deadline = None
        self.measured_published = False

    def published(self, frame: Frame, *, measured=False) -> None:
        """A recovered track becomes usable only after RimStream publishes it."""
        with self.lock:
            if self.measurement_deadline is not None:
                if not measured:
                    return  # A prediction cannot finish the measured-mouth handoff.
                if time.monotonic() >= self.measurement_deadline:
                    raise TaskError("recognition", "rim_measurement_timeout",
                                    "No new measured mouth before the handoff deadline")
            if self.last_valid_at is not None and frame.captured_at >= self.last_valid_at:
                self.awaiting_publication = False
                self.measured_published = measured
                if measured:
                    self.measurement_deadline = None

    def begin_reseed_frame(self, frame: Frame) -> None:
        """Bound expensive detection/reset separately while the arm is held."""
        with self.lock:
            if not self.switching or not self.recovering:
                raise RuntimeError("Mouth reset requires the held recovery handshake")
            if not -.02 <= time.monotonic() - frame.captured_at <= .25:
                raise TaskError("recognition", "tracking_stale", "Held reseed image is stale")
            self.reseed_busy_started = time.monotonic()
            self.reseed_completed_at = None
            self.stage = "detecting_mouth_and_reinitializing_tapir"
            self.events.append({"event": "held_visual_reseed_started", "frame": frame.number,
                                "monotonic_s": self.reseed_busy_started})

    def finish_reseed_frame(self, error: Exception | None) -> None:
        """Report worker completion; this does not publish a fresh measurement."""
        with self.lock:
            completed = time.monotonic()
            self.events.append({"event": "held_visual_reseed_finished", "monotonic_s": completed,
                                "elapsed_s": completed - self.reseed_busy_started,
                                "error": None if error is None else str(error)})
            self.reseed_busy_started = None
            self.reseed_completed_at = completed if error is None else None
            if error is not None:
                self.error = error

    def grace(self) -> bool:
        """Allow bounded held work; ordinary results still have a 0.25 s age gate."""
        with self.lock:
            if self.error is not None:
                raise self.error
            if (self.measurement_deadline is not None and not self.measured_published
                    and time.monotonic() >= self.measurement_deadline):
                raise TaskError("recognition", "rim_measurement_timeout",
                                "No new measured mouth before the handoff deadline")
            if not self.enabled:
                return False
            if self.awaiting_publication:
                if self.measurement_deadline is not None:
                    return True  # The arm stays held while the new rim is processed.
                return (self.last_valid_at is not None
                        and time.monotonic() - self.last_valid_at <= .25)
            if not (self.pending or self.switching or self.recovering):
                return False
            now = time.monotonic()
            if self.deadline is not None and now >= self.deadline:
                raise TaskError("recognition", "mouth_reseed_timeout", "Held mouth recovery deadline expired")
            if self.reseed_busy_started is not None:
                if now - self.reseed_busy_started >= self.options["recovery_timeout_s"]:
                    raise TaskError("recognition", "mouth_reseed_timeout", "Held mouth detection/reset deadline expired")
                return True
            # A reset is work, not a tracking heartbeat. Allow only 0.25 s to
            # acquire/process the next real frame after that work completes.
            stamps = [stamp for stamp in (self.last_frame_at, self.reseed_completed_at) if stamp is not None]
            return bool(stamps) and now - max(stamps) <= .25

    def _wait_recovered(self):
        while True:
            self.devices.arm.driver._check_cancelled()
            with self.lock:
                pending = self.pending and self.pending_kind == "ellipse"
            if pending:
                self._start_ams_reseed()
                continue
            with self.lock:
                if self.error is not None:
                    raise self.error
                if (not self.recovering and not self.awaiting_publication
                        and self.last_valid_at is not None
                        and (self.measured_published
                             or time.monotonic() - self.last_valid_at <= .25)):
                    return
            if not self.grace():
                raise TaskError("recognition", "tracking_stale", "No fresh vision during tracking recovery")
            time.sleep(.02)

    def should_capture_low(self, count: int | None, diagnostics: dict | None = None) -> bool:
        with self.lock:
            diagnostics = diagnostics or {}
            inliers = diagnostics.get("inlier_points", count)
            mask = diagnostics.get("query_points", {}).get("inlier_mask")
            if mask is not None:
                inliers = int(np.count_nonzero(mask))
            effective = min(count, inliers) if count is not None and inliers is not None else None
            return (self.enabled and self.mode == "tracking" and not self.pending and not self.switching
                    and effective is not None and effective <= self.options["reseed_visible_points"])

    def observe(self, frame: Frame, diagnostics: dict, valid: bool) -> bool:
        with self.lock:
            self.heartbeat(frame)
            count = diagnostics.get("visible_points")
            if self.should_capture_low(count, diagnostics):
                self.pending = self.recovering = True
                self.pending_kind = "ellipse"
                self.stage = "reseed_pending"
                self.deadline = time.monotonic() + self.options["return_timeout_s"] + self.options["recovery_timeout_s"]
                self.events.append({"event": "low_effective_points", "frame": frame.number,
                                    "visible_points": count, "inlier_points": diagnostics.get("inlier_points")})
            if valid and not self.pending and not self.switching and (
                    self.recover_after is None or frame.captured_at > self.recover_after):
                self.last_valid_at = frame.captured_at
                self.clear += 1
                if self.clear >= self.options["clear_frames"]:
                    if self.recovering:
                        self.awaiting_publication = True
                    self.recovering = False
                    self.deadline = None
                    self.stage = "tracking"
            else:
                self.clear = 0
            return self.pending or self.recovering or self.switching

    def _start_ams_reseed(self):
        if self.reseeds >= self.options["maximum_reseeds"]:
            raise TaskError("recognition", "mouth_reseed_budget", "Tube-center reseed budget exhausted")
        with self.lock:
            self.pending = False
            self.pending_kind = None
            self.measured_published = False
            self.switching = self.recovering = True
            self.last_recovery_kind = "ellipse"
            self.stage = "holding_for_mouth_detection"
            self.deadline = time.monotonic() + self.options["return_timeout_s"] + self.options["recovery_timeout_s"]
        self._hold_and_settle()
        actual = self.devices.snapshot() if hasattr(self.devices, "snapshot") else None
        with self.lock:
            self.width = float(getattr(actual, "gripper_m", self.width))
            self.reseeds += 1
            number = self.reseeds
            self.stage = "returning_to_stable_frame"
        anchor, anchor_frame = self.recovery.return_anchor(number)
        logger.debug(f"[tapir-reseed] return to stable frame={anchor_frame}; jaws unchanged")
        returned = self.devices.return_to_tracking_anchor(anchor, self.options)
        with self.lock:
            self.stage = "waiting_for_fresh_returned_view"
            self.events.append({"event": "held_for_mouth_reseed", "number": self.reseeds,
                                "width_m": self.width, "backtrack_executed": True,
                                "stable_frame": anchor_frame, **returned})
        self.recovery.request_reseed(self.reseeds)

    def finalize(self) -> None:
        """Drain pending approach recovery before the measured-rim handoff."""
        if threading.get_ident() != self.owner:
            raise RuntimeError("Only the workflow owner may finalize tracking")
        self.service()
        if self.recovering:
            self._wait_recovered()
        with self.lock:
            self.mode, self.stage = "final", "final"
            self.pending = self.switching = self.recovering = False
            self.deadline = None

    def resume_measurements(self, *, deadline=None) -> None:
        """Vision-owner mode change; retain recovery during servo without changing jaws."""
        with self.lock:
            self.measurement_deadline = deadline
            self.measured_published = False
            self.mode, self.stage = "tracking", "measured_rim_tracking"
            self.events.append({"event": "measurement_reseed_enabled"})


class MouthReseedRecovery:
    """Inference-owner adapter for RimStream; hardware stays on the motion owner."""

    def __init__(
        self, tracker: Any, devices: Any, control: ReseedOnlyControl, output: Path, *,
        prior: dict, camera: dict, geometry: dict, estimator: Any, evidence: Any,
    ) -> None:
        self.tracker, self.devices, self.control = tracker, devices, control
        self.prior, self.camera, self.geometry = prior, camera, geometry
        self.estimator, self.evidence = estimator, evidence
        self.lock = threading.Lock()
        self.request = self.trigger = None
        self.pitch_override = None
        self.action_diagnostics = None
        self.latest = None
        self.last_rim = None
        self.stable = self.frozen = None
        self.output = Path(output) / "tracking_reseed"

    def capture_low(self, frame: Frame, pitch: float) -> None:
        self.trigger = {"frame_number": frame.number, "captured_at": frame.captured_at,
                        "tracking": deepcopy(self.tracker.diagnostics)}
        with self.lock:
            if self.stable is None:
                raise TaskError("recognition", "stable_tracking_frame_missing",
                                "No stable paired frame is available for recovery")
            age = frame.captured_at - self.stable["frame"].captured_at
            if not 0 <= age <= self.control.options["checkpoint_max_age_s"]:
                raise TaskError("recognition", "stable_tracking_frame_old", "Last stable tracking frame is too old")
            self.frozen = deepcopy(self.stable)

    def return_anchor(self, number: int) -> tuple[dict, int]:
        """Motion owner obtains a frozen actual-pose checkpoint, not a commanded pose."""
        with self.lock:
            if self.frozen is None:
                raise TaskError("recognition", "stable_tracking_frame_missing", "No frozen stable tracking frame")
            stable = deepcopy(self.frozen)
        image = self.evidence.save(stable["frame"], stable["diagnostics"], f"stable_anchor_{number:03d}")
        atomic_json(self.output / f"anchor_{number:03d}.json", {
            "frame_number": stable["frame"].number, "captured_at": stable["frame"].captured_at,
            "paired_actual_feedback": stable["feedback"], "inlier_points_px": stable["inlier_points_px"],
            "hint_px": stable["hint_px"], "pitch_px": stable["pitch_px"],
            "tracking": stable["diagnostics"]["tracking"], "image": image})
        return stable["feedback"], stable["frame"].number

    def request_reseed(self, number: int) -> None:
        with self.lock:
            self.request = (time.monotonic(), number)

    def before_frame(self, frame: Frame) -> bool:
        with self.lock:
            request = self.request
        if request is not None and frame.captured_at > request[0]:
            self.control.begin_reseed_frame(frame)
            error = None
            try:
                self._reseed(frame, request[1])
            except Exception as caught:
                error = caught
                raise
            finally:
                self.control.finish_reseed_frame(error)
            return False  # A reset frame can never count as fresh confirmation.
        with self.control.lock:
            return not self.control.pending and not self.control.switching

    def _reseed(self, frame, number):
        paired = self.devices.tracking_pair(frame)
        actual = self.devices.snapshot()
        measured = from_pose(paired["tcp_pose"])
        shift, angle = pose_distance(measured, from_pose(actual.tcp_pose))
        if shift > .0005 or angle > .005:
            raise TaskError("recognition", "reseed_not_stationary", "Arm moved during held mouth reseed")
        with self.lock:
            stable = self.frozen
        if stable is None:
            raise TaskError("recognition", "stable_tracking_frame_missing", "No stable frame for mouth fitting")
        stable_pose = from_pose(stable["feedback"]["tcp_pose"])
        shift, angle = pose_distance(stable_pose, measured)
        if (shift > .0015 or angle > .02
                or np.max(np.abs(np.asarray(paired["joint_rad"]) - stable["feedback"]["joint_rad"])) > .003):
            raise TaskError("recognition", "stable_return_pose_mismatch",
                            "Fresh image was not captured at the stable tracking pose")
        hint, pitch = stable["hint_px"].copy(), stable["pitch_px"]
        # The same bounded pale-rim RANSAC detector feeds the later XY servo.
        center = self.estimator.estimate(frame, hint, pitch)
        self._remember_rim(frame, center, pitch, paired)
        self.evidence.save(frame, center.diagnostics, f"reseed_{number:03d}")
        self.tracker.initialize(frame, center)  # This function runs on the CUDA owner.
        self.pitch_override = pitch
        self.action_diagnostics = (frame.number, center.diagnostics)
        atomic_json(self.output / f"reseed_{number:03d}.json", {
            "trigger": self.trigger, "frame_number": frame.number,
            "captured_at": frame.captured_at, "paired_actual_feedback": paired,
            "hint_px": hint, "measured_center_px": center.center_px,
            "hint_source": "returned_stable_tracking_inlier_median",
            "stable_frame_number": stable["frame"].number,
            "stable_inlier_points_px": stable["inlier_points_px"],
            "source": center.source, "pitch_px": pitch, "jaw_changed": False,
            "fresh_confirmation_required": self.control.options["clear_frames"]})
        with self.lock:
            self.request = None
        self.control.restored(frame, reinitialized=True)
        logger.debug(f"[tapir-reseed] measured mouth={center.center_px.tolist()}; reset #{number}")

    def remember(self, frame: Frame, center: TubeCenter) -> None:
        self.latest = True  # Startup handshake only; no old causal state is reused.
        if center.source == "pale_rim_ransac":
            self._remember_rim(frame, center, center.diagnostics["pitch_px"], self.devices.tracking_pair(frame))
        with self.control.lock:
            stable = (self.control.enabled and self.control.clear >= self.control.options["clear_frames"]
                      and not self.control.pending and not self.control.switching and not self.control.recovering)
        if stable:
            tracking = center.diagnostics.get("tracking", {})
            query = tracking.get("query_points", {})
            points = np.asarray(query.get("points_px", []), float)
            inliers = np.asarray(query.get("inlier_mask", []), bool)
            visible = np.asarray(query.get("visible_mask", []), bool)
            if (points.ndim != 2 or points.shape[1:] != (2,) or inliers.shape != (len(points),)
                    or visible.shape != inliers.shape or not np.isfinite(points).all()):
                return  # No geometric/commanded-pose replacement for a missing real checkpoint.
            mask = inliers & visible
            if mask.sum() <= self.control.options["reseed_visible_points"]:
                return
            selected = points[mask].copy()
            pitch = float(center.diagnostics["pitch_px"])
            if not np.isfinite(pitch) or pitch < 4:
                return
            checkpoint = {"frame": replace(frame, color=frame.color.copy()),
                          "feedback": deepcopy(self.devices.tracking_pair(frame)),
                          "diagnostics": deepcopy(center.diagnostics), "inlier_points_px": selected,
                          "hint_px": np.median(selected, axis=0), "pitch_px": pitch}
            with self.lock:
                self.stable = checkpoint
    def _remember_rim(self, frame, center, pitch, paired):
        self.last_rim = {"center_px": center.center_px.copy(), "pitch_px": float(pitch),
                         "captured_at": frame.captured_at, "pose": np.asarray(paired["tcp_pose"]).copy()}

    def measurement_prior(self, frame: Frame, hint, pitch: float) -> tuple[np.ndarray, float, str]:
        """Use the previous center only as a search hint, never a new measurement."""
        if self.last_rim is None:
            return np.asarray(hint), pitch, "tapir_acquisition"
        return (self.last_rim["center_px"].copy(), self.last_rim["pitch_px"],
                "previous_measured_rim")

    def begin_measurements(self) -> None:
        """Vision owner starts coarse-pose acquisition without an approach-stage rim."""
        self.last_rim = None

    def persist_latest(self) -> None:
        pass

    def close(self) -> None:
        pass
