"""Edge-triggered jaw switching; only the workflow owner sends robot commands."""

import threading
import time

import numpy as np

from tube_sorting.common.workflow.errors import TaskError

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


DEFAULTS = {"occlusion_threshold": .5, "occluded_points": 1,
            "confirm_frames": 2, "clear_frames": 3,
            "recovery_timeout_s": 6., "maximum_switches": 12,
            "final_width_m": .040, "checkpoint_max_age_s": 2.,
            "return_speed_percent": 20, "return_timeout_s": 15.,
            "return_maximum_travel_rad": .6,
            "reseed_visible_points": 15, "maximum_reseeds": 6}


def validate_switch_options(options):
    if set(options) != set(DEFAULTS):
        raise ValueError("Unknown/missing tracking jaw switch setting")
    if not 0 < options["occlusion_threshold"] < 1:
        raise ValueError("Invalid jaw occlusion threshold")
    for key in ("occluded_points", "confirm_frames", "clear_frames", "maximum_switches", "reseed_visible_points", "maximum_reseeds"):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f"Invalid tracking jaw switch {key}")
    if not 1 <= options["reseed_visible_points"] < 17:
        raise ValueError("Reseed threshold must be in [1, 16]")
    if not np.isfinite(options["recovery_timeout_s"]) or options["recovery_timeout_s"] <= 0:
        raise ValueError("Invalid jaw switch recovery timeout")
    if not np.isfinite(options["final_width_m"]) or not 0 < options["final_width_m"] <= .07:
        raise ValueError("Final jaw width must be in (0, 70] mm")
    for key in ("checkpoint_max_age_s", "return_timeout_s", "return_maximum_travel_rad"):
        if not np.isfinite(options[key]) or options[key] <= 0:
            raise ValueError(f"Invalid tracking recovery {key}")
    if type(options["return_speed_percent"]) is not int or not 1 <= options["return_speed_percent"] <= 100:
        raise ValueError("Invalid return speed percent")


class JawSwitch:
    def __init__(self, devices, options):
        validate_switch_options(options)
        self.devices, self.options = devices, dict(options)
        self.owner = threading.get_ident()
        self.lock = threading.RLock()
        self.enabled = False
        self.mode = "tracking"
        self.gear, self.width = 1, 0.
        self.pending = self.switching = self.recovering = False
        self.bad = self.clear = self.switches = 0
        self.deadline = None
        self.last_frame_at = None
        self.last_valid_at = None
        self.recover_after = None
        self.frame_number = None
        self.occluded = 0
        self.servicing = False
        self.error = None
        self.events = []
        self.recovery = None
        self.stage = "tracking"
        self.pending_kind = None
        self.reseeds = 0
        self.last_recovery_kind = None

    def heartbeat(self, frame):
        with self.lock:
            self.last_frame_at, self.frame_number = frame.captured_at, frame.number

    def restored(self, frame, *, reinitialized=False):
        with self.lock:
            self.switching = False
            self.clear = self.bad = 0
            self.last_valid_at = None
            self.recover_after = frame.captured_at
            self.deadline = time.monotonic()+self.options["recovery_timeout_s"]
            self.stage = "confirming"
            self.events.append({"event": "tapir_reinitialized" if reinitialized else "tapir_restored", "frame": frame.number,
                                "captured_at": frame.captured_at})

    def enable(self):
        with self.lock:
            self.enabled = True

    def should_capture_low(self, count, diagnostics=None):
        """Give current-frame occlusion priority; AMS can follow jaw recovery."""
        with self.lock:
            occluded = self.occluded
            if diagnostics is not None:
                probabilities = diagnostics.get("query_points", {}).get("occlusion_probability")
                if probabilities is None:
                    return False
                values = np.asarray(probabilities, float)
                if values.ndim != 1 or not np.isfinite(values).all():
                    return False
                occluded = int(np.count_nonzero(values >= self.options["occlusion_threshold"]))
            obscured = occluded >= self.options["occluded_points"]
            eligible = (self.mode == "tracking" and not self.recovering and not obscured
                        or self.recovering and self.stage == "confirming"
                        and self.last_recovery_kind != "ellipse")
            return (self.enabled and eligible and not self.pending and not self.switching
                    and count is not None and count <= self.options["reseed_visible_points"])

    def observe(self, frame, diagnostics, valid):
        """Called by vision only; no CAN commands and no CUDA model reset."""
        with self.lock:
            self.last_frame_at, self.frame_number = frame.captured_at, frame.number
            if valid:
                self.last_valid_at = frame.captured_at
            probabilities = diagnostics.get("query_points", {}).get("occlusion_probability")
            if not self.enabled:
                return False
            if probabilities is None:
                return False
            values = np.asarray(probabilities, float)
            if values.ndim != 1 or not np.isfinite(values).all():
                return False
            self.occluded = int(np.count_nonzero(values >= self.options["occlusion_threshold"]))
            obscured = self.occluded >= self.options["occluded_points"]
            count = diagnostics.get("visible_points")
            low = count is not None and count <= self.options["reseed_visible_points"]
            if self.recovering and self.last_recovery_kind == "ellipse" and low:
                valid = False
                self.last_valid_at = None
            if self.should_capture_low(count):
                self.pending = self.recovering = True
                self.pending_kind = "ellipse"
                self.stage = "reseed_pending"
                self.deadline = time.monotonic()+self.options["return_timeout_s"]+self.options["recovery_timeout_s"]+8.
                self.events.append({"event": "low_visible_points", "frame": frame.number,
                                    "visible_points": count})
            if obscured or not valid:
                self.clear = 0
                if obscured and not self.recovering:
                    self.bad += 1
                    if self.deadline is None:
                        self.deadline = time.monotonic() + self.options["recovery_timeout_s"]
                    if self.bad >= self.options["confirm_frames"] and self.mode == "tracking":
                        self.pending = self.recovering = True
                        self.pending_kind = "occlusion"
                        self.events.append({"event": "occlusion", "frame": frame.number,
                                            "occluded_points": self.occluded, "from_gear": self.gear})
            else:
                self.bad = 0
                if not self.recovering and not self.pending and not self.switching:
                    self.deadline = None  # A single unconfirmed occlusion ended.
                if (not self.pending and not self.switching
                        and (self.recover_after is None or frame.captured_at >= self.recover_after)):
                    self.clear += 1
                    if self.clear >= self.options["clear_frames"]:
                        self.recovering = False
                        self.deadline = None
                        self.stage = "tracking" if self.mode == "tracking" else "final"
            return bool((obscured and self.bad > 0) or self.recovering or self.pending or self.switching)

    def state(self):
        with self.lock:
            return {"gear": self.gear, "width_m": self.width, "mode": self.mode,
                    "pending": self.pending, "recovering": self.recovering,
                    "occluded_points": self.occluded, "switches": self.switches,
                    "frame_number": self.frame_number, "stage": self.stage,
                    "pending_kind": self.pending_kind, "reseeds": self.reseeds}

    def grace(self):
        """Permit only bounded, freshly processed occlusion frames during recovery."""
        with self.lock:
            if self.error is not None:
                raise self.error
            active = self.enabled and (self.pending or self.switching or self.recovering or self.bad > 0)
            if not active:
                return False
            if self.deadline is not None and time.monotonic() >= self.deadline:
                raise TaskError("recognition", "jaw_occlusion_not_recovered", "Tracking did not recover within its confirmation budget")
            return self.last_frame_at is not None and time.monotonic()-self.last_frame_at <= .25

    def _hold_and_settle(self):
        hold = self.devices.hold()
        if not hold.get("requested"):
            raise TaskError("motion", "jaw_switch_hold_failed", "Cannot hold before changing jaw gear", hold=hold)
        self.devices.arm.driver.wait_for_tcp_still(timeout_s=2., stable_duration_s=.3)

    def _move_width(self, width):
        pose = self.devices.snapshot().tcp_pose.copy()
        self.devices.arm.move_gripper(width, self.devices.settings["gripper_force_n"],
                                      tolerance_m=self.devices.settings["gripper_tolerance_m"], timeout_s=3.)
        self.devices.verify_pose(pose, width)
        with self.lock:
            self.width = width
            self.clear = 0
            # Recovery confirmations must be captured after width is verified.
            self.last_valid_at = None
            self.recover_after = time.monotonic()

    def _start_ams_reseed(self):
        """Motion owner holds/returns; vision performs detection after request."""
        with self.lock:
            if self.reseeds >= self.options["maximum_reseeds"]:
                raise TaskError("recognition", "ams_reseed_budget", "AMS reseed budget exhausted")
            self.pending = False
            self.pending_kind = None
            self.switching = self.recovering = True
            self.last_recovery_kind = "ellipse"
            self.deadline = (time.monotonic()+self.options["return_timeout_s"]
                             +self.options["recovery_timeout_s"]+8.)
            self.stage = "reseed_holding"
        anchor, anchor_frame = self.recovery.low_anchor()
        self._hold_and_settle()
        logger.debug(f"[tracking-reseed] low visible points; hold/return to trigger frame={anchor_frame}; jaws unchanged")
        returned = self.devices.return_to_tracking_anchor(anchor, self.options)
        with self.lock:
            self.reseeds += 1
            self.stage = "ams_detection"
            self.events.append({"event": "held_for_ams_reseed", "trigger_frame": anchor_frame,
                                "monotonic_s": time.monotonic(), **returned})
        self.recovery.request_reseed(self.reseeds)

    def _wait_recovered(self):
        while True:
            self.devices.arm.driver._check_cancelled()
            with self.lock:
                reseed = self.pending and self.pending_kind == "ellipse"
            if reseed:
                self._start_ams_reseed()
                continue
            with self.lock:
                if self.error is not None:
                    raise self.error
                if not self.recovering and self.last_valid_at is not None and time.monotonic()-self.last_valid_at <= .25:
                    return
                if self.deadline is not None and time.monotonic() >= self.deadline:
                    raise TaskError("recognition", "jaw_occlusion_not_recovered", "No fresh reliable track after recovery")
                if self.last_frame_at is None or time.monotonic()-self.last_frame_at > .25:
                    raise TaskError("recognition", "tracking_stale", "No fresh vision during tracking recovery")
            time.sleep(.02)

    def service(self, resume=None):
        """Recover at paired actual joints; only this owner sends arm commands."""
        if threading.get_ident() != self.owner or self.servicing:
            return
        with self.lock:
            if not self.pending or self.mode != "tracking":
                return
            kind = self.pending_kind or "occlusion"
            if kind == "ellipse":
                if self.reseeds >= self.options["maximum_reseeds"]:
                    raise TaskError("recognition", "ams_reseed_budget", "AMS reseed budget exhausted")
            elif self.switches >= self.options["maximum_switches"]:
                raise TaskError("recognition", "jaw_switch_budget", "Jaw switch budget exhausted")
            self.pending, self.switching = False, True
            self.pending_kind = None
            self.last_recovery_kind = kind
            next_gear = 2 if self.gear == 1 else 1
            width = .040 if next_gear == 2 else 0.
            self.deadline = (time.monotonic()+self.options["return_timeout_s"]
                             +self.options["recovery_timeout_s"]+8.)
            self.stage = "switching"
        self.servicing = True
        try:
            if self.recovery is None:
                raise TaskError("recognition", "tracking_checkpoint_missing", "Tracking recovery was not attached")
            if kind == "ellipse":
                self._start_ams_reseed()
                self._wait_recovered()
                if resume is not None:
                    self.devices.arm.driver._check_cancelled()
                    resume()
                logger.debug("[tracking-reseed] fresh track confirmed; "
                      + ("resume original target" if resume is not None else "motion remains held"))
                return True
            anchor, anchor_frame = self.recovery.freeze()
            self._hold_and_settle()
            logger.debug(f"[tracking-jaws] occluded: gear {self.gear} -> {next_gear}, width={width*1000:.0f}mm")
            self._move_width(width)
            with self.lock:
                self.gear = next_gear
                self.switches += 1
                self.events.append({"event": "switch", "gear": self.gear, "width_m": width,
                                    "frame": self.frame_number, "anchor_frame": anchor_frame,
                                    "monotonic_s": time.monotonic()})
                self.stage = "returning"
            returned = self.devices.return_to_tracking_anchor(anchor, self.options)
            with self.lock:
                self.events.append({"event": "returned_to_clear_frame", "anchor_frame": anchor_frame,
                                    "monotonic_s": time.monotonic(), **returned})
                self.stage = "restoring"
            self.recovery.request_restore()
            self._wait_recovered()
            if resume is not None:
                self.devices.arm.driver._check_cancelled()
                resume()
                logger.debug("[tracking-jaws] clear track confirmed; resume original target")
            return True
        except Exception as error:
            with self.lock:
                self.error = error
            raise
        finally:
            self.servicing = False

    def finalize(self):
        """At the coarse pose, the requested final width overrides toggle gears."""
        if threading.get_ident() != self.owner:
            raise RuntimeError("Final jaw width must be set by the workflow owner")
        self.servicing = True
        try:
            with self.lock:
                self.mode = "final"
                self.last_recovery_kind = "final"
                self.pending = False
                self.bad = 0
                self.switching = self.recovering = False
                self.deadline = time.monotonic()+self.options["recovery_timeout_s"]
            self._hold_and_settle()
            if self.recovery is None:
                raise TaskError("recognition", "tracking_checkpoint_missing", "Tracking recovery was not attached")
            # Acquire a clear anchor at this held coarse pose, not an earlier moving pose.
            after = time.monotonic()
            while True:
                self.devices.arm.driver._check_cancelled()
                try:
                    self.recovery.freeze(captured_after=after)
                    break
                except TaskError as error:
                    if error.code != "tracking_checkpoint_not_ready" or time.monotonic() >= self.deadline:
                        raise
                    time.sleep(.02)
            with self.lock:
                self.switching = self.recovering = True
                self.stage = "final_width"
            self._move_width(self.options["final_width_m"])
            with self.lock:
                self.events.append({"event": "final_width", "width_m": self.width})
            self.recovery.request_restore()
            self._wait_recovered()
        except Exception as error:
            with self.lock:
                self.error = error
            raise
        finally:
            self.servicing = False
