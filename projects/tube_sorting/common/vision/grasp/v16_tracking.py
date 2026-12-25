"""Adapt only V1.6's live rack/LK tracker to V4's existing grasp stream."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import numpy as np
import yaml

from .jaw_switch import JawSwitch
from tube_sorting.common.workflow.errors import TaskError


class TrackingJawWidth(JawSwitch):
    """Keep V4's initial/final widths without TAPIR-specific recovery moves."""

    def finalize(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError("Final jaw width must be set by the workflow owner")
        with self.lock:
            self.mode = "final"
            self.pending = self.switching = self.recovering = False
        self._hold_and_settle()
        self._move_width(self.options["final_width_m"])
        with self.lock:
            self.stage = "final_width_verified"
            self.events.append({"event": "final_width", "width_m": self.width,
                                "tracking_backend": "v1_6_optical_flow"})


class V16Tracker:
    """Consume unchanged V4 projection/seed inputs; publish tracking priors only."""

    backend = "v1_6_optical_flow"

    def __init__(self, config):
        self.config = config
        path = config.path("config/grasp_tracking_v16.yaml")
        values = yaml.safe_load(path.read_text())
        if (values.get("schema_version") != 1 or values.get("backend") != self.backend
                or set(values) != {"schema_version", "backend", "follow", "perception"}):
            raise ValueError("Expected tracking-only V1.6 configuration")
        self.follow, self.perception = values["follow"], values["perception"]
        self.context = None
        self.engine = None
        self.scale = 1.
        self.diagnostics = {}
        self.owner = None
        self.last_number = None

    def bind_source(self, processed: dict, output: Path) -> None:
        """Read the existing V4 projection; never recompute a coarse arm target."""
        prior = json.loads((Path(output) / "source_prior.json").read_text())
        paths = list((Path(output) / "projection").glob("boxes_tube_top_*_pixels.json"))
        if len(paths) != 1:
            raise ValueError("Tracker needs the existing V4 tube-top projection")
        projection = json.loads(paths[0].read_text())
        centers = {slot: np.asarray(pixels, dtype=float)
                   for slot, pixels in projection["boxes"]["1"]["slots_px"].items()}
        slot = prior["slot"]
        if len(centers) != 100 or slot not in centers:
            raise ValueError("Tracking source grid must contain all 100 V4 slots")
        if not np.allclose(centers[slot], processed["hint"], atol=1e-6, rtol=0):
            raise ValueError("Tracking seed and V4 projected source disagree")
        self.context = {"slot": slot, "centers": centers,
                        "hint": np.asarray(processed["hint"], dtype=float).copy(),
                        "pitch_px": float(processed["pitch_px"])}

    @staticmethod
    def jaw_control(devices, options):
        return TrackingJawWidth(devices, options)

    @staticmethod
    def frame(frame):
        return SimpleNamespace(color=frame.color, timestamp=frame.captured_at,
                               source_frame_number=frame.number)

    def initialize(self, frame, center):
        """Initialize V1.6 on V4's fresh seed, on the existing vision owner."""
        from .v16.grasp_interpolated import _LiveIdentityTracker
        if self.context is None:
            raise RuntimeError("Bind the existing V4 source before starting tracking")
        current_owner = threading.get_ident()
        if self.owner is not None and self.owner != current_owner:
            raise RuntimeError("V1.6 tracking state changed owners")
        self.owner = current_owner
        delta = np.asarray(center.center_px) - self.context["hint"]
        centers = {slot: pixels + delta for slot, pixels in self.context["centers"].items()}
        quadrilateral = np.asarray([centers[s] for s in ("A1", "A10", "K10", "K1")])
        self.engine = _LiveIdentityTracker(
            None, self.frame(frame), center.center_px, self.context["slot"],
            deepcopy(self.follow), deepcopy(self.perception), False,
            f"1:{self.context['slot']}", rack_centers=centers,
            rack_quadrilateral=quadrilateral, initial_radius_px=center.radius_px)
        self.initial_pitch = self.engine.target_pitch_px
        self.scale = 1.
        self.last_number = frame.number
        self.center = np.asarray(center.center_px).copy()
        self.diagnostics = {"backend": self.backend, "center_px": self.center.tolist(),
                            "scale": self.scale, "status": "seed"}

    def advance(self, frame):
        if self.owner != threading.get_ident():
            raise RuntimeError("V1.6 tracking inference changed owners")
        if frame.number == self.last_number:
            return self.center
        started = time.perf_counter()
        try:
            # advance() consumes exactly this supplied RGB; it never captures
            # another image, controls the arm or changes the V4 servo objective.
            points = self.engine.advance(self.frame(frame))
            self.engine.raise_if_failed()
            self.center = np.asarray(self.engine.target_center).copy()
            self.scale = float(self.engine.target_pitch_px / self.initial_pitch)
            self.last_number = frame.number
            self.diagnostics = {
                "backend": self.backend, "frame_number": frame.number,
                "center_px": self.center.tolist(), "scale": self.scale,
                "flow_points": points, "updates": self.engine.updates,
                "plane_updates": self.engine.plane_updates,
                "local_identity_updates": self.engine.local_identity_updates,
                "opening_updates": self.engine.opening_updates,
                "inference_ms": 1000. * (time.perf_counter() - started)}
            return self.center
        except Exception as error:
            self.diagnostics = {"backend": self.backend, "frame_number": frame.number,
                                "status": "failed", "error": str(error)}
            raise TaskError("recognition", "v16_tracking_failed", str(error),
                            frame_number=frame.number) from error

    def validate_arrival(self):
        """Require the original tracker identity evidence before servo handoff."""
        self.engine.validate_motion_identity()
