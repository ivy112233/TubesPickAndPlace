"""Continuous mouth-center servo with one threshold, then grasp and lift."""

import time
from copy import deepcopy

import numpy as np

from .stream import CenterStream

from tube_sorting.common.workflow.errors import TaskError


class TapirTracker:
    def __init__(self, config, *, engine=None):
        from .tapir_driver import TapirPointTracker
        self.engine = engine if engine is not None else TapirPointTracker(
            config.path(config["tracking"]["checkpoint_path"]), config["tracking"])
        self.prewarmed = engine is not None
        self.center = None
        self.last_number = None
        self.scale = 1.
        self.diagnostics = {}

    def initialize(self, frame, center):
        self.engine.initialize(frame.color, center.center_px, center.radius_px, run_benchmark=False)
        self.center = center.center_px.copy()
        self.last_number = frame.number
        self.scale = 1.
        self.diagnostics = {"center_px":self.center.tolist(), "scale":1.}
        self.diagnostics.update(self.engine.last_diagnostics)

    def advance(self, frame):
        if frame.number != self.last_number:
            previous_diagnostics = self.engine.last_diagnostics
            try:
                result = self.engine.advance(frame.color)
            except Exception:
                self.diagnostics = dict(self.engine.last_diagnostics)
                # New queries exist even if their constellation failed the gate.
                if self.engine.last_diagnostics is not previous_diagnostics:
                    self.diagnostics["frame_number"] = frame.number
                raise
            self.center, self.scale = result.center, result.scale
            self.diagnostics = {"frame_number": frame.number, "center_px":self.center.tolist(), "scale":self.scale,
                                "visible_points":result.visible_points, "inlier_points":result.inlier_points,
                                "mean_confidence":result.mean_confidence, "inference_ms":result.inference_ms}
            self.diagnostics["query_points"] = result.query_diagnostics
            self.last_number = frame.number
        return self.center

    def checkpoint(self):
        return {"engine": self.engine.checkpoint(), "center": self.center.copy(),
                "last_number": self.last_number, "scale": self.scale,
                "diagnostics": deepcopy(self.diagnostics),
                "backend": {"model_path": str(self.engine.checkpoint_path.resolve()),
                            "tracking_config": deepcopy(self.engine.config)}}

    def restore(self, state):
        self.engine.restore(state["engine"])
        self.center = state["center"].copy()
        self.last_number, self.scale = state["last_number"], state["scale"]
        self.diagnostics = deepcopy(state["diagnostics"])

    def cpu_checkpoint(self, state):
        from .tapir_driver import copy_tracking_tree
        return copy_tracking_tree(state, cpu=True)

    def save_checkpoint(self, path, state):
        """The file writer receives CPU tensors only, never the CUDA model."""
        self.engine.torch.save(state, path)


class SyntheticTracker:
    """Synthetic identity source, explicitly separate from TAPIR performance."""

    def initialize(self, frame, center):
        self.center = center.center_px
        self.scale = 1.

    def advance(self, frame):
        return self.center


class Grasp:
    def __init__(self, config, hardware, cameras, observer, center, tracker, transport, context):
        self.config, self.hardware, self.cameras = config, hardware, cameras
        self.observer, self.center, self.tracker = observer, center, tracker
        self.transport, self.context = transport, context
        self.last_number = None
        self.total_steps = 0
        self.stream = None
        self.measure_after = None

    def _align(self, tolerance, steps, max_travel=None, max_step=None):
        cfg = self.config["grasp"]
        jacobian = np.asarray(cfg["jacobian_px_per_m"], float)
        if jacobian.shape != (2, 2) or not np.isfinite(jacobian).all() or np.linalg.cond(jacobian) > 50:
            raise ValueError("Invalid image-space XY response matrix")
        travel = 0.
        for iteration in range(steps+1):
            self.context.check_cancelled()
            frame, estimate = self.stream.get(after=self.last_number, captured_after=self.measure_after)
            self.last_number = frame.number
            self.context.recorder.last_diagnostics = (frame, estimate.diagnostics)
            error = estimate.center_px-np.array(cfg["setpoint_px"])
            norm = float(np.linalg.norm(error))
            self.context.recorder.event("center", phase="GRASP", center_px=estimate.center_px,
                                        error_px=error, frame_number=frame.number, source=estimate.source,
                                        tracking=estimate.diagnostics.get("tracking"))
            self.context.recorder.observe_frame(frame)
            if norm <= tolerance:
                self.context.recorder.save_frame(frame, "aligned")
                return
            if iteration == 0 and norm > cfg["start_error_px"]:
                raise TaskError("servo", "start_error_exceeded", "Target lies outside configured servo acquisition range", error_px=norm)
            if iteration >= steps or self.total_steps >= cfg["maximum_steps"]:
                raise TaskError("servo", "grasp_servo_budget_exhausted", "Grasp XY correction did not converge", error_px=norm)
            delta = -np.linalg.solve(jacobian, error)
            maximum = min(cfg["maximum_step_m"], cfg["fine_step_m"]) if norm <= cfg["fine_error_px"] else cfg["maximum_step_m"]
            if max_step is not None:
                maximum = min(maximum, max_step)
            if np.linalg.norm(delta) > maximum:
                delta *= maximum/np.linalg.norm(delta)
            travel += float(np.linalg.norm(delta))
            if max_travel is not None and travel > max_travel + 1e-9:
                raise TaskError("servo", "grasp_travel_exceeded", "Final XY travel budget exhausted", travel_m=travel)
            target = self.hardware.snapshot().tcp_pose.copy()
            target[:2] += delta
            motion_tolerance = min(self.config["arm"]["motion_position_tolerance_m"], float(np.linalg.norm(delta))/3)
            self.transport.move_linear(target, self.config["arm"]["speed_percent"], tolerance_m=motion_tolerance)
            self.measure_after = time.monotonic()
            self.total_steps += 1

    def execute(self):
        cfg = self.config["grasp"]
        self.context.stage("OBSERVE")
        self.transport.approach(self.config["survey_seed"]["tcp_pose"],
                                speed_percent=self.config["arm"]["observation_speed_percent"])
        try:
            frame, center, projections = self.observer.locate(self.context.request.source_box, self.context.request.source_slot)
        except Exception:
            self.context.recorder.last_diagnostics = getattr(self.center, "last_diagnostics", None)
            raise
        self.context.recorder.event(
            "rack_projection", frame_number=frame.number, points_px=projections,
            projection_plane=center.diagnostics.get("projection_plane"),
            tube_mouth_height_m=center.diagnostics.get("tube_mouth_height_m"),
        )
        self.last_number = frame.number
        self.context.recorder.save_frame(frame, "observation")
        self.stream = CenterStream(self.cameras, self.tracker, self.center, cfg["roi_size_px"],
                                   roi_min=cfg["roi_min_px"], recorder=self.context.recorder,
                                   timeout_s=self.config["tracking"]["result_timeout_s"]).start(frame, center)
        try:
            self.context.stage("GRASP")
            self.hardware.move_gripper(cfg["prealign_width_m"], cfg["force_n"])
            target = self.transport.slot_pose(self.context.request.source_box, self.context.request.source_slot)
            target[2] = cfg["servo_z_m"]
            self.transport.approach(target)
            self.measure_after = time.monotonic()
            self._align(cfg["prealignment_tolerance_px"], cfg["maximum_steps"])
            self.hardware.move_gripper(cfg["align_width_m"], cfg["force_n"], tolerance_m=.003)
            self.measure_after = time.monotonic()
            self._align(cfg["tolerance_px"], cfg["final_steps"], cfg["final_travel_m"], cfg["final_maximum_step_m"])
        finally:
            diagnostics = getattr(self.center, "last_diagnostics", None)
            if diagnostics is not None:
                self.context.recorder.last_diagnostics = diagnostics
            self.stream.close()
        target = self.hardware.snapshot().tcp_pose.copy()
        target[2] -= cfg["descent_m"]
        self.context.recorder.event("grasp_descent", critical=True, target=target)
        self.transport.move_linear(target, self.config["arm"]["speed_percent"])
        self.context.recorder.event("grasp_close", critical=True, width_m=cfg["grip_width_m"])
        snapshot = self.hardware.move_gripper(cfg["grip_width_m"], cfg["force_n"], grasp=True)
        self.context.recorder.telemetry("GRASP", "grasp_close", cfg["grip_width_m"], snapshot)
        target = snapshot.tcp_pose.copy()
        target[2] += cfg["lift_m"]
        self.transport.move_linear(target, self.config["arm"]["speed_percent"])
