"""Shared pixel PD and measured-response management for grasp and placement."""

import time

import numpy as np

from tube_sorting.common.workflow.servo_settings import validate_control_options


class PDController:
    """PD in metres per pixel with a configured signed image-to-base axis map."""

    def __init__(self, options):
        validate_control_options(options)
        self.options = options
        self.reset()

    def reset(self):
        self.previous_error = self.previous_time = None

    def minimum_step(self, error):
        base = self.options["minimum_step_m"]
        if np.max(np.abs(error)) <= self.options.get("near_target_px", -1):
            return self.options.get("near_target_min_step_m", base)
        return base

    def step(self, error, timestamp, *, scale=1.):
        error = np.asarray(error, float)
        if error.shape != (2,) or not np.isfinite(error).all():
            raise ValueError("Invalid visual error")
        derivative = np.zeros(2)
        if self.previous_time is not None:
            dt = max(.1, timestamp - self.previous_time)
            derivative = (error - self.previous_error) / dt
        control = self.options["kp_m_per_px"] * error + self.options["kd_m_s_per_px"] * derivative
        # Damping must never reverse a proportional correction.
        control[control * error < 0] = 0
        self.previous_error, self.previous_time = error.copy(), timestamp
        delta = np.asarray(self.options["pixel_to_base_axes"]) @ control
        norm = float(np.linalg.norm(delta))
        if norm > 0:
            floor = self.minimum_step(error)
            size = np.clip(max(norm, floor) * scale, floor, self.options["maximum_step_m"])
            if np.max(np.abs(error)) <= self.options.get("near_target_px", -1):
                size = min(size, self.options["near_target_max_step_m"])
            delta *= size / norm
        return delta


class ResponseManager:
    """Bound step boosts and rollback using actual poses, never assumed arrival."""

    def __init__(self, options, controller):
        self.options, self.controller = options, controller
        self.recoveries = 0
        self.reset()

    def reset(self):
        """Start a new jaw-width stage without forgetting the recovery budget."""
        self.pending = None
        self.waiting = False
        self.remeasure = False
        self.last_visual_error = None
        self.scale, self.no_response = 1., 0
        self.controller.reset()

    def sent(self, before, goal, error_norm, action, *, visual_error=None):
        self.pending = {"before": np.array(before, copy=True), "goal": np.array(goal, copy=True),
                        "error_norm": error_norm, "action": action,
                        "visual_error": None if visual_error is None else np.array(visual_error, copy=True),
                        "sent_at": time.monotonic(), "wait_samples": 0}

    def observe(self, pose, error_norm, row):
        """Record response and return a measured rollback pose when necessary."""
        pending, self.pending = self.pending, None
        self.waiting = False
        self.remeasure = False
        if pending is None:
            return None
        o = self.options
        actual_delta = np.asarray(pose)[:2] - pending["before"][:2]
        command = pending["goal"][:2] - pending["before"][:2]
        along = float(actual_delta @ command / max(np.linalg.norm(command), 1e-12))
        threshold = max(o["minimum_response_m"], o["minimum_response_fraction"] * np.linalg.norm(command))
        if pending["action"] == "rollback" and "rollback_response_floor_m" in o:
            threshold = min(threshold, max(o["rollback_response_floor_m"],
                                          o["minimum_response_fraction"] * np.linalg.norm(command)))
        responded = along >= threshold
        row["response"] = {"along_command_m": along, "threshold_m": float(threshold),
                           "responded": bool(responded), "actual_xy_delta_m": actual_delta.tolist()}
        # The boundary may move in the image without measured XY motion.
        # Record both signals even when this observation exhausts the stall budget.
        if pending["visual_error"] is not None:
            before = pending["visual_error"]
            after = np.asarray(row["error_uv"], float)
            change = float(np.linalg.norm(after - before))
            stability = o.get("alignment_stability_px", 1.)
            visual = bool(change > stability)
            kind = ("both" if visual else "xy_only") if responded else ("visual_only" if visual else "neither")
            row["response"].update(
                command_action=pending["action"], before_error_uv=before.tolist(),
                visual_delta_uv=(after - before).tolist(), visual_change_px=change,
                visual_threshold_px=stability, visual_changed=visual,
                crossed_target=bool(after @ before < 0), response_kind=kind)
        if pending["action"] == "rollback" and not responded:
            wait_budget = o.get("rollback_response_wait_s", 0.)
            elapsed = time.monotonic() - pending["sent_at"]
            if (elapsed < wait_budget
                    and pending["wait_samples"] < o.get("rollback_response_max_samples", 0)):
                pending["wait_samples"] += 1
                self.pending, self.waiting = pending, True
                row["response"].update(waiting=True, wait_samples=pending["wait_samples"],
                                       elapsed_s=elapsed, wait_budget_s=wait_budget)
                # Keep the ORIGINAL before/goal pair. No new motion or boost
                # is permitted until a later fresh sample confirms response.
                return None
            raise ValueError("Rollback did not produce a measurable response after bounded waiting")
        if not responded:
            self.no_response += 1
            self.scale = min(self.scale * o["response_scale"], o["maximum_step_m"] / o["minimum_step_m"])
            self.controller.reset()
        else:
            self.no_response = 0
            self.scale = max(1., self.scale / o["response_scale"])
        if pending["action"] == "rollback":
            self.scale = 1.
            self.controller.reset()
        if self.no_response >= o["maximum_no_response"]:
            if pending["visual_error"] is not None:
                raise ValueError(f"Arm did not respond along XY command for {self.no_response} attempts "
                                 f"(last response: {row['response']['response_kind']})")
            raise ValueError("Arm did not respond after bounded step increases")
        if (np.linalg.norm(actual_delta) >= o["minimum_response_m"]
                and pending["action"] != "rollback"
                and error_norm > pending["error_norm"] + max(2., .25 * pending["error_norm"])):
            rollback_distance = float(np.linalg.norm(actual_delta))
            if rollback_distance < o.get("rollback_minimum_distance_m", 0.):
                self.controller.reset()
                self.scale = 1.
                self.remeasure = True
                row["rollback_skipped"] = {"distance_m": rollback_distance,
                                           "minimum_distance_m": o["rollback_minimum_distance_m"],
                                           "reason": "below_effective_motion_scale"}
                return None
            if self.recoveries >= o["maximum_recoveries"]:
                raise ValueError("Visual error repeatedly increased; check PD axis directions")
            self.recoveries += 1
            self.controller.reset()
            self.scale = 1.
            return pending["before"].copy()
        return None

    def prepare_step(self, error, row, *, norm_tolerance=None):
        """Reduce boosts near the setpoint and discard opposite-side history."""
        if "near_target_px" not in self.options:
            return
        error = np.asarray(error, float)
        previous = self.last_visual_error
        self.last_visual_error = error.copy()
        near = np.max(np.abs(error)) <= self.options["near_target_px"]
        crossed = previous is not None and float(error @ previous) < 0
        entered = near and (previous is None or np.max(np.abs(previous)) > self.options["near_target_px"])
        confirming = (np.max(np.abs(error)) <= self.options["tolerance_px"] if norm_tolerance is None
                      else np.linalg.norm(error) <= norm_tolerance)
        if crossed or entered or confirming:
            self.scale = 1.
            self.controller.reset()
            row["step_boost_reset"] = "crossed_target" if crossed else "confirm_alignment" if confirming else "entered_near_target"
        # A single in-band image is not evidence of physical motion. For
        # radial confirmation keep the stall budget until response/stage reset.
        if confirming and norm_tolerance is None:
            self.no_response = 0
        if near:
            self.scale = min(self.scale, self.options["near_target_max_scale"])
            row["near_target"] = True
        row["response_scale"] = self.scale
