"""Shared pixel PD and measured-response management for grasp and placement."""

import time

import numpy as np


def validate_control_options(options):
    """Validate gains, signed axes and bounded response recovery before IO."""
    for key in ("kp_m_per_px", "kd_m_s_per_px", "maximum_step_m", "minimum_step_m",
                "minimum_response_m", "response_scale"):
        if not np.isfinite(options[key]) or options[key] <= 0:
            raise ValueError(f"Invalid servo {key}")
    for key in ("maximum_no_response", "maximum_recoveries", "consecutive_aligned"):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f"Invalid servo {key}")
    if not 0 < options["minimum_response_fraction"] <= 1 or not 1 < options["response_scale"] <= 3:
        raise ValueError("Invalid response limits")
    if not options["minimum_response_m"] < options["minimum_step_m"] <= options["maximum_step_m"] <= .005:
        raise ValueError("Servo step bounds are invalid")
    if "rollback_response_wait_s" in options:
        wait = options["rollback_response_wait_s"]
        samples = options.get("rollback_response_max_samples")
        if (not np.isfinite(wait) or not 0 < wait <= 3.
                or type(samples) is not int or not 1 <= samples <= 10):
            raise ValueError("Invalid rollback response wait budget")
    if "rollback_minimum_distance_m" in options:
        minimum = options["rollback_minimum_distance_m"]
        floor = options.get("rollback_response_floor_m", np.nan)
        if (not np.isfinite(minimum) or not 0 < minimum <= options["minimum_step_m"]
                or not np.isfinite(floor) or not 0 < floor <= options["minimum_response_m"]
                or floor >= minimum):
            raise ValueError("Invalid small rollback response limits")
    if "near_target_px" in options:
        for key in ("near_target_px", "near_target_max_step_m", "near_target_max_scale"):
            if not np.isfinite(options.get(key, np.nan)) or options[key] <= 0:
                raise ValueError(f"Invalid servo {key}")
        if (options["near_target_px"] < options.get("tolerance_px", 0)
                or not options["minimum_step_m"] <= options["near_target_max_step_m"] <= options["maximum_step_m"]
                or not 1 <= options["near_target_max_scale"] <= options["maximum_step_m"] / options["minimum_step_m"]):
            raise ValueError("Invalid near-target step limits")
    mapping = np.asarray(options["pixel_to_base_axes"], float)
    if (mapping.shape != (2, 2) or not np.isin(mapping, [-1., 0., 1.]).all()
            or not np.array_equal(abs(mapping).sum(axis=0), [1, 1])
            or not np.array_equal(abs(mapping).sum(axis=1), [1, 1])):
        raise ValueError("Expected a signed axis permutation, not a Jacobian")


class PDController:
    """PD in metres per pixel with a configured signed image-to-base axis map."""

    def __init__(self, options):
        validate_control_options(options)
        self.options = options
        self.reset()

    def reset(self):
        self.previous_error = self.previous_time = None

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
            size = np.clip(max(norm, self.options["minimum_step_m"]) * scale,
                           self.options["minimum_step_m"], self.options["maximum_step_m"])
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

    def sent(self, before, goal, error_norm, action):
        self.pending = {"before": np.array(before, copy=True), "goal": np.array(goal, copy=True),
                        "error_norm": error_norm, "action": action,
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

    def prepare_step(self, error, row):
        """Reduce boosts near the setpoint and discard opposite-side history."""
        if "near_target_px" not in self.options:
            return
        error = np.asarray(error, float)
        previous = self.last_visual_error
        self.last_visual_error = error.copy()
        near = np.max(np.abs(error)) <= self.options["near_target_px"]
        crossed = previous is not None and float(error @ previous) < 0
        entered = near and (previous is None or np.max(np.abs(previous)) > self.options["near_target_px"])
        confirming = np.max(np.abs(error)) <= self.options["tolerance_px"]
        if crossed or entered or confirming:
            self.scale = 1.
            self.controller.reset()
            row["step_boost_reset"] = "crossed_target" if crossed else "confirm_alignment" if confirming else "entered_near_target"
        if confirming:
            self.no_response = 0
        if near:
            self.scale = min(self.scale, self.options["near_target_max_scale"])
            row["near_target"] = True
        row["response_scale"] = self.scale
