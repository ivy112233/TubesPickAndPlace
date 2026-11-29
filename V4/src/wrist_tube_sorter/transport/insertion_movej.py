"""Checked, time-parameterized EAIK joint targets for loaded insertion tests."""

import math
import threading
import time

import numpy as np

from .eaik_servo import EaikIK
from .kinematics import rotation_error_rad, vertical_tilt_rad
from ..workflow.types import finite_vector


DEFAULTS = {"method": "eaik_vertical_movej_v2", "rate_hz": 10.,
            "speed_mm_s": 2., "maximum_lead_mm": .5,
            "xy_tolerance_mm": .1, "z_tolerance_mm": .2,
            "stable_duration_s": .3, "acceleration_s": .5, "enforce_xy_feedback_limit": True}
METHOD2_CONTROL = {"profile": "comparison_movej_ik_v1", "command_policy": "motion_response",
                   "response_step_mm": 1., "time_profile": "smooth_velocity"}


def method2_options(options: dict) -> dict:
    """Adopt the selected free-motion comparison settings for labelled collection."""
    return validate(dict(options, speed_mm_s=5., rate_hz=25.), maximum_speed_mm_s=5.)


def validate(options: dict, *, maximum_speed_mm_s=2.) -> dict:
    """Keep the experiment within the existing small-motion limits."""
    if maximum_speed_mm_s not in (2., 4., 5., 10.):
        raise ValueError("Supported MoveJ speed envelopes are 2, 4, 5 or 10mm/s")
    options = dict(options)
    options.setdefault("enforce_xy_feedback_limit", True)
    if type(options["enforce_xy_feedback_limit"]) is not bool:
        raise ValueError("enforce_xy_feedback_limit must be a boolean")
    if set(options) != set(DEFAULTS) or options["method"] != DEFAULTS["method"]:
        raise ValueError("Invalid insertion MoveJ settings/method")
    options = {k: v if k in ("method", "enforce_xy_feedback_limit") else float(v) for k, v in options.items()}
    values = [options[k] for k in DEFAULTS if k not in ("method", "enforce_xy_feedback_limit")]
    if not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError("MoveJ settings must be positive and finite")
    if (not 10 <= options["rate_hz"] <= 50 or options["speed_mm_s"] > maximum_speed_mm_s
            or options["maximum_lead_mm"] > 1 or options["xy_tolerance_mm"] > .1
            or options["z_tolerance_mm"] > 2. or options["acceleration_s"] > .5):
        raise ValueError("Insertion MoveJ exceeds the configured test envelope")
    return dict(options)


def descent_distance(t_s, distance_m, speed_m_s, acceleration_s):
    """Short smooth velocity ramps and a constant-speed middle section."""
    ramp = min(acceleration_s, distance_m/speed_m_s)
    duration = distance_m/speed_m_s+ramp
    t_s = min(max(0., t_s), duration)

    def accelerating(t):
        u = t/ramp
        return speed_m_s*ramp*(u**3-.5*u**4)

    if t_s <= ramp:
        return accelerating(t_s)
    if t_s >= duration-ramp:
        return distance_m-accelerating(duration-t_s)
    return speed_m_s*(t_s-.5*ramp)



def s_curve_distance(t_s, distance_m, speed_m_s, acceleration_s):
    """Symmetric jerk-limited S curve with triangular acceleration ramps.

    Seven-phase form with zero constant-acceleration plateaus. Cruise speed
    and total ramp time match the existing smooth-velocity trajectory.
    """
    ramp = min(acceleration_s, distance_m/speed_m_s)
    half = ramp/2
    cruise = max(0., distance_m/speed_m_s-ramp)
    jerk = speed_m_s/(half*half)
    durations = (half, 0., half, cruise, half, 0., half)
    jerks = (jerk, 0., -jerk, 0., -jerk, 0., jerk)
    remaining = min(max(0., t_s), sum(durations))
    position = velocity = acceleration = 0.
    for duration, j in zip(durations, jerks):
        dt = min(remaining, duration)
        position += velocity*dt + acceleration*dt*dt/2 + j*dt**3/6
        velocity += acceleration*dt + j*dt*dt/2
        acceleration += j*dt
        remaining -= dt
        if remaining <= 0:
            break
    return min(distance_m, max(0., position))


def prepare(arm, config, anchor, goal, options, *, time_profile="smooth_velocity",
            maximum_speed_mm_s=2.):
    """Plan the complete vertical path without issuing a hardware command."""
    options = validate(options, maximum_speed_mm_s=maximum_speed_mm_s)
    if time_profile not in ("smooth_velocity", "jerk_limited_s_curve"):
        raise ValueError("Unknown insertion time profile")
    distance_at = s_curve_distance if time_profile == "jerk_limited_s_curve" else descent_distance
    anchor = finite_vector(anchor, 6, "insertion start")
    goal = finite_vector(goal, 6, "insertion goal").copy()
    # Preserve the accepted orientation, including Euler wrap at +/- pi.
    goal[:2], goal[3:] = anchor[:2], anchor[3:]
    distance = float(anchor[2]-goal[2])
    if not 0 < distance <= .050 or vertical_tilt_rad(anchor) > .02:
        raise ValueError("MoveJ insertion requires an upright start and <=50mm descent")
    current = arm.snapshot()
    if (np.linalg.norm(current.tcp_pose[:3]-anchor[:3]) > .0001
            or rotation_error_rad(current.tcp_pose[3:], anchor[3:]) > .002):
        raise RuntimeError("Insertion start moved before MoveJ planning")
    planner = EaikIK(config, arm.fk)
    q = np.asarray(current.joint_rad).copy()
    speed_m_s = options["speed_mm_s"]/1000
    ramp = min(options["acceleration_s"], distance/speed_m_s)
    duration = distance/speed_m_s+ramp
    if duration+options["stable_duration_s"] >= config["arm"]["joint_timeout_s"]:
        raise ValueError("MoveJ descent duration exceeds the existing motion budget")
    count = max(2, math.ceil(duration*options["rate_hz"]))
    poses, joints, max_xy, max_rotation = [anchor.copy()], [q.copy()], 0., 0.
    sample_times = np.linspace(0., duration, count+1)
    for t_s in sample_times[1:]:
        arm.driver._check_cancelled()
        pose = anchor.copy()
        pose[2] -= distance_at(t_s, distance, speed_m_s, ramp)
        following = planner.solve(pose, [q], continuity_seed=q)
        for fraction in (0., .5, 1.):
            nominal = np.asarray(arm.fk(q+fraction*(following-q)))
            xy = float(np.linalg.norm(nominal[:2]-anchor[:2]))
            angle = rotation_error_rad(nominal[3:], anchor[3:])
            max_xy, max_rotation = max(max_xy, xy), max(max_rotation, angle)
            if (xy > options["xy_tolerance_mm"]/1000
                    or angle > config["arm"]["motion_orientation_tolerance_rad"]
                    or not goal[2]-.0001 <= nominal[2] <= anchor[2]+.0001):
                raise RuntimeError("MoveJ insertion path leaves the vertical envelope; no command sent")
        poses.append(pose)
        joints.append(following)
        q = following
    return {"method": options["method"], "time_profile": time_profile,
            "options": options, "start_tcp": anchor,
            "target_tcp": goal, "start_joint_rad": current.joint_rad,
            "duration_s": duration, "period_s": duration/count,
            "sample_times_s": sample_times,
            "tcp_path": poses, "joint_path": joints,
            "maximum_nominal_xy_error_m": max_xy,
            "maximum_nominal_orientation_error_rad": max_rotation,
            "collision_certified": False}


def response_target_indices(plan: dict) -> list[int]:
    """Coalesce sub-step ramp targets into approximately one cruise step."""
    depths = plan["start_tcp"][2]-np.asarray(plan["tcp_path"])[:, 2]
    step_mm = float(plan.get("response_step_mm",
                             plan["options"]["speed_mm_s"]/plan["options"]["rate_hz"]))
    if not math.isfinite(step_mm) or not 0 < step_mm <= 1.:
        raise ValueError("Response step must be positive and <=1mm")
    step = step_mm/1000
    indices, index = [], 0
    while index < len(depths)-1:
        wanted = min(depths[-1], depths[index]+step)
        right = min(len(depths)-1, int(np.searchsorted(depths, wanted)))
        candidates = {max(index+1, right), max(index+1, right-1)}
        index = min(candidates, key=lambda i: (abs(depths[i]-wanted), i))
        indices.append(index)
    return indices


def check_response_path(arm, config, plan: dict, indices: list[int]) -> None:
    """Recheck interpolation across the coalesced targets before issuing any."""
    previous = np.asarray(plan["start_joint_rad"])
    anchor, goal = plan["start_tcp"], plan["target_tcp"]
    for index in indices:
        following = np.asarray(plan["joint_path"][index])
        if np.max(np.abs(following-previous)) > .35:
            raise RuntimeError("Response target joint branch jump; no command sent")
        for fraction in (0., .5, 1.):
            pose = np.asarray(arm.fk(previous+fraction*(following-previous)))
            if (np.linalg.norm(pose[:2]-anchor[:2]) > plan["options"]["xy_tolerance_mm"]/1000
                    or rotation_error_rad(pose[3:], anchor[3:])
                    > config["arm"]["motion_orientation_tolerance_rad"]
                    or not goal[2]-.0001 <= pose[2] <= anchor[2]+.0001):
                raise RuntimeError("Response target path leaves vertical envelope; no command sent")
        previous = following


def command_response(actual, issued: dict) -> dict:
    """Require post-command feedback moving toward the command, not just a new stamp."""
    joint_new = (actual.source_stamps["joint"] > issued["source_stamps"]["joint"]
                 and actual.source_stamps["joint"] > issued["sent_unix_s"])
    tcp_new = (actual.source_stamps["tcp"] > issued["source_stamps"]["tcp"]
               and actual.source_stamps["tcp"] > issued["sent_unix_s"])
    delta = actual.joint_rad-issued["joint_rad"]
    commanded = issued["target_joint_rad"]-issued["joint_rad"]
    # Two units of the SDK joint-angle feedback resolution (0.001 degrees).
    joint_threshold = math.radians(.002)
    along = delta*np.sign(commanded)
    joint_response = bool(joint_new and np.any(
        (np.abs(commanded) >= joint_threshold) & (along >= joint_threshold)))
    drop = float(issued["tcp_pose"][2]-actual.tcp_pose[2])
    return {"responded": bool(joint_response or (tcp_new and drop >= .00005)),
            "joint_response": joint_response, "z_drop_mm": drop*1000,
            "joint_delta_rad": delta.tolist(), "source_stamps": dict(actual.source_stamps)}


class InsertionMoveJ:
    """Stream checked targets using timed lead bounds or measured motion response."""

    def __init__(self, arm, config, plan, speed_percent, timeout_s, *, response_driven=False):
        self.arm, self.config, self.plan = arm, config, plan
        self.speed_percent, self.timeout_s = speed_percent, timeout_s
        self.response_driven = bool(response_driven)
        self.stop_requested, self.done = threading.Event(), threading.Event()
        self.error = None
        self.last_stamps = {}
        self.started_monotonic_s = None
        self.command_started_monotonic_s = None
        self.diagnostics = {"commands_sent": 0, "lead_wait_ticks": 0,
                            "command_policy": "motion_response" if self.response_driven else "timed_lead_bound"}
        self.response_events = []
        self.thread = threading.Thread(target=self._run, name="insertion-movej", daemon=False)

    def start(self):
        self.started_monotonic_s = time.monotonic()
        self.thread.start()

    def stop_and_join(self):
        self.stop_requested.set()
        if self.thread.ident is not None:
            self.thread.join()

    def checked_snapshot(self):
        self.arm.driver._check_cancelled()
        actual = self.arm.snapshot()
        now = time.time()
        if any(not -.02 <= now-float(actual.source_stamps.get(k, -math.inf)) <= .25
               for k in ("joint", "tcp", "gripper")):
            raise RuntimeError("MoveJ insertion stopped on stale feedback")
        for name in ("joint", "tcp", "gripper"):
            stamp = actual.source_stamps[name]
            if stamp < self.last_stamps.get(name, stamp):
                raise RuntimeError(f"MoveJ insertion {name} timestamp regressed")
            self.last_stamps[name] = stamp
        pose, plan = actual.tcp_pose, self.plan
        options, anchor, goal = plan["options"], plan["start_tcp"], plan["target_tcp"]
        xy_error_mm = float(np.linalg.norm(pose[:2]-anchor[:2])*1000)
        exceeded = xy_error_mm > options["xy_tolerance_mm"]
        self.diagnostics.update(
            xy_feedback_limit_enforced=options["enforce_xy_feedback_limit"],
            maximum_actual_xy_error_mm=max(
                self.diagnostics.get("maximum_actual_xy_error_mm", 0.), xy_error_mm),
            last_actual_xy_error_mm=xy_error_mm)
        if exceeded and "first_xy_limit_exceedance" not in self.diagnostics:
            self.diagnostics["first_xy_limit_exceedance"] = {
                "host_monotonic_s": time.monotonic(), "xy_error_mm": xy_error_mm,
                "actual_flange_pose_m_rad": np.asarray(pose).tolist(),
                "actual_joint_rad": np.asarray(actual.joint_rad).tolist()}
            if not options["enforce_xy_feedback_limit"]:
                print(f"诊断记录：XY偏差{xy_error_mm:.3f}mm超过参考线，继续记录下降；"
                      "XY偏差停止门限已关闭。", flush=True)
        limits = np.asarray(self.config["arm"]["joint_limits_rad"])
        if (not np.isfinite(np.r_[pose, actual.joint_rad]).all()
                or np.any(actual.joint_rad < limits[:, 0])
                or np.any(actual.joint_rad > limits[:, 1])
                or (options["enforce_xy_feedback_limit"] and exceeded)
                or rotation_error_rad(pose[3:], anchor[3:]) > self.config["arm"]["motion_orientation_tolerance_rad"]
                or not goal[2]-options["z_tolerance_mm"]/1000 <= pose[2] <= anchor[2]+.0002):
            raise RuntimeError("MoveJ insertion feedback leaves the vertical envelope")
        return actual

    def _run(self):
        robot, driver = self.arm.driver.robot, self.arm.driver
        automatic = None
        try:
            actual = self.checked_snapshot()
            if (np.linalg.norm(actual.tcp_pose[:3]-self.plan["start_tcp"][:3]) > .0001
                    or rotation_error_rad(actual.tcp_pose[3:], self.plan["start_tcp"][3:]) > .002
                    or np.max(np.abs(actual.joint_rad-self.plan["start_joint_rad"]))
                    > self.config["arm"]["joint_tolerance_rad"]):
                raise RuntimeError("Insertion start moved during baseline; no command sent")
            robot.set_speed_percent(int(self.speed_percent))
            automatic = robot.get_auto_set_motion_mode_enabled()
            robot.set_motion_mode("j")
            robot.set_auto_set_motion_mode_enabled(False)
            deadline = time.monotonic()+self.timeout_s
            period = min(.02, self.plan["period_s"])
            previous_tick = next_tick = time.monotonic()
            trajectory_s, index = 0., 0
            times = self.plan["sample_times_s"]
            response_indices = response_target_indices(self.plan) if self.response_driven else []
            if self.response_driven:
                check_response_path(self.arm, self.config, self.plan, response_indices)
            response_index, pending = 0, None
            next_send_at = previous_tick+(float(times[response_indices[0]]) if response_indices else 0.)
            while index < len(times)-1 and not self.stop_requested.is_set():
                tick = time.monotonic()
                if tick >= deadline:
                    raise RuntimeError("MoveJ insertion following timed out")
                elapsed = tick-previous_tick
                previous_tick = tick
                actual = self.checked_snapshot()
                if self.response_driven:
                    if pending is not None:
                        response = command_response(actual, pending)
                        if response["responded"]:
                            event = {"command_index": index, "response_monotonic_s": tick,
                                     "response_delay_s": tick-pending["sent_monotonic_s"], **response}
                            self.response_events.append(event)
                            self.diagnostics["last_response"] = event
                            self.diagnostics["responses_received"] = len(self.response_events)
                            pending = None
                        elif tick-pending["sent_monotonic_s"] >= 3.:
                            raise RuntimeError("MoveJ command has no motion response for 3 seconds")
                        else:
                            self.diagnostics["response_wait_ticks"] = self.diagnostics.get("response_wait_ticks", 0)+1
                    if pending is None and tick >= next_send_at:
                        candidate = response_indices[response_index]
                        if self.stop_requested.is_set():
                            return
                        target_q = np.asarray(self.plan["joint_path"][candidate])
                        driver.command_joint_target_nowait(target_q)
                        sent_at, sent_unix = time.monotonic(), time.time()
                        if self.command_started_monotonic_s is None:
                            self.command_started_monotonic_s = sent_at
                            self.diagnostics["first_command_monotonic_s"] = sent_at
                        pending = {"joint_rad": np.asarray(actual.joint_rad).copy(),
                                   "tcp_pose": np.asarray(actual.tcp_pose).copy(),
                                   "target_joint_rad": target_q.copy(),
                                   "source_stamps": dict(actual.source_stamps),
                                   "sent_monotonic_s": sent_at, "sent_unix_s": sent_unix}
                        index = candidate
                        response_index += 1
                        if response_index < len(response_indices):
                            following = response_indices[response_index]
                            next_send_at = sent_at+float(times[following]-times[index])
                        self.diagnostics.update(
                            commands_sent=self.diagnostics["commands_sent"]+1,
                            last_command_monotonic_s=sent_at, last_plan_index=index,
                            trajectory_time_s=float(times[index]),
                            commanded_flange_z_m=float(self.plan["tcp_path"][index][2]),
                            actual_flange_z_m=float(actual.tcp_pose[2]),
                            actual_target_lead_mm=float((actual.tcp_pose[2]-self.plan["tcp_path"][index][2])*1000))
                else:
                    candidate_s = min(self.plan["duration_s"], trajectory_s+elapsed)
                    candidate = min(len(times)-1, int(np.searchsorted(times, candidate_s, side="right")-1))
                    lead = actual.tcp_pose[2]-self.plan["tcp_path"][candidate][2]
                    if lead <= self.plan["options"]["maximum_lead_mm"]/1000+1e-12:
                        trajectory_s = candidate_s
                        if candidate > index:
                            # Missed host ticks select the latest preflighted target;
                            # the measured lead bound still caps pending travel.
                            if self.stop_requested.is_set():
                                return
                            driver.command_joint_target_nowait(self.plan["joint_path"][candidate])
                            sent_at = time.monotonic()
                            if self.command_started_monotonic_s is None:
                                self.command_started_monotonic_s = sent_at
                                self.diagnostics["first_command_monotonic_s"] = sent_at
                            index = candidate
                            self.diagnostics.update(
                                commands_sent=self.diagnostics["commands_sent"]+1,
                                last_command_monotonic_s=sent_at, last_plan_index=index,
                                trajectory_time_s=trajectory_s,
                                commanded_flange_z_m=float(self.plan["tcp_path"][index][2]),
                                actual_flange_z_m=float(actual.tcp_pose[2]))
                    else:
                        self.diagnostics["lead_wait_ticks"] += 1
                # Subtract IO/compute time. Never queue a burst to catch up.
                next_tick += period
                now = time.monotonic()
                if next_tick < now:
                    next_tick = now
                if self.stop_requested.wait(max(0., next_tick-now)):
                    return
            if self.stop_requested.is_set():
                return
            # Only the final endpoint requires a stationary window. Waiting uses
            # an interruptible loop so Enter/obstruction still cancels promptly.
            previous_stamp = None
            history = []
            while not self.stop_requested.is_set():
                if time.monotonic() >= deadline:
                    raise RuntimeError("MoveJ insertion endpoint not reached; no downward compensation")
                actual = self.checked_snapshot()
                stamp = actual.source_stamps["tcp"]
                now = time.monotonic()
                if (abs(actual.tcp_pose[2]-self.plan["target_tcp"][2])
                        <= self.plan["options"]["z_tolerance_mm"]/1000):
                    if stamp != previous_stamp:
                        history.append((now, actual.tcp_pose.copy()))
                        while len(history)>1 and history[1][0] <= now-self.plan["options"]["stable_duration_s"]:
                            history.pop(0)
                        if now-history[0][0] >= self.plan["options"]["stable_duration_s"]:
                            poses = np.stack([p for _, p in history])
                            if (np.max(np.linalg.norm(poses[:, :3]-np.median(poses[:, :3], axis=0), axis=1)) <= .0001
                                    and max(rotation_error_rad(p[3:], poses[0, 3:]) for p in poses) <= .002):
                                self.diagnostics["endpoint_flange_pose_m_rad"] = actual.tcp_pose.tolist()
                                return
                else:
                    history.clear()
                previous_stamp = stamp
                self.stop_requested.wait(min(.02, self.plan["period_s"]))
        except BaseException as error:
            self.error = error
        finally:
            try:
                if automatic is not None:
                    robot.set_auto_set_motion_mode_enabled(automatic)
            except Exception as error:
                if self.error is None:
                    self.error = error
            finally:
                self.done.set()
