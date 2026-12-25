"""Plan and follow a Cartesian line with checked EAIK MoveJ waypoints."""

from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from ..geometry import euler_xyz, finite_vector
from .motion_profile import descent_distance


@dataclass(frozen=True)
class LinearMoveJ:
    start: np.ndarray
    goal: np.ndarray
    direction: np.ndarray
    distances_m: np.ndarray
    times_s: np.ndarray
    joints_rad: tuple[np.ndarray, ...]
    waypoint_subdivisions: int = 1

    def line_error(self, xyz):
        delta = np.asarray(xyz) - self.start[:3]
        along = float(delta @ self.direction)
        nearest = self.direction * np.clip(along, 0.0, self.distances_m[-1])
        return along, float(np.linalg.norm(delta - nearest))


def plan_line(
    ik, start, goal, seed, *, to_flange, to_tcp, speed_m_s, rate_hz,
    acceleration_s, position_tolerance_m, orientation_tolerance_rad, waypoint_subdivisions=1,
):
    """Solve each Cartesian sample on the previous joint branch and check its midpoint."""
    start = finite_vector(start, 6, "linear starting TCP")
    goal = finite_vector(goal, 6, "linear target TCP")
    seed = finite_vector(seed, 6, "linear starting joints")
    delta = goal[:3] - start[:3]
    distance = float(np.linalg.norm(delta))
    if not all(math.isfinite(value) and value > 0 for value in (distance, speed_m_s, rate_hz, acceleration_s)):
        raise ValueError("Linear MoveJ requires positive distance, rate, speed and acceleration")
    direction = delta / distance
    ramp = min(acceleration_s, distance / speed_m_s)
    duration = distance / speed_m_s + ramp
    count = max(2, math.ceil(duration * rate_hz))
    if not isinstance(waypoint_subdivisions, int) or waypoint_subdivisions < 1:
        raise ValueError("waypoint_subdivisions must be a positive integer")
    times = np.linspace(0.0, duration, count * waypoint_subdivisions + 1)
    distances = np.asarray([descent_distance(t, distance, speed_m_s, ramp) for t in times])
    distances[-1] = distance
    initial = Rotation.from_euler("xyz", start[3:])
    rotation = (initial.inv() * Rotation.from_euler("xyz", goal[3:])).as_rotvec()

    def tcp_at(length):
        return start[:3] + direction * length, initial * Rotation.from_rotvec(rotation * (length / distance))

    path = [seed]
    for previous, length in zip(distances, distances[1:]):
        xyz, attitude = tcp_at(length)
        target = ik.solve(
            to_flange([*xyz, *euler_xyz(attitude)]), [seed], continuity_seed=seed
        )
        for fraction, q in ((0.5, (seed + target) / 2), (1.0, target)):
            expected_xyz, expected_rotation = tcp_at(previous + fraction * (length - previous))
            actual = to_tcp(ik.fk(q))
            position_error = np.linalg.norm(actual[:3] - expected_xyz)
            angle_error = (expected_rotation.inv() * Rotation.from_euler("xyz", actual[3:])).magnitude()
            if position_error > position_tolerance_m or angle_error > orientation_tolerance_rad:
                raise ValueError("EAIK MoveJ interpolation leaves the Cartesian line tolerance")
        path.append(target)
        seed = target
    return LinearMoveJ(start, goal, direction, distances, times, tuple(path), waypoint_subdivisions)


def follow_line(plan: LinearMoveJ, *, read_progress, send_joints, maximum_lead_m,
                stall_timeout_s):
    """Advance scheduled targets only within the lead allowed by measured TCP progress."""
    index = 0
    previous_tick = time.monotonic()
    trajectory_s = 0.0
    best = 0.0
    deadline = previous_tick + stall_timeout_s
    stride = plan.waypoint_subdivisions
    period = min(0.02, plan.times_s[stride])
    while index < len(plan.times_s) - 1:
        tick = time.monotonic()
        measured = read_progress()
        if measured - best >= maximum_lead_m:
            best = measured
            deadline = tick + stall_timeout_s
        if tick >= deadline:
            raise TimeoutError(
                f"EAIK 直线运动无进展：沿轨迹已发目标 {plan.distances_m[index] * 1000:.1f} mm，"
                f"实测进度 {measured * 1000:.1f} mm，全长 {plan.distances_m[-1] * 1000:.1f} mm"
            )
        proposed_time = trajectory_s + tick - previous_tick
        previous_tick = tick
        scheduled = int(np.searchsorted(plan.times_s, proposed_time, side="right") - 1)
        # Nominal commands keep their original cadence. When measured lead
        # limits progress, a checked sub-waypoint can fit below that limit.
        scheduled -= scheduled % stride
        permitted = int(np.searchsorted(
            plan.distances_m, measured + maximum_lead_m, side="right"
        ) - 1)
        candidate = min(scheduled, permitted)
        if candidate == scheduled:
            trajectory_s = proposed_time
        elif candidate > index:
            trajectory_s = float(plan.times_s[candidate])
        if candidate > index:
            send_joints(plan.joints_rad[candidate])
            index = candidate
        if index < len(plan.times_s) - 1:
            time.sleep(max(0.0, period - (time.monotonic() - tick)))
