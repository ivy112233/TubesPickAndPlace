"""Plan empty-arm travel from live joint feedback to observation 3."""
from __future__ import annotations

import csv
from functools import lru_cache

import numpy as np

from .grid_adapter import (A, archive_calibration, DRY_Z, PiperModel, TIP, digest, distance,
                          from_pose, require, verify_start)

# The short-step fallback keeps increments below 0.09 rad.
STEP_RAD = .08
OBS_SPEED = 10
NARROW_M = .010
LOW_X_M = .220
HIGH_X_M = .225
LOW_TIP_X_M = .205
TIP_CLEARANCE_M = .168
# Passive encoder excursions beyond the configured J2/J3 mechanical stops
# (20261220T132007142365Z_single). Feedback only, never commanded.
PARK_J2_MIN_RAD = np.deg2rad(-2.474)
PARK_J3_MAX_RAD = np.deg2rad(2.510)


class OutsideStartupSpace(ValueError):
    """A direct joint path may leave the startup region even for a valid start."""


@lru_cache(maxsize=1)
def parked_reference():
    """Recorded sample for offline replay and the separate low-fold lift."""
    path = A / "arm_state.csv"
    require(digest(path) == archive_calibration()["hashes"]["A/arm_state.csv"], "Recording A changed")
    with path.open() as f:
        row = next(csv.DictReader(f))
    require(row["arm_status"] == row["err_code"] == row["motion_status"] == "0",
            "Unhealthy recorded startup")
    q = np.array([float(row[f"j{i}_rad"]) for i in range(1, 7)])
    return q, float(row["width_m"])


def check_space(p, *, reserve_m=0.):
    """Startup has its own low region on the base side, away from both racks."""
    require(p.shape == (6,) and np.isfinite(p).all(), "Invalid park pose")
    tip = p[:3] + from_pose(p)[:3, :3] @ TIP
    # Recorded folded A starts at flange Z 149 mm, tool Z 94 mm.
    # Forbid a low tool from extending towards the racks (nearest slot X ~237 mm).
    # Restrict the extra 5 mm to the high, clear portion of the OBS3 route.
    # Nominal plans also reserve one V4 position tolerance for tracking error.
    high = p[2] >= DRY_Z and tip[2] >= TIP_CLEARANCE_M
    max_x = HIGH_X_M - reserve_m if high else LOW_X_M
    if not (.070 <= p[0] <= max_x and abs(p[1]) < .040 and .135 <= p[2] <= .530
            and .140 <= tip[0] <= .280 and abs(tip[1]) < .045 and .085 <= tip[2] <= .455):
        raise OutsideStartupSpace(
            f"超出回观察位范围 (mm)。法兰 {np.round(p[:3]*1000, 3)}，"
            f"要求 X ∈ [70, {max_x*1000:g}]、|Y| < 40、Z ∈ [135, 530]。"
            f"指尖 {np.round(tip*1000, 3)}，要求 X ∈ [140, 280]、|Y| < 45、Z ∈ [85, 455]")
    if not (tip[0] < LOW_TIP_X_M or tip[2] >= TIP_CLEARANCE_M):
        raise OutsideStartupSpace(
            f"回观察位时指尖净空不足。指尖 X = {tip[0]*1000:.3f} mm "
            f"≥ {LOW_TIP_X_M*1000:g} mm，要求 Z ≥ {TIP_CLEARANCE_M*1000:g} mm，"
            f"实际 Z = {tip[2]*1000:.3f} mm，差 {(TIP_CLEARANCE_M-tip[2])*1000:.3f} mm")
    return tip


def check_start_joints(cfg, q: np.ndarray) -> None:
    """Mechanical limits for live feedback, independent of the departure location."""
    require(q.shape == (6,) and np.isfinite(q).all(), "关节反馈无效")
    limits = np.asarray(cfg["arm"]["joint_limits_rad"])
    margin = np.minimum(q - limits[:, 0], limits[:, 1] - q)
    # Apply the configured joint limits, with the same passive stop allowances
    # as the first MoveJ feedback.
    valid = margin > .008
    tol = cfg["arm"]["joint_tolerance_rad"]
    valid[1] = PARK_J2_MIN_RAD - tol <= q[1] < limits[1, 1] - .008
    valid[2] = limits[2, 0] + .008 < q[2] <= PARK_J3_MAX_RAD + tol
    for j in np.flatnonzero(~valid):
        raise ValueError(f"J{j+1}={q[j]:.5f} rad 超出启动关节限位或余量不足")


def check_park(cfg, model, p, q, width):
    """The standalone grid02 park routine uses its original departure corridor."""
    require(-.001 <= width <= .040, "空爪开度无效")
    check_start_joints(cfg, q)
    predicted = model.fk(q)
    d, r = distance(p, predicted)
    require(d <= .005 and r <= .03, "停放姿态与关节正解不符")
    # High interrupted returns have a separate, recorded resume procedure.
    require(max(p[2], predicted[2]) < DRY_Z, "高位中断需核对保持记录，不能按折叠位启动")
    try:
        check_space(p)
        check_space(predicted)
    except OutsideStartupSpace as exc:
        raise OutsideStartupSpace(f"折叠位起点不满足回位要求。{exc}") from exc


def check_departure(cfg, model, p, q, width, resume=None):
    if resume is None:
        return check_park(cfg, model, p, q, width)
    # The recorded hold is only a reference for checking fresh feedback.
    # Never send it to the hardware and never reuse a previous motion plan.
    held = np.asarray(resume["held_q"])
    limits = np.asarray(cfg["arm"]["joint_limits_rad"])
    require(q.shape == held.shape == (6,) and np.isfinite(q).all()
            and np.max(np.abs(q - held)) <= cfg["arm"]["joint_tolerance_rad"]
            and np.minimum(q - limits[:, 0], limits[:, 1] - q).min() > .008,
            "当前关节与中断保持记录不符，禁止续行")
    require(-.001 <= width <= .012 and abs(width - resume["width"]) <= .0015,
            "中断后空爪开度改变，禁止续行")
    predicted = model.fk(q)
    d, r = distance(p, predicted)
    require(d <= .005 and r <= .03 and min(p[2], predicted[2]) >= DRY_Z,
            "续行仅限已复核的高位姿态")
    check_space(p)
    check_space(predicted)


def check_leg(cfg, model, start, target, first, *, direct=False, resuming=False):
    """Check both proportional interpolation and independent joint completion."""
    limits = np.asarray(cfg["arm"]["joint_limits_rad"])
    margin = np.minimum(target - limits[:, 0], limits[:, 1] - target)
    require(np.isfinite(target).all() and np.min(margin) > .008, "Observation joint target at limit")
    diff = target - start
    if direct:
        require(first and np.array_equal(target, cfg["survey_seed"]["joint_rad"]),
                "Direct MoveJ only allowed to observation 3")
    else:
        require(np.max(np.abs(diff)) < .09, "Observation joint step too large")
    # The target margin above guarantees inward travel from either passive
    # stop. In-range axes may approach OBS3 from either direction.
    if not first or resuming:
        require(np.all(start >= limits[:, 0]) and np.all(start <= limits[:, 1]),
                "Unexpected joint position after leaving park")
    for q in movej_samples(cfg, start, target):
        check_space(model.fk(q), reserve_m=cfg["arm"]["motion_position_tolerance_m"])


def movej_samples(cfg, start: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Sample both proportional motion and independent joint completion."""
    diff = target - start
    travel = np.max(np.abs(diff))
    require(travel > 0, "Already at observation")
    n = int(np.ceil(travel / cfg["arm"]["joint_tolerance_rad"]))
    # Include every point at which an independently moving joint stops.
    s = np.unique(np.r_[np.linspace(0., 1., n + 1), np.abs(diff)/travel])[:, None]
    linear = start + s * diff
    independent = start + np.sign(diff) * np.minimum(s * np.max(np.abs(diff)), np.abs(diff))
    return np.vstack([linear, independent])


def plan(cfg, initial, resume=None):
    p, q, width = initial
    model = PiperModel(cfg)
    check_departure(cfg, model, p, q, width, resume)
    goal = np.array(cfg["survey_seed"]["joint_rad"])
    planned_width = NARROW_M if width > .012 else width
    verify_start(cfg, model.fk(goal), goal, planned_width)
    # Prefer V4's single MoveJ to the calibrated joint seed. Choose the
    # short route only in preflight, never retry after a motion error.
    try:
        check_leg(cfg, model, q, goal, first=True, direct=True, resuming=resume is not None)
        targets = goal[None, :]
        direct = True
    except OutsideStartupSpace:
        count = int(np.ceil(np.max(np.abs(q - goal)) / STEP_RAD))
        steps = np.linspace(q, goal, count + 1)
        for i, (before, after) in enumerate(zip(steps, steps[1:])):
            check_leg(cfg, model, before, after, first=i == 0, resuming=resume is not None)
        targets = steps[1:]
        direct = False
    require(OBS_SPEED == cfg["arm"]["observation_speed_percent"] == 10,
            "Unexpected V4 observation speed")
    return dict(start_pose=p, start_q=q, start_width_m=width, resume=resume,
                joint_targets=targets, direct=direct, final_pose=model.fk(goal),
                speed_percent=OBS_SPEED, collision_certified=False)


def check_feedback(cfg, pose, q, before, goal, first):
    """Supervise travel for direct and segmented MoveJ requests."""
    check_joint_feedback(cfg, q, before, goal, first)
    check_space(pose)


def check_joint_feedback(cfg, q: np.ndarray, before: np.ndarray, goal: np.ndarray, first: bool) -> None:
    """Grid02 and PPO additionally require each axis to stay between its endpoints."""
    tol = cfg["arm"]["joint_tolerance_rad"]
    lo, hi = np.minimum(before, goal) - tol, np.maximum(before, goal) + tol
    require(q.shape == (6,) and np.all(q >= lo) and np.all(q <= hi),
            "回观察位期间检测到关节偏离")
    check_joint_motion(cfg, q, before, goal, first)


def check_joint_motion(cfg, q: np.ndarray, before: np.ndarray, goal: np.ndarray, first: bool) -> None:
    """Check mechanical travel, passive departure stops and long MoveJ tracking."""
    require(q.shape == (6,) and np.isfinite(q).all(), "关节反馈无效")
    limits = np.asarray(cfg["arm"]["joint_limits_rad"])
    inside = (q >= limits[:, 0]) & (q <= limits[:, 1])
    if first:
        # The passive stop allowance only extends to the measured departure angle.
        tol = cfg["arm"]["joint_tolerance_rad"]
        inside[1] |= before[1] <= 0 and max(PARK_J2_MIN_RAD, before[1]) - tol <= q[1] < 0
        inside[2] |= before[2] >= 0 and 0 < q[2] <= min(PARK_J3_MAX_RAD, before[2]) + tol
    require(np.all(inside), "Startup joint feedback outside range")
    diff = goal - before
    travel = np.max(np.abs(diff))
    if travel >= .09:
        # Project the actual leading-joint travel onto the two profiles
        # sampled in movej_samples. Guard against an axis stalling mid-sweep.
        advance = min(travel, np.max(np.abs(q - before)))
        linear = before + diff * (advance / travel)
        independent = before + np.sign(diff) * np.minimum(advance, np.abs(diff))
        require(min(np.max(abs(q - linear)), np.max(abs(q - independent))) < STEP_RAD,
                "直达观察位的关节反馈偏离已检查路径")
