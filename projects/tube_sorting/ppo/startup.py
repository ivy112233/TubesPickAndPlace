"""Empty-arm entry to OBS3. Planning uses FK and existing V4 guards, never a driver."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from .motion import TOL
from .policy_io import SERVO_Z_M, ga, require, tool_xyz
from .telemetry import StreamLog
from . import dry as legacy
from . import observation as obs
from .station import binding
from tube_sorting.common.hardware.piper_driver import _feedback_stamp, _message_values
from tube_sorting.common.recording.central_pick import CONTACT_MIN_N


def _tip(pose, profile):
    return tool_xyz(pose)


def describe(cfg, state: tuple, profile=None) -> dict:
    pose, q, width = state
    d, a = ga.distance(pose, np.array(cfg["survey_seed"]["tcp_pose"]))
    return dict(tcp=pose, joint_rad=q, width_m=width, tool_m=_tip(pose, profile),
                obs3_distance_m=d, obs3_angle_rad=a,
                obs3_joint_error_rad=max(abs(q - np.array(cfg["survey_seed"]["joint_rad"]))))


def check_state(cfg, model, state: tuple, *, check_width: bool = True) -> None:
    p, q, w = state
    require(p.shape == q.shape == (6,) and np.isfinite(np.r_[p, q, w]).all(),
            "Invalid startup feedback")
    if check_width:
        require(-.001 <= w <= .012, f"仅限空爪，当前开度 {w*1000:.2f} mm，最大 12 mm。不会自动调爪。")
    d, r = ga.distance(p, model.fk(q))
    require(d <= .005 and r <= .03,
            f"初始关节角与法兰反馈不符，位置差 {1000*d:.2f} mm（上限 5），姿态差 {r:.4f} rad（上限 0.03）")
    require(cfg["arm"]["observation_speed_percent"] == obs.OBS_SPEED == 10, "Unexpected OBS3 speed")


def check_clearance(pose: np.ndarray, rack_floor_m: float, profile=None, *, adjust_jaw: bool = False) -> None:
    """Check the tool against the bench and racks, independent of the old park box."""
    tip = _tip(pose, profile)
    if adjust_jaw:
        # Project half the V4 adapter's full 70 mm span onto base Z.
        # This bounds the lower fingertip throughout adjustment, regardless of opening.
        tip[2] -= .035 * np.linalg.norm(ga.from_pose(pose)[2, :2])
    require(np.isfinite(pose).all() and min(pose[2], tip[2]) > 0., "回位路径低于台面")
    if tip[0] >= obs.LOW_TIP_X_M and tip[2] < rack_floor_m:
        raise obs.OutsideStartupSpace(
            f"回位路径可能扫过试管，指尖高度 {tip[2]*1000:.3f} mm，"
            f"需要至少 {rack_floor_m*1000:.3f} mm，还差 {(rack_floor_m-tip[2])*1000:.3g} mm。"
            "请先核实夹爪与试管状态。")


def _check_leg(cfg, model, before, goal, floor, profile):
    for angles in obs.movej_samples(cfg, before, goal):
        check_clearance(model.fk(angles), floor, profile)


def _targets(cfg, model, q, goal, floor, profile):
    # Keep the full proportional path. Only independent early joint completion
    # can be changed by stopping at the joint-space midpoint.
    linear, independent = np.split(obs.movej_samples(cfg, q, goal), 2)
    for angles in linear:
        check_clearance(model.fk(angles), floor, profile)
    try:
        for angles in independent:
            check_clearance(model.fk(angles), floor, profile)
    except obs.OutsideStartupSpace:
        if not profile.get("grid_startup"):
            raise
        middle = (q + goal) / 2
        legacy.joint_guard(cfg, middle)
        _check_leg(cfg, model, q, middle, floor, profile)
        _check_leg(cfg, model, middle, goal, floor, profile)
        return [middle, goal]
    return [goal]


def plan(cfg, state: tuple, profile: dict) -> dict:
    """Check the complete entry before enabling, including any empty-jaw adjustment."""
    model = ga.PiperModel(cfg)
    grid_startup = profile.get("grid_startup", False)
    check_state(cfg, model, state, check_width=not grid_startup)
    p, q, width = state
    obs.check_start_joints(cfg, q)
    inspection_tip_z = SERVO_Z_M - ga.TIP[2]
    jaw = {}
    if profile.get("after_press"):
        require(abs(width - obs.NARROW_M) <= profile["width_tol_m"], "按压后空爪复位状态已改变")
    elif grid_startup:
        # Do not close wide fingers around a tube at inspection height.
        for pose in (p, model.fk(q)):
            check_clearance(pose, inspection_tip_z - TOL, profile, adjust_jaw=True)
        jaw["jaw_target_m"] = obs.NARROW_M
    planned_width = jaw.get("jaw_target_m", width)
    goal = np.array(cfg["survey_seed"]["joint_rad"])
    legacy.joint_guard(cfg, goal)
    ga.verify_start(cfg, model.fk(goal), goal, planned_width)
    try:
        ga.verify_start(cfg, p, q, planned_width)
    except ValueError:
        if np.array_equal(q, goal):
            raise
    else:
        ga.guard_pose(p, True)
        return dict(kind="at_obs3", targets=[], speed_percent=0, **jaw)

    # From the base, clear the rack before extending. An empty tool already
    # above a tube may leave the inspection plane, but must not dip into it.
    tip = _tip(p, profile)
    floor = obs.TIP_CLEARANCE_M
    if not grid_startup and tip[0] >= obs.LOW_TIP_X_M:
        held_band = profile["width_tol_m"]
        require(abs(width-profile["held_width_m"]) > held_band,
                f"当前夹爪开度 {1000*width:.2f} mm 接近持管开度，请核实并处理试管后再启动")
    if tip[0] >= obs.LOW_TIP_X_M:
        floor = min(floor, max(inspection_tip_z, tip[2]) - TOL)
    check_clearance(p, floor, profile)
    targets = _targets(cfg, model, q, goal, floor, profile)
    kind = "direct_obs3" if len(targets) == 1 else "split_obs3"
    return dict(kind=kind, targets=targets, speed_percent=obs.OBS_SPEED,
                rack_floor_m=floor, collision_certified=False, **jaw)


def recheck(cfg, rig, device, link: dict, start: tuple, profile: dict, entry: dict) -> tuple:
    """Reject a changed departure or an unplanned jaw/arm command."""
    current = legacy.read_state(rig, device)
    legacy.unchanged(start, current, check_width="jaw_target_m" not in entry)
    route = plan(cfg, current, profile)
    require(route["kind"] == entry["kind"] and route.get("jaw_target_m") == entry.get("jaw_target_m")
            and binding() == link, "启动姿态、夹爪开度或 CAN 已改变")
    rig.check()
    return current, route


def enable(cfg, rig, device) -> None:
    """Enable without a controller reset or jaw command."""
    driver = device.arm.driver
    driver.prepare_gripper(speed_percent=obs.OBS_SPEED, payload_level=cfg["arm"]["payload"],
                           reset_controller=False)
    driver._recording_check = rig.check


def execute(cfg, rig, device, link: dict, start: tuple, profile: dict, out: Path, entry: dict) -> tuple:
    """Recheck after enabling, then supervise every command without motion retries."""
    current, route = recheck(cfg, rig, device, link, start, profile, entry)
    ga.save(out / "enabled_plan.json", route)
    model = ga.PiperModel(cfg)
    driver = device.arm.driver
    if profile.get("grid_startup"):
        rig.check()
        device.guard.raise_if_failed()
        # A previous pick-only run may still be holding a tube. Use contact
        # feedback, independent of the initial opening, before changing it.
        jaw = driver.gripper.get_gripper_status()
        stamp = _feedback_stamp(jaw)
        require(stamp is not None and -.02 <= time.time()-stamp <= .25, "回位前夹爪反馈过期")
        effort = getattr(jaw.msg, "force", None)
        require(effort is not None and abs(effort) < CONTACT_MIN_N,
                "未确认空爪，夹爪有接触力或力反馈无效，请核实持管状态")
    if "jaw_target_m" in route:
        target = route["jaw_target_m"]
        force = device.settings["gripper_force_n"]
        tolerance = device.settings["gripper_tolerance_m"]
        require(force == 1. and tolerance == .001, "Unexpected V4 jaw settings")
        device.arm.move_gripper(target, force, tolerance_m=tolerance)
        driver.wait_for_gripper_still(target, tolerance_m=tolerance)
        current = legacy.read_state(rig, device)
        require(abs(current[2] - target) <= tolerance, "回位前空爪未到达 10 mm，请核实夹爪状态")
        legacy.unchanged((start[0], start[1], target), current)
        route = plan(cfg, current, profile)
        require(route["kind"] == entry["kind"] and binding() == link, "调爪后回位路径或 CAN 已改变")
        ga.save(out / "after_jaw.json", dict(state=describe(cfg, current, profile), plan=route))
        print(f"空爪已调至 {current[2]*1000:.2f} mm。", flush=True)
        if not route["targets"]:
            ready = legacy.start_sample(rig, device, cfg)
            legacy.unchanged(current, ready)
            return ready

    travel_width = current[2] if "jaw_target_m" in entry else start[2]
    floor = route["rack_floor_m"]

    def validate(pos, angles, width):
        require(-.001 <= width <= .012 and abs(width-travel_width) <= .0015, "Jaw moved on OBS3 approach")
        obs.check_joint_feedback(cfg, angles, current[1], goal, first=i == 0)
        check_clearance(pos, floor, profile)
        check_clearance(model.fk(angles), floor, profile)

    with StreamLog(out / "approach.jsonl") as log:
        def progress():
            rig.check()
            device.guard.raise_if_failed()
            tcp, joint = driver.robot.get_tcp_pose(), driver.robot.get_joint_angles()
            jaw = driver.gripper.get_gripper_status()
            now = time.time()
            for msg in (tcp, joint, jaw):
                stamp = _feedback_stamp(msg)
                require(stamp is not None and -.02 <= now-stamp <= .25, "回位期间反馈过期")
            pos, angles = _message_values(tcp, "tcp"), _message_values(joint, "joint")
            width = float(jaw.msg.value)
            log.write(ga.encode(dict(t=time.monotonic(), tcp=pos, q=angles, width_m=width)) + "\n")
            validate(pos, angles, width)

        for i, goal in enumerate(route["targets"]):
            if i:
                current = legacy.read_state(rig, device)
                legacy.unchanged(ready, current)
                legacy.joint_guard(cfg, current[1])
                _check_leg(cfg, model, current[1], goal, floor, profile)
                require(binding() == link, "回位途中 CAN 已改变")
            log.write(ga.encode(dict(t=time.monotonic(), goal=goal, speed_percent=obs.OBS_SPEED))+"\n")
            log.flush()
            progress()
            device.moving = True
            device.arm.move_joint(goal, obs.OBS_SPEED, progress_callback=progress)
            driver.wait_for_joints_still()
            if i == len(route["targets"]) - 1:
                ready = legacy.start_sample(rig, device, cfg)
            else:
                ready = legacy.read_state(rig, device)
                legacy.joint_guard(cfg, ready[1])
                require(max(abs(ready[1]-goal)) <= cfg["arm"]["joint_tolerance_rad"],
                        "分段回位中间点未到位")
            check_state(cfg, model, ready)
            validate(*ready)
            require(binding() == link, "Tube arm changed during OBS3 entry")
            rig.check()
            device.guard.raise_if_failed()
            device.moving = False
    print("已核实观察位 3 到位、静止且回位途中夹爪开度未变。", flush=True)
    return ready
