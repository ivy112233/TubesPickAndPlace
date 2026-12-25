"""Explicit, optional V4 post-process. Grid02 has no learned press action."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .policy_io import (GRIP, OPEN_WIDTH_M, RELEASE_WIDTH_M, TIP, Reading, Registration,
                        ga, require, tool_xyz)
from .slots import locations
from tube_sorting.common.kinematics.kinematics import vertical_pose
from tube_sorting.common.workflow import central_auto, central_insert as insert
from tube_sorting.common.workflow.types import RobotSnapshot


def check_plans(cfg, survey, reg: Registration, profile: dict, release: Reading, out=None) -> dict:
    arm = cfg["arm"]
    tol = arm["motion_position_tolerance_m"]
    source, dest = reg.pair
    require(survey.pair == reg.pair and profile["slot"] == dest[1:]
            and profile["rack_batch"]["source"] == source[1:] and profile["rack_batch"]["live_checked"]
            and set(central_auto.insertion_speeds(profile).values()) == {10}
            and insert.PRESS_Z_M == .236 and insert.LIFT_COMMAND_M == .017,
            "Invalid V4 press profile")
    floor = max(GRIP, locations(survey, reg.pair)[1, 2] + TIP[2] + tol)
    require(abs(release.pose[2]-reg.align_m) <= central_auto.VERTICAL_Z_TOL_M
            and floor + tol <= insert.PRESS_Z_M < release.pose[2]
            and np.linalg.norm(tool_xyz(release.pose)[:2] - reg.axis[1]) <= insert.ARRIVAL_M,
            "Press precondition failed at release")
    # V4's original _press_context requires insertion to 243 mm. Keep that
    # contract isolated and plan this stroke from the measured drop height.
    high = float(release.pose[2]) + insert.LIFT_COMMAND_M
    post = dict(slot=profile["slot"], axis=vertical_pose(release.pose), xy=reg.axis[1].copy(), offset=TIP,
               high_target=high, ceiling=high + 1e-12, min_target=insert.PRESS_Z_M,
               floor=floor, pos_tol=tol, angle_tol=arm["motion_orientation_tolerance_rad"],
               joint_tol=arm["joint_tolerance_rad"], width_tol=profile["width_tol_m"],
               automatic=profile, open_width=RELEASE_WIDTH_M, force=1.)
    snap = RobotSnapshot(release.q, release.pose, release.width, release.stamp)
    engine = ga.Transport(ga.PiperModel(cfg), cfg)
    plans = {}
    for name, z in (("lift_after_release", high), ("press_down", insert.PRESS_Z_M), ("retreat", high)):
        leg = insert._plan(engine, snap, post, z)
        require(leg["minimum_joint_limit_margin_rad"] > .008, "Unsafe press branch")
        plans[name] = leg
        snap = replace(snap, tcp_pose=leg["tcp_path"][-1], joint_rad=leg["joint_path"][-1])
    if out is not None:
        ga.save(out / "press_precheck.json", plans)
    post["reference_release_z_m"] = float(release.pose[2])
    return post


def check_height(pose, post) -> None:
    insert._check_axis(pose, post)
    require(pose[2] - post["reference_release_z_m"] >= insert.LIFT_CLEARANCE_M
            and abs(pose[2] - post["high_target"]) <= central_auto.VERTICAL_Z_TOL_M
            and np.linalg.norm(tool_xyz(pose)[:2]-post["xy"]) <= insert.ARRIVAL_M,
            "Insufficient release clearance or lateral shift. Refuse to close")


def execute(io) -> dict:
    """Start at the already withdrawn, verified empty jaw. Never replay release or lift."""
    require(io.press and not io.dry and io.opened and io.report["release_verified"]
            and io.post is not None
            and not io.report.get("press_started"), "Press not armed")
    out = io.rig.out / "post_press"
    out.mkdir()
    device, post, e = io.dev, io.post, io.evidence
    io.check()
    raised = device.snapshot()
    raised = insert._verify(device, raised, post, RELEASE_WIDTH_M)
    check_height(raised.tcp_pose, post)
    central_auto.check_station(e.samples, "retreat", io.profile, open_width_m=RELEASE_WIDTH_M)
    transport = ga.Transport(device.arm, io.rig.config)
    # Validate the exact measured branch in both directions before any closure.
    plan = insert._plan(transport, raised, post, insert.PRESS_Z_M)
    low = replace(raised, tcp_pose=plan["tcp_path"][-1], joint_rad=plan["joint_path"][-1])
    retreat = insert._plan(transport, low, post, post["high_target"])
    for leg in (plan, retreat):
        require(leg["motion"] == "movel" and leg["keep_vertical"] and
                leg["minimum_joint_limit_margin_rad"] > .008, "Unsafe press IK branch")
    ga.save(out / "preflight.json", dict(pair=io.reg.pair, down=plan, retreat=retreat))
    raised = insert._verify(device, raised, post, RELEASE_WIDTH_M)
    check_height(raised.tcp_pose, post)
    io.check()
    io.report["press_started"] = True
    print(f"[V4] {io.reg.pair[1]} · 合空爪，准备按压", flush=True)
    io.record("post_press", phase="close_for_press", target_m=0.)
    device.arm.move_gripper(0., post["force"], tolerance_m=post["width_tol"])
    e.checkpoint("close_for_press", raised.tcp_pose, 0.)
    closed = insert._verify(device, raised, post, 0.)
    check_height(closed.tcp_pose, post)
    io.check()
    io.record("post_press", phase="press_down", target_z_m=insert.PRESS_Z_M)
    print(f"[V4] {io.reg.pair[1]} · 垂直按压至法兰 Z {insert.PRESS_Z_M * 1000:g} mm", flush=True)
    low = insert._move(device, transport, post, closed, insert.PRESS_Z_M, 0., e, "press_down", out)
    io.report["press_executed"] = True
    io.check()
    io.record("post_press", phase="press_retreat", target_z_m=post["high_target"])
    print("[V4] 按压完成，抬升后重新张开夹爪", flush=True)
    high = insert._move(device, transport, post, low, post["high_target"], 0., e, "press_retreat", out)
    check_height(high.tcp_pose, post)
    io.check()
    io.record("post_press", phase="empty_reset", target_m=OPEN_WIDTH_M)
    device.arm.move_gripper(OPEN_WIDTH_M, post["force"], tolerance_m=post["width_tol"])
    insert._wait_for_empty_reset(e, high.tcp_pose, io.profile, io.report)
    reset = insert._verify(device, high, post, OPEN_WIDTH_M)
    check_height(reset.tcp_pose, post)
    io.width = OPEN_WIDTH_M
    io.pair("post_press")
    return dict(press_executed=True, press_target_z_m=insert.PRESS_Z_M, seating_verified=False,
                after_press_pose=reset.tcp_pose, after_press_width_m=reset.gripper_m)
