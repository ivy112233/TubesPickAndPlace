"""Explicit, optional V4 post-process. Grid02 has no learned press action."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .policy_io import (GRIP, OPEN_WIDTH_M, RELEASE_WIDTH_M, TIP, Reading, Registration,
                        ga, require, tool_xyz)
from .slots import locations
from tube_sorting.common.hardware.piper_driver import TCPArrivalTimeout
from tube_sorting.common.kinematics.kinematics import vertical_pose
from tube_sorting.common.workflow import central_auto, central_insert as insert
from tube_sorting.common.workflow.types import RobotSnapshot


def press_context(cfg, survey, reg: Registration, profile: dict, release: Reading) -> dict:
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
    return dict(slot=profile["slot"], axis=vertical_pose(release.pose), xy=reg.axis[1].copy(), offset=TIP,
                reference_release_z_m=float(release.pose[2]),
                high_target=high, ceiling=high + 1e-12, min_target=insert.PRESS_Z_M,
                floor=floor, pos_tol=tol, angle_tol=arm["motion_orientation_tolerance_rad"],
                joint_tol=arm["joint_tolerance_rad"], width_tol=profile["width_tol_m"],
                automatic=profile, open_width=RELEASE_WIDTH_M, force=1.)


def check_plans(cfg, survey, reg: Registration, profile: dict, release: Reading, out=None) -> dict:
    post = press_context(cfg, survey, reg, profile, release)
    high = post["high_target"]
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
    return post


def check_height(pose, post) -> None:
    insert._check_axis(pose, post)
    require(pose[2] - post["reference_release_z_m"] >= insert.LIFT_CLEARANCE_M
            and abs(pose[2] - post["high_target"]) <= central_auto.VERTICAL_Z_TOL_M
            and np.linalg.norm(tool_xyz(pose)[:2]-post["xy"]) <= insert.ARRIVAL_M,
            "Insufficient release clearance or lateral shift. Refuse to close")


def _review_press(io, transport, post, goal, out):
    """Cancel the outstanding descent before offering a vertical retreat only."""
    device = io.dev
    io.check()
    hold = device.hold()
    require(hold.get("requested"), "按压超时后无法请求保持")
    device.arm.driver.wait_for_joints_still()
    io.width = 0.  # The empty jaws were closed for pressing.
    reference = io.read()

    def check():
        now = io.stationary(reference)
        status = device.arm.driver.robot.get_arm_status()
        require(status is not None and status.msg.motion_status == 0, "按压复核期间机械臂未停稳")
        insert._check_axis(now.pose, post)
        require(now.pose[2] >= goal[2] and np.linalg.norm(now.pose[:3] - goal[:3]) <= post["pos_tol"]
                and np.linalg.norm(tool_xyz(now.pose)[:2] - post["xy"]) <= insert.ARRIVAL_M,
                "按压超时位姿超出复核范围，停止")

    check()
    review = dict(hold=hold, target_z_m=goal[2], actual_z_m=reference.pose[2],
                  position_error_m=np.linalg.norm(reference.pose[:3] - goal[:3]))
    io.report["press_review"] = review
    io.record("press_review", **review)
    require(io.rig.review_press(check, goal[2], reference.pose[2]), "未确认试管落座")
    check()
    low = device.verify_pose(goal, 0.)
    insert._check_axis(low.tcp_pose, post)
    # Re-plan upwards at the measured XY, never aim back at the nominal low point.
    retreat = dict(post, axis=vertical_pose(low.tcp_pose))
    leg = insert._plan(transport, low, retreat, post["high_target"])
    require(low.tcp_pose[2] < post["high_target"] and leg["motion"] == "movel"
            and leg["keep_vertical"] and leg["minimum_joint_limit_margin_rad"] > .008,
            "人工复核后撤离路径未通过")
    ga.save(out / "review_retreat.json", leg)
    check()
    io.report["operator_confirmed_seated"] = True
    io.record("post_press", phase="operator_confirmed_seated", actual_z_m=low.tcp_pose[2])
    return low, retreat


def _review_reset(io, high, post) -> None:
    """Review only a completed retreat. Never repeat a motion or jaw command."""
    io.report["reset_review"] = io.report.pop("empty_reset")
    io.check()
    require(io.dev.hold().get("requested"), "空爪复位复核前无法请求保持")
    io.dev.arm.driver.wait_for_joints_still()
    reference = io.read()
    require(reference.force is not None and np.isfinite(reference.force), "复位复核时夹爪力反馈无效")

    def check():
        now = io.stationary(reference)
        check_height(now.pose, post)
        require(now.force is not None and np.isfinite(now.force), "复位复核时夹爪力反馈无效")

    check()
    require(io.rig.review_reset(check, reference.width, reference.force), "未确认抓放完成")
    check()
    io.report["operator_confirmed_reset"] = True
    insert._wait_for_empty_reset(io.evidence, high.tcp_pose, io.profile, io.report, name="reset_review")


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
    timeout_s = io.rig.config["arm"]["motion_timeout_s"]
    io.record("post_press", phase="press_down", target_z_m=insert.PRESS_Z_M, timeout_s=timeout_s)
    print(f"[V4] {io.reg.pair[1]} · 垂直按压至法兰 Z {insert.PRESS_Z_M * 1000:g} mm，"
          f"最多等待 {timeout_s:g} 秒", flush=True)
    try:
        low = insert._move(device, transport, post, closed, insert.PRESS_Z_M, 0., e, "press_down", out,
                           timeout_s=timeout_s)
    except TCPArrivalTimeout:
        if not getattr(io.rig, "review_press", None):
            raise
        low, post = _review_press(io, transport, post, np.asarray(plan["tcp_path"][-1]), out)
        print("[V4] 人工确认已落座，按压未自动到位，仅执行撤离。", flush=True)
    else:
        io.report["press_executed"] = True
    io.check()
    io.record("post_press", phase="press_retreat", target_z_m=post["high_target"])
    print("[V4] 垂直撤离，抬升后重新张开夹爪", flush=True)
    high = insert._move(device, transport, post, low, post["high_target"], 0., e, "press_retreat", out)
    check_height(high.tcp_pose, post)
    io.check()
    io.record("post_press", phase="empty_reset", target_m=OPEN_WIDTH_M)
    device.arm.move_gripper(OPEN_WIDTH_M, post["force"], tolerance_m=post["width_tol"])
    io.width = OPEN_WIDTH_M
    try:
        insert._wait_for_empty_reset(e, high.tcp_pose, io.profile, io.report)
    except insert.EmptyResetTimeout:
        if not getattr(io.rig, "review_reset", None):
            raise
        _review_reset(io, high, post)
    reset = insert._verify(device, high, post, OPEN_WIDTH_M)
    check_height(reset.tcp_pose, post)
    io.report["press_retracted"] = True
    return dict(press_executed=io.report["press_executed"], press_target_z_m=insert.PRESS_Z_M,
                operator_confirmed_reset=io.report.get("operator_confirmed_reset", False),
                operator_confirmed_seated=io.report.get("operator_confirmed_seated", False),
                press_retracted=True, seating_verified=False,
                after_press_pose=reset.tcp_pose, after_press_width_m=reset.gripper_m)
