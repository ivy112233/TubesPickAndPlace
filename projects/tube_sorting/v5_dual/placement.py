"""Live V5 handoff to the workstation's existing vertical insertion and press."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from ppo.control import GRIP, TIP
from ppo.spline import PERIOD
from ppo.policy_io import ga, require
from tube_sorting.common.kinematics.kinematics import vertical_pose
from tube_sorting.common.recording.motor_telemetry import InsertionTelemetry
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow import central_auto, central_insert as insert
from tube_sorting.common.workflow.types import RobotSnapshot


def opening_fraction(k: int) -> float:
    """o3_control.opening_fraction(k, 'R2') and the original smooth_fraction."""
    if 16 < k < 30:
        t = (k - 16) / 14
        k -= 14 * 6. * t * t * (1 - t)**2 * (2*t - 1)
    u = k / 60
    return u * u * (3 - 2*u)


def prepare(cfg, profile: dict, start: RobotSnapshot, xy_m: np.ndarray) -> tuple[dict, dict]:
    """Build the same automatic context as central_insert, from this cycle's survey."""
    arm = cfg["arm"]
    tol = arm["motion_position_tolerance_m"]
    floor = max(GRIP, profile["rack_batch"]["target_grid_m"][2] + TIP[2] + tol)
    entry = profile["release_entry_lower_m"]
    require(floor + tol <= insert.RELEASE_Z_M < entry - tol - central_auto.VERTICAL_Z_TOL_M
            and entry < start.tcp_pose[2], "工位实测净空不支持浅插松爪")
    axis = vertical_pose(start.tcp_pose)
    axis[:2] = xy_m
    ctx = dict(slot=profile["slot"], axis=axis, xy=xy_m, offset=TIP,
               floor=floor, entry_z=entry, min_target=insert.RELEASE_Z_M,
               ceiling=insert.ALIGN_Z_M + profile["clearance_lift_m"] + tol,
               pos_tol=tol, angle_tol=arm["motion_orientation_tolerance_rad"],
               joint_tol=arm["joint_tolerance_rad"], width_tol=profile["width_tol_m"],
               open_width=insert.RELEASE_WIDTH_M, held_width=profile["held_width_m"],
               automatic=profile, force=1.)
    insert._check_axis(start.tcp_pose, ctx)
    planner = ga.Transport(ga.PiperModel(cfg), cfg)
    down = insert._plan(planner, start, ctx, insert.RELEASE_Z_M)
    bottom = replace(start, joint_rad=np.asarray(down["joint_path"][-1]),
                     tcp_pose=np.asarray(down["tcp_path"][-1]))
    up = insert._plan(planner, bottom, ctx, axis[2])
    post = insert._press_context(planner, ctx, bottom)
    return ctx, dict(down=down, up=up, press_z_m=insert.PRESS_Z_M,
                     high_z_m=post["high_target"], axis_m=xy_m)


def release(io, start_m: float, ctx: dict) -> None:
    """Retiming only. Use measured width and the station's release endpoint."""
    io.report["release_attempted"] = True
    request = dict(phase="opening", profile="R2", start_m=start_m,
                   width_m=ctx["open_width"], force_n=ctx["force"])
    io.report["jaw_requests"].append(request)
    io.record("jaw_request", **request)
    issued = time.monotonic()
    for k in range(1, 61):
        wait = issued + PERIOD - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        io.check()
        issued = time.monotonic()
        demand = start_m + (ctx["open_width"] - start_m) * opening_fraction(k)
        measured = io.driver.move_gripper(demand, ctx["force"], ctx["width_tol"])
        io.record("opening", k=k, issued_s=issued, demand_m=demand, width_m=measured)
    io.opened = True
    io.width = ctx["open_width"]


def execute(io, xy_m: np.ndarray) -> None:
    out: Path = io.rig.out / "placement"
    out.mkdir()
    dev, profile, evidence = io.dev, io.profile, io.evidence
    start = dev.snapshot()
    ctx, plan = prepare(io.rig.config, profile, start, xy_m)
    ga.save(out / "precheck.json", plan)
    engine = ga.Transport(dev.arm, io.rig.config)
    width = ctx["held_width"]
    evidence.telemetry = InsertionTelemetry(io.driver.robot)
    current = insert._verify(dev, start, ctx, width)
    evidence.checkpoint("before_insert", current.tcp_pose, width)
    central_auto.check_station(evidence.samples, "before_insert", profile)
    io.check()
    print(f"[V5] 浅插 {io.reg.pair[1]}，法兰 Z {1000 * insert.RELEASE_Z_M:g} mm", flush=True)
    current = insert._move(dev, engine, ctx, current, insert.RELEASE_Z_M, width,
                           evidence, "down_01", out)
    insert._press_context(engine, ctx, current)
    evidence.checkpoint("before_release", current.tcp_pose, width)
    central_auto.check_station(evidence.samples, "before_release", profile)
    current = insert._verify(dev, current, ctx, width)
    endpoint = ctx["axis"].copy()
    endpoint[2] = insert.RELEASE_Z_M
    require(insert._arrived(current.tcp_pose, endpoint, vertical=True, inserting=True)
            and current.tcp_pose[2] < ctx["entry_z"] - ctx["pos_tol"],
            "浅插到位未确认，保持夹持")
    atomic_json(out / "release_started.json", dict(slot=ctx["slot"], before=current))
    print("[V5] 松爪 → 上撤 → 闭爪 → 竖直按压", flush=True)
    release(io, current.gripper_m, ctx)
    evidence.checkpoint("after_release", current.tcp_pose, ctx["open_width"])
    opened = insert._verify(dev, current, ctx, ctx["open_width"])
    central_auto.check_station(evidence.samples, "after_release", profile, open_width_m=ctx["open_width"])
    io.report.update(release_verified=True, release_z_m=opened.tcp_pose[2])
    report = dict(slot=ctx["slot"], seating_verified=False, release_feedback=opened,
                  insertion_telemetry=evidence.telemetry.summary)
    io.check()
    final = insert._press_once(dev, engine, ctx, opened, evidence, report, out)
    io.width = insert.OPEN_WIDTH_M
    io.report.update(press_executed=report["press_executed"], press_target_z_m=report["press_target_z_m"])
    atomic_json(out / "run_report.json", dict(report, final_feedback=final))
