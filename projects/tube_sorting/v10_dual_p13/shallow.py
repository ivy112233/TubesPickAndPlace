"""P12 shallow insertion. The original driver owns the immediate joint hold."""

from __future__ import annotations

from copy import copy
from dataclasses import asdict
from math import isfinite
from time import monotonic

import numpy as np
from ppo.policy_io import require
from tube_sorting.common.recording.central_pick import CONTACT_MIN_N, CONTACT_SAMPLES, WIDTH_BAND_M
from tube_sorting.common.workflow import central_auto, central_insert as insert
from tube_sorting.common.workflow.errors import GripPause


class ForceDip(GripPause):
    """Only a live, signed sub-floor reading can request a stationary review."""


class DescentFeedback:
    """Feed the unchanged insertion callback. Never wait, take pictures or send a command here."""

    def __init__(self, io):
        self.evidence = io.evidence
        self.samples = io.evidence.samples

    def record(self, phase: str, *, target_z_m: float) -> None:
        self.evidence.record(phase, target_z_m=target_z_m)
        row = self.samples[-1]
        force = row["force_n"]
        require(row["fresh"], "浅插反馈时间戳未更新")
        require(force is not None and isfinite(force), "浅插夹持力反馈缺失或无效")
        # Signed range used by ppo.execute.held and central_auto.check_station.
        require(-3. <= force < 0., "浅插夹持力方向异常、为零或超出量程")
        if -force < CONTACT_MIN_N:
            require(phase == "down_01", "剩余浅插再次发生低夹持力，已停止")
            raise ForceDip(f"浅插夹持力 {-force:.3f} N 低于 {CONTACT_MIN_N:.3f} N")


def healthy(row: dict) -> None:
    status = row["motion"]
    require(status["status_fresh"] and status["status_advanced"]
            and status["arm_status"] == status["err_code"] == 0,
            "浅插复核缺少有效机械臂状态或控制器报错")


def check_trigger(io, ctx: dict, start, rows: list[dict]) -> None:
    """The dip interrupted the native callback before its remaining checks. Run them at hold."""
    goal = ctx["axis"].copy()
    goal[2] = insert.RELEASE_Z_M
    best = start.tcp_pose[2]
    monitor = insert._InsertionMonitor(best, goal, io.rig.config["arm"]["motion_stable_delta_m"])
    for row in rows:
        z = row["flange_pose"][2]
        require(insert.RELEASE_Z_M - insert.ARRIVAL_M <= z <= best + insert.ARRIVAL_M,
                "浅插高度越界或发生反向位移")
        best = min(best, z)
        monitor.observe(row)
    trigger = rows[-1]
    insert._check_axis(trigger["flange_pose"], ctx)
    healthy(trigger)
    require(monitor.started and trigger["motion"]["motion_status"] == 1,
            "触发时无法确认正在下降，停止浅插")
    # ForceGrip also checks the actual held width via the common station profile.
    io.grip.check_margin(trigger)
    before = io.evidence.samples[-len(rows)-1]
    require(abs(trigger["width_m"] - before["width_m"]) <= WIDTH_BAND_M,
            "浅插低力伴随开度变化，停止")


def contact_check(io, name: str, width: float) -> dict:
    rows = io.evidence.samples[-CONTACT_SAMPLES:]
    central_auto.check_station(rows, name, io.profile)
    for row in rows:
        require(-row["force_n"] >= CONTACT_MIN_N, "浅插停稳后夹持力仍低于下限")
        io.grip.check_margin(row)
    widths = [width] + [r["width_m"] for r in rows]
    require(max(widths) - min(widths) <= WIDTH_BAND_M, "浅插复核开度变化超出原稳定范围")
    # Reuse the station's actual grasp floor and upper effort / minimum opening tests.
    # Keep the historical min_width_review under grip_control untouched.
    contact = copy(io.grip)
    contact.log = {}
    contact.record_hold(name)
    return contact.log[name]


def check_window(io, ctx: dict, name: str, reference, after: dict, width: float) -> dict:
    """Only new stationary feedback counts. No pre-hold sample or moving median can clear a dip."""
    state = contact_check(io, name, width)
    rows = io.evidence.samples[-CONTACT_SAMPLES:]
    previous = after
    for row in rows:
        healthy(row)
        require(all(row[key] > previous[key] for key in
                    ("captured_at", "gripper_source_s", "tcp_source_s")), "浅插复核反馈重复或倒退")
        previous = row
        insert._check_axis(row["flange_pose"], ctx)
        shift = np.linalg.norm(np.asarray(row["flange_pose"][:3]) - reference.tcp_pose[:3])
        require(shift <= io.rig.config["arm"]["motion_stable_delta_m"], "浅插复核时位置发生变化")
    return state


def new_window(io, ctx: dict, name: str, held, width: float) -> dict:
    boundary = dict(captured_at=monotonic(), tcp_source_s=io.old_stamps["tcp"],
                    gripper_source_s=io.old_stamps["grip"])
    io.evidence.checkpoint(name, held.tcp_pose, ctx["held_width"])
    return check_window(io, ctx, name, held, boundary, width)


def watch(io, anchor, width: float) -> None:
    """Read only, under the existing stream, pose, watchdog and cancellation checks."""
    current = io.stationary(anchor)
    require(-current.force >= CONTACT_MIN_N, "浅插复核期间再次低于夹持力下限")
    require(abs(current.width - width) <= WIDTH_BAND_M, "浅插复核期间开度变化超限")


def at_hold(io, ctx: dict, start, first: int, out):
    """Entered only for the driver's typed hold acknowledgement, never for a failed hold."""
    evidence = io.evidence
    rows = evidence.samples[first:]
    trigger = rows[-1]
    audit = io.report["insert_review"] = dict(
        state="hold_requested", trigger=trigger, slot=ctx["slot"], floor_n=CONTACT_MIN_N,
        samples_required=CONTACT_SAMPLES, mode="automatic", resumed=False,
    )
    # Preserve the interrupted segment separately from any later, terminal motion fault.
    (out / "motion_failure.json").rename(out / "hold_trigger.json")
    io.check()
    check_trigger(io, ctx, start, rows)
    io.record("insert_hold", **audit)
    evidence.record("insert_brake", wait_fresh=True)
    brake = evidence.samples[-1]
    audit["brake"] = brake
    healthy(brake)
    insert._check_axis(brake["flange_pose"], ctx)
    io.grip.check_margin(brake)
    require(-brake["force_n"] >= CONTACT_MIN_N, "保持后首条夹持力仍低，停止浅插")
    require(abs(brake["width_m"] - trigger["width_m"]) <= WIDTH_BAND_M,
            "保持期间夹爪开度发生变化")
    # Never infer rest from the requested hold angle or from the last moving frame.
    proof = io.driver.wait_for_tcp_still()
    io.check()
    width = ctx["held_width"]
    held = io.dev.verify_pose(trigger["flange_pose"], width)
    held = insert._verify(io.dev, held, ctx, width)
    limit = io.rig.config["arm"]["motion_stable_delta_m"]
    require(np.linalg.norm(proof[:3] - held.tcp_pose[:3]) <= limit, "保持后末端再次移动")
    anchor = io.read()
    require(-anchor.force >= CONTACT_MIN_N and abs(anchor.width - trigger["width_m"]) <= WIDTH_BAND_M,
            "停稳后夹持反馈异常")
    watch(io, anchor, trigger["width_m"])
    audit.update(state="stationary", still_pose=proof, held=asdict(held))
    io.photo("insert_hold", anchor)
    audit["paired_capture"] = "insert_hold"
    io.record("insert_still", flange_z_m=float(held.tcp_pose[2]), width_m=held.gripper_m)
    # Same binding and version checks as at the original shallow-insertion prompt.
    io.verify_binding()
    stable = new_window(io, ctx, "insert_hold", held, trigger["width_m"])
    watch(io, anchor, trigger["width_m"])
    audit.update(state="feedback_passed", contact=stable, fresh_count=CONTACT_SAMPLES)
    io.record("insert_feedback", held_z_m=float(held.tcp_pose[2]), **stable)
    return held, anchor, audit


def remaining_axis(ctx: dict, start, held, trigger: dict) -> dict:
    """Retain the original rack axis for checks and aim only down from measured XY."""
    pose = held.tcp_pose
    insert._check_axis(pose, ctx)
    require(insert.RELEASE_Z_M < pose[2] < start.tcp_pose[2]
            and not insert._release_z_ok(pose[2])
            and pose[2] <= trigger["flange_pose"][2] + insert.ARRIVAL_M,
            "浅插没有可确认的剩余下降行程，保持夹持")
    endpoint = ctx["axis"].copy()
    endpoint[2] = insert.RELEASE_Z_M
    projected = pose.copy()
    projected[2] = insert.RELEASE_Z_M
    require(insert._arrived(projected, endpoint, vertical=True, inserting=True),
            "当前水平位置不支持原位竖直续插，不做横移")
    axis = ctx["axis"].copy()
    axis[:2] = pose[:2]
    return dict(ctx, axis=axis)


def automatic_remainder(io, engine, ctx: dict, start, first: int, out):
    """At most one resumption in the same authorized insertion. No restart or extra jaw action."""
    held, anchor, audit = at_hold(io, ctx, start, first, out)
    trigger = audit["trigger"]
    current = insert._verify(io.dev, held, ctx, ctx["held_width"])
    remainder = remaining_axis(ctx, start, current, trigger)
    watch(io, anchor, trigger["width_m"])
    io.record("insert_continue", slot=ctx["slot"], start=current.tcp_pose,
              target_z_m=insert.RELEASE_Z_M, **audit["contact"])
    io.check()
    audit.update(state="remaining_requested", start=asdict(current))
    # Outside the first try block. A second dip or any other fault ends the order.
    result = insert._move(io.dev, engine, remainder, current, insert.RELEASE_Z_M,
                          ctx["held_width"], DescentFeedback(io), "down_02", out)
    audit.update(state="descent_complete", resumed=True)
    return result
