"""P17 station binding. Keep the V5 preflight, release and press sequence intact."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ppo.policy_io import ga, require
from tube_sorting.common.recording.motor_telemetry import InsertionTelemetry
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow import central_auto, central_insert as insert
from v5_dual.placement import prepare, release

from . import shallow


def descend(io, engine, ctx: dict, start, out: Path):
    first = len(io.evidence.samples)
    try:
        return insert._move(io.dev, engine, ctx, start, insert.RELEASE_Z_M, ctx["held_width"],
                            shallow.DescentFeedback(io), "down_01", out)
    except shallow.ForceDip:
        # The driver propagates this exact class only after a successful hold request.
        # A failed hold is a separate RuntimeError and stays on the station abort path.
        pass
    return shallow.automatic_remainder(io, engine, ctx, start, first, out)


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
    print(f"[P17] 浅插 {io.reg.pair[1]}，法兰 Z {1000 * insert.RELEASE_Z_M:g} mm", flush=True)
    current = descend(io, engine, ctx, current, out)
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
    print("[P17] 松爪 → 上撤 → 闭爪 → 竖直按压", flush=True)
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
