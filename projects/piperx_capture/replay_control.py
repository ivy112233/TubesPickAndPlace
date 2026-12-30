"""Feedback-gated trajectory player shared by the simulated and B-arm transports."""
from dataclasses import dataclass
import json

import h5py
import numpy as np

from .replay_plan import STABLE_NS, STEP
from .reset import GRASP_FORCE_THRESHOLD_N, LEAD
from .signals import NS

TRACE = np.dtype([
    ("sample_mono_ns", "<i8"), ("grip_ready_ns", "<i8"), ("step", "<i8"), ("source_ns", "<i8"),
    ("q_rad", "<f8", (6,)), ("gap_mm", "<f8"), ("hold_n", "<f8"),
    ("actual_rad", "<f8", (6,)), ("actual_mm", "<f8"), ("actual_n", "<f8"),
    ("joint_begin_ns", "<i8"), ("joint_end_ns", "<i8"),
    ("grip_begin_ns", "<i8"), ("grip_end_ns", "<i8"), ("drive_n", "<f8"),
    ("phase", "S16"),
])


@dataclass
class State:
    q: np.ndarray
    gap: float
    force: float
    stamp: int  # time at which the last gripper packet became available


def force_ok(observed, target):
    return (observed < -GRASP_FORCE_THRESHOLD_N
            and abs(observed-target) <= max(.05, .20*abs(target)))


def play(plan, port, log):
    """Sample before dispatch. On a tracking delay freeze source time; never burst to catch up."""
    i, n = 0, len(plan.q)
    start = last_step = port.now()
    last_tick = stable = None
    verified = False
    pending, releasing = False, 0.
    opening_base = None
    drive, last_adjust, last_gap = .8, start, plan.gap[0]
    changes = {e["step"] for e in plan.events}
    while True:
        s = port.read()
        now = port.now()
        if last_tick is not None and now-last_tick > 3*STEP:
            raise TimeoutError("回放控制循环超时")
        last_tick = now
        if (not 0 <= now-s.stamp <= 100_000_000 or not np.isfinite(np.r_[s.q,s.gap,s.force]).all()
                or not -2 <= s.gap <= 92):
            raise ValueError("反馈无效或夹爪反馈过期")
        err = np.max(abs(s.q-plan.q[i]))
        width_err = abs(s.gap-plan.gap[i])
        if plan.reference and (width_err > 1.5 or abs(s.force) >= GRASP_FORCE_THRESHOLD_N):
            raise ValueError("D455 空爪回放期间开度变化或检测到接触")
        target = plan.contact[i]
        if err > (.005 if i == 0 else .04) or width_err > (1.5 if i == 0 else 4.):
            raise ValueError("起点不一致或关节、夹爪跟随误差过大")
        if now-last_step > 3*NS:
            raise TimeoutError(f"第 {i} 步未确认关节、开度或夹持力")
        if target and verified and (not force_ok(s.force, target) or width_err > 1.5):
            raise ValueError("持盒中力反馈或开度偏离示教，停止推进")
        if releasing and not force_ok(s.force, releasing):
            raise ValueError("发出松爪指令前已失去夹持")
        final = i == n-1
        settling = i == 0 or final or (target and not verified)
        precise = (settling or i+1 in changes or
                   (not final and not plan.contact[i+1] and abs(plan.gap[i+1]-last_gap) >= .2))
        ready = err <= (.005 if precise else LEAD) and width_err <= (1.5 if target else 1.)
        if opening_base is not None:
            if s.gap >= opening_base+.5 and s.force > -GRASP_FORCE_THRESHOLD_N:
                opening_base = None
            elif (plan.gap[i] >= opening_base+1. or final or
                  plan.contact[i+1] or plan.gap[i+1] < plan.gap[i]-.2):
                if now-last_step > 500_000_000:
                    raise ValueError("松爪后未确认开度增大与夹持解除")
                ready = False
        adjust = dispatch = False
        if pending:
            # Wait for measured arrival at the event pose, not just the previous pose.
            ready = False
            dispatch = err <= .005
            pending = not dispatch
        elif settling:
            # Never re-close an object already held at the start.
            if ready and (not target or (s.stamp > last_adjust and force_ok(s.force, target))):
                if stable is None:
                    stable = s.stamp
                ready = s.stamp-stable >= STABLE_NS
                if ready and target:
                    verified = True
            else:
                stable = None
                if (target and i and not verified and err <= .005 and width_err <= 1.5
                        and s.stamp-last_adjust >= 100_000_000):
                    # The SDK takes non-negative effort. Tune only while stopped, never
                    # squeeze past the recorded width. No blind escalation on lost contact.
                    if s.force >= -GRASP_FORCE_THRESHOLD_N:
                        if now-last_step > 500_000_000:
                            raise ValueError("再次夹取未检测到接触")
                    elif abs(s.force) > 1.5*abs(target)+.05:
                        raise ValueError("夹持反馈明显超出示教值")
                    else:
                        new = float(np.clip(drive + (.05 if s.force > target else -.05), .2, 1.))
                        adjust, drive = new != drive, new
                ready = False
        if final and ready:
            if releasing:
                raise ValueError("未达到有效松爪开度")
            return
        command = ready and not final
        if command:
            prev = target
            i += 1
            last_step, stable = now, None
            target = plan.contact[i]
            if not target:
                verified = False
                if prev:
                    releasing, last_gap = prev, s.gap
            entry = bool(target and not prev)
            if entry:
                drive = .8
            move_grip = entry or (not target and (abs(plan.gap[i]-last_gap) >= .2
                         or (i == n-1 and abs(plan.gap[i]-last_gap) > .01)))
            if move_grip and not target:
                drive = 1. if plan.gap[i] > last_gap else .8
            if entry and releasing:
                raise ValueError("未松爪即出现新的夹持目标")
            if releasing:
                # A drift in the source hold must not command an extra squeeze at release.
                move_grip = plan.gap[i] >= last_gap+.2
            if entry or (releasing and move_grip):
                pending, move_grip = True, False
        else:
            move_grip = adjust or dispatch
        row = np.zeros((), dtype=TRACE)
        log.append(row)
        row["sample_mono_ns"], row["grip_ready_ns"] = now, s.stamp
        row["step"], row["source_ns"] = i, plan.time_ns[i]
        row["q_rad"], row["gap_mm"], row["hold_n"] = plan.q[i], plan.gap[i], target
        row["actual_rad"], row["actual_mm"], row["actual_n"] = s.q, s.gap, s.force
        row["phase"] = ("adjust" if adjust else "engage" if dispatch and target else
                        "release" if dispatch else "wait" if not command else
                        "carry" if target else "open" if plan.gap[i] > last_gap else
                        "close" if plan.gap[i] < last_gap else "track")
        for k in ("joint_begin_ns","joint_end_ns","grip_begin_ns","grip_end_ns"):
            row[k] = -1
        if command:
            row["joint_begin_ns"] = port.now()
            port.joints(plan.q[i])
            row["joint_end_ns"] = port.now()
        if move_grip:
            if plan.reference:
                raise RuntimeError("D455 参考回放禁止夹爪指令")
            if port.now()-now > STEP:
                raise TimeoutError("机械臂指令延迟过大，未发送夹爪指令")
            row["drive_n"], row["grip_begin_ns"] = drive, port.now()
            port.gripper(float(plan.gap[i]), drive)
            last_adjust = port.now()
            row["grip_end_ns"] = last_adjust
            if releasing:
                opening_base = last_gap
            last_gap = plan.gap[i]
            releasing = 0.
        port.wait_until(now+STEP)


def last_command(log, times):
    result = np.full((len(times), 2), -1, dtype=np.int64)
    for col, name in enumerate(("joint_end_ns", "grip_end_ns")):
        rows = np.flatnonzero(log[name] >= 0)
        ix = np.searchsorted(log[name][rows], times, side="right") - 1
        result[ix >= 0, col] = rows[ix[ix >= 0]]
    return result


def finalize(take, plan, log, *, completed, hold=None):
    """Publish only after camera/CAN alignment, command provenance and final hold."""
    path = take.finish("interrupted")
    trace = np.asarray(log, dtype=TRACE)
    with h5py.File(path, "r+") as raw:
        g = raw.create_group("replay")
        g.attrs.update(source=str(plan.source), recording_id=plan.recording_id, source_origin_mono_ns=plan.origin_ns,
                       source_sim=plan.simulated, speed=plan.speed, nominal_step_ns=STEP,
                       events=json.dumps(plan.events), final_hold=json.dumps(hold),
                       columns=json.dumps(["joint", "gripper"]))
        g["ticks"] = trace
        for key in take.cameras:
            g[key] = last_command(trace, raw[key]["timing"]["rx_mono_ns"])
        if "alignment" not in raw:
            if completed:
                raise ValueError("回放未生成有效同步时间轴")
            return
        sync = raw["alignment"]
        g["grid"] = last_command(trace, sync["time_mono_ns"][:])
        if not completed:
            return
        issued = trace["joint_end_ns"] >= 0
        if not np.array_equal(trace["step"][issued], np.arange(1, len(plan.q))):
            raise ValueError("关节回放未完整执行")
        if not raw.attrs["sim"] and not (hold or {}).get("confirmed"):
            raise ValueError("未确认最终保持")
        first, last = trace["joint_begin_ns"][issued][0], trace["joint_end_ns"][issued][-1]
        if sync["time_mono_ns"][0] > first or sync["time_mono_ns"][-1] < last:
            raise ValueError("采集时间未覆盖完整轨迹")
        def stats(values):
            return [round(float(x), 4) for x in np.percentile(values, [50,95,100])]
        events = []
        origin = trace["sample_mono_ns"][0]
        grip = raw["feedback/0x2A8"][:]
        grip_tx = np.flatnonzero(trace["grip_end_ns"] >= 0)
        for event in plan.events:
            step = event["step"]
            j = int(np.searchsorted(trace["step"], step))
            info = dict(event, elapsed_s=round(float(trace["sample_mono_ns"][j]-origin)/NS, 4))
            if event["kind"] == "hold":
                # The sample before the next dispatched step is the one that passed the gate.
                resume = int(np.searchsorted(trace["step"], step, side="right"))
                if resume < len(trace):
                    info.update(confirmed_s=float(trace["sample_mono_ns"][resume]-origin)/NS,
                                confirmed_n=float(trace["actual_n"][resume]),
                                confirmed_mm=float(trace["actual_mm"][resume]))
            if event["kind"] == "release":
                stop = next((e["step"] for e in plan.events if e["step"] > step
                             and e["kind"] in ("hold","close")), len(plan.q))
                k = np.searchsorted(trace["step"], stop)
                candidates = grip_tx[(grip_tx >= j) & (grip_tx < k) &
                                     (trace["gap_mm"][grip_tx] > plan.gap[step-1])]
                if len(candidates):
                    tx = trace["grip_end_ns"][candidates[0]]
                    info["open_sent_s"] = float(tx-origin)/NS
                    deadline = trace["sample_mono_ns"][k] if k < len(trace) else grip["rx_mono_ns"][-1]
                    motion = np.flatnonzero((grip["rx_mono_ns"] >= tx) & (grip["rx_mono_ns"] <= deadline) &
                                            (grip["gap_m"]*1000 >= plan.gap[step-1]+.5))
                    if len(motion):
                        info["opened_0_5mm_s"] = float(grip["rx_mono_ns"][motion[0]]-origin)/NS
            events.append(info)
        report = dict(sim=bool(raw.attrs["sim"]), source=str(plan.source),
                      kind=raw.attrs["capture_kind"], fixed_gap_mm=float(plan.gap[0]) if plan.reference else None,
                      source_s=plan.time_ns[-1]/NS, elapsed_s=(trace["sample_mono_ns"][-1]-
                      trace["sample_mono_ns"][0])/NS, ticks=len(trace), steps=int(issued.sum()),
                      grip_writes=int((trace["grip_end_ns"] >= 0).sum()),
                      adjustments=int((trace["phase"] == b"adjust").sum()),
                      frames={k: len(raw[k]["timing"]) for k in take.cameras},
                      frame_gaps={k:int(np.maximum(np.diff(raw[k]["frame_number"][:])-1,0).sum())
                                  for k in take.cameras},
                      repeats=sync["frame_reused"][:].sum(axis=0).tolist(),
                      camera_span_ms_p50_p95_max=stats(sync["camera_span_ns"][:]/1e6),
                      vision_robot_span_ms_p50_p95_max=stats(sync["vision_robot_span_ns"][:]/1e6),
                      events=events)
        raw.flush()
        with (path.parent/"report.json").open("x") as out:
            json.dump(report, out, indent=2, ensure_ascii=False)
        raw.attrs["outcome"] = "replay_complete"
        return report
