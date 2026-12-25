"""Offline only. Simulate a spring/damper hand acting at the midpoint of the R4 rings.
All parameters of this hand, friction, inertia, and transmission are assumptions.
No inverse kinematic target or test command is ever sent to hardware.
"""

from math import sin, cos, asin, pi
import csv
import numpy as np
import mujoco as mj
from simulate import plant, quant, example
from bench import POSES
from guide import Guide, Guard, Model, ROOT


def hand_offset(model, gap):
    a = asin((36 + gap * 500) / 112)
    return (
        model.gpos
        + model.grot
        @ np.array([-54 - 66 * cos(a) - 9.35 * sin(a), 2 * sin(a) - 0.65 * cos(a), 73.2])
        * 0.001
    )


def simulate(pose, direction, extra, loss, gap=0.05, fw="v189", key="a", stroke=0.05, delay=1):
    model = example()
    m, d = plant(model, gap, extra)
    m.dof_armature[:] = [0.04, 0.07, 0.04, 0.008, 0.006, 0.004]
    m.dof_damping[:] = [0.45, 0.5, 0.4, 0.10, 0.08, 0.05]
    m.dof_frictionloss[:] = np.array([0.16, 0.24, 0.18, 0.055, 0.055, 0.035]) * loss
    d.qpos[:] = pose
    loop = Guide(model)
    gear = np.array([1, 1, 1, 1.0723, 1.016565, 0.813252])
    sign = np.array([1.0, 1.0, 1.0, -1.0, -1.0, 1.0]) if fw == "v188" else np.ones(6)
    offset = hand_offset(model, gap)
    body = m.body("link6").id
    jac, jr = np.empty((3, 6)), np.empty((3, 6))
    mj.mj_forward(m, d)
    R = d.xmat[body].reshape((3, 3))
    start = d.xpos[body] + R @ offset
    initial = R.copy()
    previous = [pose.copy() for _ in range(delay)]
    modes = []
    peak = 0.0
    drag = None
    release = None
    rest = []
    drift = []
    tip_drift = []
    for i in range(1000):
        t = i * 0.005
        # 0.001 degree position feedback. Each delay interval is 5 ms.
        previous.append(d.qpos.copy())
        q = previous.pop(0)
        cmd = loop.step(
            np.deg2rad(np.rint(np.rad2deg(q) * 1000) * 0.001),
            gap,
            0.005,
            "a" if i == 60 and key == "a" else ("g" if key == "g" and i == 120 else ""),
        )
        modes.append(cmd.mode)
        if cmd.mode == "DRAG" and drag is None:
            drag = t
        ref = sign * quant(sign * cmd.ref, -12.5, 12.5, 16)
        kp = quant(cmd.kp, 0, 500, 12)
        kd = quant(cmd.kd, -5, 5, 12)
        ff = sign * quant(sign * cmd.ff / gear, -16, 16, 12) * gear
        vref = sign * quant(0.0, -45, 45, 12)
        for k in range(5):
            tt = t + k * 0.001
            force = np.zeros(6)
            if 0.6 <= tt < 1.9 and stroke > 0:
                u = min(1.0, (tt - 0.6) / 1.0)
                desired = start + direction * stroke * (1.0 - cos(pi * u)) * 0.5
                vel = direction * stroke * pi * 0.5 * sin(pi * u)
                centre = d.xpos[body] + R @ offset
                mj.mj_jac(m, d, jac, jr, centre, body)
                f = (desired - centre) * 420.0 + (vel - jac @ d.qvel) * 24.0
                # Weak wrist orientation stiffness about the initial hand posture.
                skew = initial @ R.T
                rot_err = 0.5 * np.array(
                    [skew[2, 1] - skew[1, 2], skew[0, 2] - skew[2, 0], skew[1, 0] - skew[0, 1]]
                )
                w = rot_err * 2.0 - 0.12 * (jr @ d.qvel)
                force = jac.T @ f + jr.T @ w
                peak = max(peak, float(np.linalg.norm(f)))
            d.qfrc_applied[:] = ff + kp * (ref - d.qpos) + kd * (vref - d.qvel) + force
            mj.mj_step(m, d)
        if not stroke:
            rest.append(np.linalg.norm(d.xpos[body] + R @ offset - start) * 1000.0)
        if i >= 379:
            centre = d.xpos[body] + R @ offset
            tip = d.xpos[body] + R[:, 2] * 0.113
            if release is None:
                release = centre.copy()
                tip0 = tip.copy()
                moved = float((release - start) @ direction) * 1000.0
            drift.append(np.linalg.norm(centre - release) * 1000.0)
            tip_drift.append(np.linalg.norm(tip - tip0) * 1000.0)
    if not stroke:
        return dict(
            drag_false=drag is not None, peak_mm=round(max(rest), 3), end_mm=round(rest[-1], 3)
        )
    return dict(
        drag_s=drag if drag is not None else "",
        settled=all(x == "HOLD" for x in modes[-200:]),
        acquired=drag is not None and all(x == "HOLD" for x in modes[-200:]),
        directed_mm=round(moved, 3),
        hand_peak_N=round(peak, 3),
        hand_drift_peak_mm=round(max(drift), 3),
        hand_drift_end_mm=round(drift[-1], 3),
        tcp_peak_mm=round(max(tip_drift), 3),
        tcp_end_mm=round(tip_drift[-1], 3),
        modes=" ".join(
            f"{s}@{j * 0.005:.3f}" for j, s in enumerate(modes) if j == 0 or modes[j - 1] != s
        ),
    )


def evaluate():
    rows = []
    for n, pose in enumerate(POSES):
        for j in range(6):
            direction = np.eye(3)[j // 2] * (1 if j % 2 == 0 else -1)
            for loss in [0.0, 1.0]:
                for delta in [-20, 20]:
                    info = dict(
                        pose=n,
                        axis="XYZ"[j // 2] + ("+" if j % 2 == 0 else "-"),
                        friction=loss,
                        delta_g=delta,
                    )
                    try:
                        info.update(simulate(pose, direction, delta, loss))
                    except Guard as ex:
                        info.update(acquired=False, error=str(ex))
                    rows.append(info)
        print("done pose", n, flush=True)
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    with (dest / "hand_test.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print("Simulated 50 mm intention at R4 grip, 0.3 s dwell. No external tracking, no hardware.")
    for loss in [0.0, 1.0]:
        tests = [r for r in rows if r["friction"] == loss]
        print(
            "friction_scale",
            loss,
            "n",
            len(tests),
            "guard",
            sum("error" in r for r in tests),
            "acquired",
            sum(r["acquired"] for r in tests),
            "settled",
            sum(r.get("settled", False) for r in tests),
        )
        for field in [
            "directed_mm",
            "hand_peak_N",
            "hand_drift_peak_mm",
            "hand_drift_end_mm",
            "tcp_peak_mm",
            "tcp_end_mm",
        ]:
            v = [r[field] for r in tests if field in r]
            if v:
                print(field, "min,median,p95,max", np.round(np.percentile(v, [0, 50, 95, 100]), 3))


if __name__ == "__main__":
    evaluate()
