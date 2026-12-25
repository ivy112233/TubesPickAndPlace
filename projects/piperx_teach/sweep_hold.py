"""Quasi-static 0-100-0 mm sweep in MuJoCo at an otherwise resting arm.
Switch between fixed-gap plant models. No finger contact forces or slider rate dynamics.
Synthetic loads and sensor delays only. Not a physical acceptance test.
"""

import csv
from guide import *
from simulate import plant, quant, mj, example
from bench import POSES


def models(estimate, error):
    # Ground-truth wrist mass, mount centre and printed mass each perturbed together.
    installed = Model(
        estimate.mass * 1000 + 10 * error,
        camera_g=105 + 15 * error,
        camera_mm=[63 + 8 * error, 26 + 5 * error, 38 + 12 * error],
    )
    return [plant(installed, i * 0.005) for i in range(21)]


def run(pose, bank, delay, fw):
    model = example()
    loop = Guide(model)
    gear = np.array([1, 1, 1, 1.0723, 1.016565, 0.813252])
    sign = np.array([1.0, 1.0, 1.0, -1.0, -1.0, 1.0]) if fw == "v188" else np.ones(6)
    q = pose.copy()
    v = np.zeros(6)
    history = [pose.copy() for _ in range(delay)]
    pts = []
    modes = []
    rng = np.random.default_rng(123)
    for i in range(1800):
        t = i * 0.005
        frac = min(1.0, max(0.0, (t - 2) / 4))
        gap = 0.05 * (1.0 - cos(2 * np.pi * frac))
        m, d = bank[round(gap * 200)]
        m.dof_armature[:] = [0.04, 0.07, 0.04, 0.008, 0.006, 0.004]
        m.dof_damping[:] = [0.45, 0.5, 0.4, 0.1, 0.08, 0.05]
        d.qpos[:] = q
        d.qvel[:] = v
        history.append(q.copy())
        obs = history.pop(0) + rng.normal(0.0, 0.00004, 6)
        c = loop.step(obs, gap, 0.005, "a" if i == 150 else "")
        modes.append(c.mode)
        ref = sign * quant(sign * c.ref, -12.5, 12.5, 16)
        kp = quant(c.kp, 0, 500, 12)
        kd = quant(c.kd, -5, 5, 12)
        ff = sign * quant(sign * c.ff / gear, -16, 16, 12) * gear
        vref = sign * quant(0.0, -45, 45, 12)
        for _ in range(5):
            d.qfrc_applied[:] = ff + kp * (ref - d.qpos) + kd * (vref - d.qvel)
            mj.mj_step(m, d)
        q = d.qpos.copy()
        v = d.qvel.copy()
        pts.append(model.tcp(q)[:3] * 1000)
    trace = np.array(pts)
    x = trace[400:] - trace[400]
    return dict(
        false_drag=("DRAG" in modes),
        peak_mm=round(np.max(np.linalg.norm(x, axis=1)), 4),
        peak_z_mm=round(np.max(abs(x[:, 2])), 4),
        end_mm=round(np.linalg.norm(x[-1]), 4),
        initial_peak_mm=round(np.max(np.linalg.norm(trace[:400] - trace[0], axis=1)), 4),
    )


def main():
    rows = []
    for e in [-1, 0, 1]:
        bank = models(example(), e)
        for i, p in enumerate(POSES):
            for delay in [0, 2]:
                for fw in ["v188", "v189"]:
                    info = dict(error=e, pose=i, delay_ms=delay * 5, firmware=fw)
                    try:
                        info.update(run(p, bank, delay, fw))
                    except Guard as ex:
                        info.update(error_text=str(ex))
                    rows.append(info)
    path = ROOT / "results"
    path.mkdir(exist_ok=True)
    with (path / "sweep_hold.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    print("Quasi-static 0-100-0 mm sweep, 2 s settling, 4 s sweep and 3 s hold. No hand force.")
    print(
        "count",
        len(rows),
        "guard",
        sum("error_text" in r for r in rows),
        "false drag",
        sum(r.get("false_drag", False) for r in rows),
    )
    for k in ["peak_mm", "peak_z_mm", "end_mm", "initial_peak_mm"]:
        print(
            k,
            "min median p95 max",
            np.round(np.percentile([r[k] for r in rows if k in r], [0, 50, 95, 100]), 4),
        )


if __name__ == "__main__":
    main()
