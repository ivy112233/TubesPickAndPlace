"""Offline drift measurement. Optional conservative trim based on unloaded, settled LOCK samples."""

import argparse
import csv
import json
from itertools import groupby
from pathlib import Path
import numpy as np
from guide import HOLD_KP, Model, Guard, require, vector
from configuration import load, LOCAL, make_model


def read_columns(row, name):
    return vector([float(row[name + str(i)]) for i in range(1, 7)])


def inspect(path, model):
    with open(path, encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) > 0, "empty log")
    times = np.array([float(r["elapsed_s"]) for r in rows])
    require(np.isfinite(times).all() and np.all(np.diff(times) > 0), "invalid time series")
    candidates = []
    printer = lambda *x: print(*x, flush=True)
    print(f"末端保持漂移，TCP {1000 * model.tcp_z_m:g} mm，基于正运动学估计")
    for mode, span in groupby(rows, key=lambda row: row["mode"]):
        seg = list(span)
        if mode not in ["HOLD", "LOCK"]:
            continue
        ts = np.array([float(r["elapsed_s"]) for r in seg])
        length = ts[-1] - ts[0]
        if length < 0.5:
            continue
        xyz = []
        ratios = []
        angles = []
        for row in seg:
            q = read_columns(row, "q_rad_")
            gap = float(row["gap_m"])
            g, pos, _ = model.gravity(q, gap, True)
            xyz.append(pos * 1000)
            if (
                mode == "LOCK"
                and float(row["elapsed_s"]) > ts[0] + 2.0
                and np.max(abs(read_columns(row, "qd_est_"))) < 0.012
            ):
                angles.append(q)
                static = read_columns(row, "ff_Nm_") + HOLD_KP * (read_columns(row, "ref_rad_") - q)
                ratios.append((static, g))
        xyz = np.array(xyz)
        drift = np.linalg.norm(xyz - xyz[0], axis=1)
        printer(
            f"{mode} t={ts[0]:.2f}s span={length:.2f}s peak={drift.max():.2f}mm end={drift[-1]:.2f}mm dz={xyz[-1, 2] - xyz[0, 2]:+.2f}mm"
        )
        if len(ratios) >= 70 and np.max(np.ptp(angles, axis=0)) < 0.005 and max(np.diff(ts)) < 0.06:
            candidates.append((np.median(angles, axis=0), *np.median(ratios, axis=0)))
    return candidates


def fit(candidates, mass_g):
    diverse = []
    for item in candidates:
        if all(np.linalg.norm(item[0] - other[0]) > 0.12 for other in diverse):
            diverse.append(item)
    require(len(diverse) >= 5, "need >=5 distinct stable LOCK intervals of at least 3 s")
    factors = np.ones(6)
    count = 0
    for i in [1, 2, 3]:
        # Only shoulder, elbow and fourth axis. No fitting near zero gravity.
        ratios = [t[i] / g[i] for q, t, g in diverse if abs(g[i]) > (0.7 if i == 3 else 2.0)]
        if len(ratios) < 4:
            continue
        center = float(np.median(ratios))
        mad = float(np.median(abs(np.array(ratios) - center)))
        if mad > 0.012 or abs(center - 1.0) > 0.045:
            continue
        factors[i] = 1.0 + 0.5 * (center - 1.0)
        count += 1
    require(count, "inconsistent or small gravity signals. No profile recommended")
    return dict(
        mass_g=mass_g,
        factor=factors.round(6).tolist(),
        n_poses=len(diverse),
        note="Candidate only. Applied half of inferred error. Verify on support. No automatic loading.",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log")
    ap.add_argument("--config", type=Path, default=LOCAL)
    ap.add_argument(
        "--unloaded-locks",
        action="store_true",
        help="confirm all LOCK intervals had no hand/object/support contact or prior trim",
    )
    ap.add_argument("--suggest", help="new path for candidate JSON. Never applied automatically.")
    args = ap.parse_args()
    cfg = load(args.config, True)
    model = make_model(cfg)
    candidates = inspect(args.log, model)
    if args.suggest:
        require(args.unloaded_locks, "verify unloaded LOCK intervals; otherwise analyze drift only")
        out = fit(candidates, cfg["mass_g"])
        out["installation"] = cfg
        with Path(args.suggest).open("x", encoding="utf8") as f:
            json.dump(out, f, indent=2)
        print(out)


if __name__ == "__main__":
    try:
        main()
    except Guard as e:
        raise SystemExit(str(e))
