"""Offline evaluation, scripted hand trajectory and release. Zero CAN access."""

import csv, json
import numpy as np
from simulate import Q0, trial, compare
from guide import Guard, ROOT

POSES = [
    Q0,
    np.array([-0.45, 2.0, -1.7, -0.28, -0.31, 0.35]),
    np.array([0.0, 0.7, -1.1, 0.31, 0.45, 0.5]),
]


def metrics(trace, rel):
    i = round(rel * 200)
    modes = [r[1] for r in trace]
    xyz = np.array([r[2:5] for r in trace])
    changes = [
        f"{r[1]}@{r[0]:.3f}" for j, r in enumerate(trace) if not j or modes[j] != modes[j - 1]
    ]
    drift = np.linalg.norm(xyz[i:] - xyz[i], axis=1)
    return {
        "travel_mm": round(np.linalg.norm(xyz[i] - xyz[0]), 3),
        "end_mm": round(drift[-1], 3),
        "peak_mm": round(max(drift), 3),
        "vertical_end_mm": round(xyz[-1, 2] - xyz[i, 2], 3),
        "acquired": "DRAG" in modes and all(s == "HOLD" for s in modes[-200:]),
        "transitions": " ".join(changes),
    }


def evaluate(dest):
    dest.mkdir(exist_ok=True, parents=True)
    compare()
    results = []
    for num, q in enumerate(POSES):
        for delta in [-30, 0, 30]:
            for release in [1.95, 2.2]:
                for test, gap, push in [
                    ("main", 0.05, 0.18),
                    ("short", 0.0, 0.145),
                    ("open", 0.1, 0.235),
                ]:
                    for mode in ["auto", "float"]:
                        info = dict(
                            pose=num,
                            delta_g=delta,
                            release_s=release,
                            test=test,
                            gap=gap,
                            push=push,
                            mode=mode,
                        )
                        try:
                            trace = trial(
                                q,
                                delta,
                                gap,
                                mode,
                                noise=3e-5,
                                seed=1 + num,
                                release=release,
                                push=push,
                            )
                            info.update(metrics(trace, release))
                            if num == 0 and test == "main" and release == 1.95 and delta == 30:
                                with (dest / f"trace_{mode}.csv").open("w", newline="") as f:
                                    w = csv.writer(f)
                                    w.writerow(
                                        ["t", "mode", "x_mm", "y_mm", "z_mm"]
                                        + [
                                            s + str(i + 1)
                                            for s in ["q", "v", "ff"]
                                            for i in range(6)
                                        ]
                                    )
                                    w.writerows(trace)
                        except Guard as e:
                            info.update(error=str(e), acquired=False)
                        results.append(info)
        print("completed pose", num, flush=True)
    with (dest / "bench.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
        w.writeheader()
        w.writerows(results)
    for mode in ["auto", "float"]:
        runs = [r for r in results if r["mode"] == mode]
        print(
            mode,
            len(runs),
            "guard",
            sum("error" in r for r in runs),
            "latched",
            sum(r["acquired"] for r in runs),
        )
        for field in ["travel_mm", "peak_mm", "end_mm"]:
            v = [r[field] for r in runs if field in r]
            print(field, "min,median,p95,max", np.round(np.percentile(v, [0, 50, 95, 100]), 3))


if __name__ == "__main__":
    evaluate(ROOT / "results")
