"""Longer holds and mixed direction tests. Results are simulated, not ratings."""

from bench import *
from guide import Model, Guard


def evaluate_extra(dest):
    dest.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(12020)
    rows = []
    for i in range(36):
        q = POSES[i % 3] + rng.uniform(-0.13, 0.13, 6)
        direction = rng.choice([-1.0, 1.0], 6) * rng.uniform(0.48, 1.0, 6)
        delta = rng.choice([-30, 0, 30])
        gap = rng.uniform(0.001, 0.099)
        rel = [1.95, 2.05, 2.2][i // 3 % 3]
        fw = ["v188", "v189"][i % 2]
        delay = [0, 1, 2][i // 4 % 3]
        row = dict(index=i, delta_g=delta, gap_m=gap, release_s=rel, fw=fw, delay_ms=5 * delay)
        try:
            trace = trial(
                q,
                delta,
                gap,
                "auto",
                noise=0.00006,
                seed=i,
                duration=12.0,
                push=0.18,
                release=rel,
                direction=direction,
                fw=fw,
                delay=delay,
            )
            row.update(metrics(trace, rel))
            row["last5_mm"] = round(np.linalg.norm(np.array(trace[-1][2:5]) - trace[-1001][2:5]), 4)
        except Guard as e:
            row.update(error=str(e), acquired=False)
        rows.append(row)
    with (dest / "stress.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print("12 s mixed directions", len(rows), "latched", sum(r["acquired"] for r in rows))
    for r in rows:
        if not r["acquired"] or r.get("end_mm", 0) > 8:
            print(r)
    for field in ["travel_mm", "peak_mm", "end_mm", "last5_mm"]:
        print(
            field,
            "min median p95 max",
            np.round(np.percentile([r[field] for r in rows if field in r], [0, 50, 95, 100]), 4),
        )


if __name__ == "__main__":
    evaluate_extra(ROOT / "results")
