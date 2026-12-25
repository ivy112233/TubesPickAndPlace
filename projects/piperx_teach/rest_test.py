"""Off-robot test of spurious transitions and drift with no hand attached."""

from hand_test import POSES, simulate, csv, ROOT, np, Guard


def evaluate():
    rows = []
    for j, pose in enumerate(POSES):
        for f in [0.0, 1.0]:
            for dt in [0, 2]:
                for gap in [0.0, 0.1]:
                    for dm in [-30.0, 0.0, 30.0]:
                        info = dict(pose=j, friction=f, delay_ms=dt * 5, gap_m=gap, mass_error_g=dm)
                        try:
                            info.update(
                                simulate(pose, np.zeros(3), dm, f, gap=gap, stroke=0.0, delay=dt)
                            )
                        except Guard as e:
                            info.update(error=str(e))
                        rows.append(info)
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    with (dest / "rest_test.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print("5s resting R4 grip point, 0.3s LOCK then auto. No contact, simulated.")
    print(
        "n",
        len(rows),
        "guard",
        sum("error" in r for r in rows),
        "false drag",
        sum(r.get("drag_false", False) for r in rows),
    )
    for field in ["peak_mm", "end_mm"]:
        vals = [r[field] for r in rows if field in r]
        if vals:
            print(field, "min,median,p95,max", np.round(np.percentile(vals, [0, 50, 95, 100]), 3))


if __name__ == "__main__":
    evaluate()
