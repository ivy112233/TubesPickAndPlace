"""Train-only mapping from D455 goal center to commanded release X in base_link."""
import csv

import h5py
import numpy as np

from relative_tcp import tcp_poses


def prepare_release_fit(data, train_ids, records, episodes, recordings):
    rows = []
    for trial in train_ids:
        rec = records[trial]
        with h5py.File(episodes / rec["hdf5"]) as episode:
            if episode.attrs["source_episode"] != rec["source"]:
                raise ValueError(f"Source mismatch in trial {trial}")
            ticks = episode["time_ns"][:]
        with (recordings / rec["source"] / "stages.csv").open() as src:
            stamps = [int(row["source_stamp_ns"]) for row in csv.DictReader(src) if row["stage"] == "open"]
        if len(stamps) != 1 or not ticks[0] < stamps[0] <= ticks[-1]:
            raise ValueError(f"Missing or invalid release stage in trial {trial}")
        op = int(np.searchsorted(ticks, stamps[0]))
        ep = data[trial]
        bounds = [0, op // 3, 2 * op // 3, op, len(ticks)]
        if np.any(np.diff(bounds) <= 0):
            raise ValueError(f"Empty sampling segment in trial {trial}")
        ep["segment_bounds"] = bounds
        commanded_m = float(tcp_poses(ep["action"][op:op+1, :6])[0][0, 0])
        uv = ep["goal_uv"].tolist()
        rows.append(dict(trial=trial, source=rec["source"], goal_uv=uv, release_x_m=commanded_m,
                         open_tick=op, open_stamp_ns=stamps[0], segment_bounds=bounds))
    design = np.array([[1., *r["goal_uv"]] for r in rows])
    targets = np.array([r["release_x_m"] for r in rows])
    coef, _, rank, _ = np.linalg.lstsq(design, targets, rcond=None)
    if rank != 3 or not np.isfinite(coef).all():
        raise ValueError("Invalid train-only release-X fit")
    return dict(coef_m=coef.tolist(), fit_trials=rows, coordinate_frame="base_link",
                formula="b0 + b1*(cx/W) + b2*(cy/H), metres",
                label="FK(command at first aligned observation at or after open)",
                sampling="equal strata: carry thirds before open, and open to end",
                fit_mae_mm=float(np.abs(design @ coef - targets).mean()*1000))


def segmented_points(rng, data, train_ids, batch_size):
    trials = rng.choice(train_ids, batch_size)
    strata = (np.arange(batch_size) + rng.integers(4)) % 4
    rng.shuffle(strata)
    points = []
    for trial, idx in zip(trials, strata):
        edges = data[trial]["segment_bounds"]
        points.append((trial, rng.integers(edges[idx], edges[idx+1])))
    return points
