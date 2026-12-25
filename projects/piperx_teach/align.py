"""Align measured joint/gripper streams and two host-timestamped RGB streams after a run.
No hardware imports. One uniformly spaced action = the next measured observation.
"""

from pathlib import Path
import csv, json, io, base64, os, argparse
import h5py
import numpy as np
from PIL import Image
from guide import Guard, Model, require
from streams import ROLES, episode_path, save_json, W, H
from record import PAIRS

STEP = 50_000_000
IMAGE_TOL = 25_000_000
CROSS_TOL = 35_000_000
MAX_JOINT = 25_000_000
MAX_GRIP = 65_000_000


def load_csv(path):
    with Path(path).open(encoding="utf8", newline="") as f:
        r = list(csv.DictReader(f))
    require(len(r) > 1, "empty or incomplete " + str(path.name))
    return r


def col(rows, k, dtype=np.float64):
    if dtype == np.int64:
        return np.array([int(row[k]) for row in rows], dtype=dtype)
    v = np.array([row[k] for row in rows], dtype=dtype)
    require(np.isfinite(v).all(), "non-finite " + k)
    return v


def pairs(rows, target):
    host = col(rows, "host_ns", np.int64)
    wall = col(rows, "wall_ns", np.int64)
    require(np.all(np.diff(host) > 0) and np.max(np.diff(host)) <= 30_000_000, "control timing gap")
    offsets = wall - host
    require(np.ptp(offsets) < 4_000_000, "host clock jump")
    state = np.column_stack(
        [col(rows, "q_rad_" + str(i)) for i in range(1, 7)] + [col(rows, "gap_m")]
    )
    require(np.all((state[:, 6] >= -0.0005) & (state[:, 6] <= 0.1005)), "invalid aperture")
    limits = Model(0.0).limits
    require(
        np.all((state[:, :6] >= limits[:, 0]) & (state[:, :6] <= limits[:, 1])),
        "outside joint limits",
    )
    require(np.max(np.abs(np.diff(state[:, :6], axis=0))) <= 0.0262, "joint jump")
    require(np.max(np.abs(np.diff(state[:, 6]))) < 0.010, "gripper jump")
    stamps = np.column_stack([np.rint(col(rows, k) * 1e9).astype(np.int64) for k in PAIRS])
    require(np.all(np.diff(stamps, axis=0) >= 0), "CAN time reversal")
    require(np.max(np.ptp(stamps[:, :3], axis=1)) <= 14_000_000, "joint pair skew")
    age = wall[:, None] - stamps
    require(
        age.min() >= -4_000_000 and age[:, :3].max() < 36_000_000 and age[:, 3].max() < 101_000_000,
        "feedback age invalid",
    )
    mapped = stamps - int(np.median(offsets))
    out = np.empty((len(target), 7))
    brackets = []
    for k, cols in enumerate(([0, 1], [2, 3], [4, 5], [6])):
        # Collapse repeated polls of a single CAN message. Interpolate each source separately.
        ix = np.r_[0, np.flatnonzero(np.diff(mapped[:, k])) + 1]
        ts = mapped[ix, k]
        require(
            len(ts) >= 2 and target[0] >= ts[0] and target[-1] <= ts[-1],
            PAIRS[k] + " endpoint unavailable",
        )
        b = np.searchsorted(ts, target, side="right").clip(1, len(ts) - 1)
        a = b - 1
        dt = ts[b] - ts[a]
        require(dt.max() <= (MAX_GRIP if k == 3 else MAX_JOINT), "CAN gap " + PAIRS[k])
        part = ((target - ts[a]) / dt)[:, None]
        out[:, cols] = (1.0 - part) * state[ix[a]][:, cols] + part * state[ix[b]][:, cols]
        brackets.append(dt)
    return host, mapped, state, out, np.column_stack(brackets)


def choose(ts, target, role):
    require(len(ts) > 1 and np.all(np.diff(ts) > 0), role + " host timestamps")
    after = np.searchsorted(ts, target).clip(0, len(ts) - 1)
    before = (after - 1).clip(0, len(ts) - 1)
    idx = np.where(abs(ts[before] - target) <= abs(ts[after] - target), before, after)
    error = ts[idx] - target
    require(np.max(abs(error)) <= IMAGE_TOL, role + " RGB offset exceeds 25 ms")
    require(np.all(np.diff(idx) > 0), role + " duplicate matched frame")
    return idx, error


def camera(d, role, target):
    rows = load_csv(d / (role + ".csv"))
    ts = col(rows, "host_ns", np.int64)
    frame = col(rows, "frame_number", np.int64)
    device = col(rows, "device_ms")
    require(len(set(r["clock_domain"] for r in rows)) == 1, "clock domain changed")
    require(np.all(np.diff(frame) > 0) and np.all(np.diff(device) > 0), role + " stream restart")
    idx, err = choose(ts, target, role)
    offset = col(rows, "offset", np.int64)
    length = col(rows, "length", np.int64)
    require(
        offset[0] == 0
        and np.array_equal(offset[1:], offset[:-1] + length[:-1])
        and np.all((length > 0) & (length < 3_000_000))
        and (d / (role + ".mjpg")).stat().st_size == offset[-1] + length[-1],
        role + " incomplete stream",
    )
    return dict(
        rows=rows,
        index=idx,
        delta=err,
        host=ts,
        number=frame,
        device=device,
        dropped=int(np.sum(np.diff(frame) - 1)),
        clock=rows[0]["clock_domain"],
    )


def match_pair(views, target):
    """Prefer a slightly later/earlier neighbour when that synchronizes the two views.
    Each RGB must still be within 25 ms of the nominal time. Never reuse a row.
    """
    w, g = views["wrist"], views["global"]
    for i, t in enumerate(target):

        def options(v):
            j = int(v["index"][i])
            lo = v["index"][i - 1] if i else -1
            hi = v["index"][i + 1] if i + 1 < len(target) else len(v["host"])
            return [
                (k, int(v["host"][k] - t))
                for k in [j, j - 1, j + 1]
                if lo < k < hi and abs(v["host"][k] - t) <= IMAGE_TOL
            ]

        candidates = [
            (max(abs(x), abs(y)) + 0.55 * abs(x - y), abs(x - y), a, b, x, y)
            for a, x in options(w)
            for b, y in options(g)
            if abs(x - y) <= CROSS_TOL
        ]
        require(bool(candidates), "wrist/global pair skew exceeds 35 ms")
        _, _, a, b, x, y = min(candidates)
        w["index"][i], w["delta"][i] = a, x
        g["index"][i], g["delta"][i] = b, y
    for c in (w, g):
        require(np.all(np.diff(c["index"]) > 0), "frame reuse")
    return w["delta"] - g["delta"]


def get_jpeg(f, r):
    f.seek(int(r["offset"]))
    data = f.read(int(r["length"]))
    require(
        len(data) == int(r["length"]) and data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9",
        "truncated JPEG",
    )
    with Image.open(io.BytesIO(data)) as im:
        require(im.size == (W, H) and im.mode == "RGB" and im.format == "JPEG", "invalid JPEG")
        im.load()
    return data


def summary_ms(values):
    return {
        p: round(float(v), 4)
        for p, v in zip(["p50", "p95", "max"], np.percentile(np.abs(values) * 1e-6, [50, 95, 100]))
    }


def export(root, event, session, with_preview=True):
    d = episode_path(root, event["number"])
    start, stop = event["start_ns"], event["stop_ns"]
    require(event["reason"] in ("operator", "duration reached", "quit"), "interrupted episode")
    # Trim first and last 100 ms to avoid startup / in-flight packets.
    times = np.arange(start + 100_000_000, stop - 100_000_000 + 1, STEP, dtype=np.int64)
    require(len(times) > 10, "record at least one second per episode")
    rows = load_csv(d / "robot.csv")
    host, packet_ts, raw, state, bracket = pairs(rows, times)
    require(host[0] >= start and host[-1] <= stop, "robot samples outside episode")
    station = session["installation"]
    model = Model(0.0, tcp_z_m=station.get("tcp_z_m", 0.113))
    raw_width = col(rows, "raw_gap_m")
    require(
        np.allclose(
            raw_width - station.get("closed_mm", 0.0) * 0.001, raw[:, 6], rtol=0.0, atol=1e-9
        ),
        "gap differs from the recorded calibration",
    )
    pose = np.array([[*model.tcp(s[:6]), s[6]] for s in state])
    views = {role: camera(d, role, times) for role in ROLES}
    skew = match_pair(views, times)
    require(np.max(np.abs(skew)) <= CROSS_TOL, "wrist/global pair skew exceeds 35 ms")
    n = len(times) - 1
    report = {
        "alignment": "PASS",
        "source": session["source"],
        "samples": n,
        "Hz": 20,
        "usable_s": round(n / 20, 3),
        "raw_robot": len(rows),
        "gripper_range_mm": (np.array([raw[:, 6].min(), raw[:, 6].max()]) * 1000).round(3).tolist(),
        "pair_skew_abs_ms": summary_ms(skew),
        "max_bracket_ms": (bracket.max(0) * 1e-6).round(4).tolist(),
        "sync": "host receipt, not exposure sync",
        "action": "next measured state, 50 ms, not hardware command",
        "tcp_z_m": model.tcp_z_m,
        "arm": station.get("arm"),
        "raw_gap_mm": (np.array([raw_width.min(), raw_width.max()]) * 1000).round(3).tolist(),
        "not_robot_data": session["source"] not in ("live", "passive"),
    }
    temp = d / "aligned.h5.part"
    with h5py.File(temp, "w") as h:
        h.attrs["session_json"] = json.dumps(session, ensure_ascii=False)
        h.attrs["fps"] = 20
        h.attrs["episode_index"] = event["number"]
        h.attrs["start_monotonic_ns"] = start
        h.attrs["arm"] = station.get("arm", "virtual")
        h.attrs["tcp_z_m"] = model.tcp_z_m
        h.attrs["units"] = (
            f"q1..q6 rad, gap m. FK link6 z+{model.tcp_z_m:g} m, xyz m, Rz(yaw)Ry(pitch)Rx(roll), rpy rad, gap m"
        )
        h.attrs["action_source"] = report["action"]
        h.attrs["source"] = session["source"]
        h["timestamp"] = np.arange(n, dtype=np.float64) / 20
        h["host_ts_ns"] = times[:-1]
        h["action_ts_ns"] = times[1:]
        h["observation.state"] = state[:-1].astype("f4")
        h["action"] = state[1:].astype("f4")
        h["observation.eef_pose"] = pose[:-1].astype("f4")
        h["action.eef_pose"] = pose[1:].astype("f4")
        h["frame_index"] = np.arange(n, dtype=np.int64)
        h["mode"] = np.array(
            [rows[i]["mode"] for i in np.searchsorted(host, times[:-1], side="right") - 1],
            dtype="S8",
        )
        feedback = h.create_group("robot_feedback")
        feedback["available_host_ts_ns"] = host
        feedback["can_host_ts_ns"] = packet_ts
        feedback["joint_pos"] = raw[:, :6]
        feedback["gripper_pos"] = raw[:, 6:]
        feedback["gripper_raw_m"] = raw_width[:, None]
        feedback["tcp_pose"] = np.array([model.tcp(row[:6]) for row in raw])
        h["sync/bracket_ns"] = bracket[:-1]
        h["sync/skew_ns"] = skew[:-1]
        for role, c in views.items():
            sel = c["index"][:-1]
            rep = report[role] = dict(
                raw_frames=len(c["rows"]),
                frame_counter_gaps=c["dropped"],
                abs_offset_ms=summary_ms(c["delta"]),
                domain=c["clock"],
            )
            prefix = "sync/" + role + "/"
            h[prefix + "host_ts_ns"] = c["host"][sel]
            h[prefix + "device_ms"] = c["device"][sel]
            h[prefix + "frame_number"] = c["number"][sel]
            h[prefix + "frame_index"] = sel
            h[prefix + "offset_ns"] = c["delta"][:-1]
            h["sync/" + role].attrs["metadata_json"] = (Path(root) / (role + ".json")).read_text(
                encoding="utf8"
            )
            other = "observation.images.camera_" + role
            data = h.create_dataset(other, (n,), dtype=h5py.vlen_dtype(np.dtype("uint8")))
            data.attrs["encoding"] = "JPEG RGB 640x480"
            with (d / (role + ".mjpg")).open("rb") as mov:
                for j, ix in enumerate(sel):
                    data[j] = np.frombuffer(get_jpeg(mov, c["rows"][ix]), np.uint8)
        h.attrs["alignment_json"] = json.dumps(report)
    with h5py.File(temp, "r") as h:
        require(
            h["observation.state"].shape == (n, 7)
            and np.array_equal(h["action"][:-1], h["observation.state"][1:]),
            "dataset integrity check failed",
        )
        for r in ROLES:
            require(h["observation.images.camera_" + r].shape == (n,), "RGB count mismatch")
    temp.replace(d / "aligned.h5")
    if with_preview:
        from review import make_review

        make_review(d)
    save_json(d / "quality.json", report)
    print(
        d.name,
        "PASS",
        n,
        "pairs, max host skew ms",
        report["pair_skew_abs_ms"]["max"],
        d / "aligned.h5",
    )
    return report


def finish(root, with_preview=True):
    root = Path(root)
    events = json.loads((root / "events.json").read_text(encoding="utf8"))
    session = json.loads((root / "session.json").read_text(encoding="utf8"))
    logs = []
    for ev in events["events"]:
        try:
            item = export(root, ev, session, with_preview)
        except Exception as e:
            item = dict(alignment="REJECT", error=str(e), event=ev)
            d = episode_path(root, ev["number"])
            d.mkdir(exist_ok=True)
            save_json(d / "quality.json", item)
            print("REJECT", d.name, str(e), "raw streams retained")
        logs.append(item)
    save_json(
        root / "quality.json",
        dict(episodes=logs, issue=events["issue"], control_fault=events.get("control_fault")),
    )
    print("Session", root, "accepted", sum(r["alignment"] == "PASS" for r in logs), "/", len(logs))
    return logs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("session")
    p.add_argument("--no-preview", action="store_true")
    a = p.parse_args()
    out = finish(a.session, not a.no_preview)
    if not out or any(r["alignment"] != "PASS" for r in out):
        raise SystemExit(2)
