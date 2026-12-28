"""Offline replay against expert commands, independently for each trajectory."""
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


PLACEMENTS = Path(__file__).resolve().parents[2] / "datasets/place_on_table"


def _ticks(task, row, times, close):
    if task == "pick":
        # The pick audit aligns stage ticks to commands, not observations.
        event, clear = close, row["stage_ticks"]["push_clear"]
        valid = 0 < clear < event < len(times)
    elif task == "place":
        # Match the original placement replay's observation-clock convention.
        with (PLACEMENTS / row["source"] / "stages.csv").open() as stream:
            stages = {s["stage"]: np.searchsorted(times, int(s["source_stamp_ns"]))
                      for s in csv.DictReader(stream)}
        event, clear = stages["open"], stages["clear"]
        valid = 0 < event < clear < len(times)
    else:
        raise ValueError(f"Unknown task {task}")
    if not valid:
        raise ValueError("Unexpected order or timing of release/grasp and push endpoint")
    return event, clear - 1


def _ensemble(errors):
    """The measured TCP anchor cancels in each signed translation error."""
    n, horizon, channels = errors.shape
    total = np.zeros((n, channels))
    weight = np.zeros((n, 1))
    for lag in range(horizon):
        # Equivalent after normalization to exp(-.01*i) in oldest-first order.
        w = np.exp(.01 * lag)
        total[lag:] += w * errors[:n-lag, lag]
        weight[lag:] += w
    return total / weight


def _sustained(mask):
    """First frame of the first three-frame run, for retrospective timing only."""
    hits = np.flatnonzero(mask[:-2] & mask[1:-1] & mask[2:])
    return int(hits[0]) if len(hits) else None


def _jaw_delay(task, width, opened, closed):
    # Both demonstrations have a single 90 mm plateau between narrower commands.
    first_open = _sustained(width[:closed] > .070)
    if first_open is None:
        return None
    if task == "place":
        return first_open - opened
    # The pick starts narrow. Only count a close following a sustained opening.
    start = first_open + 3
    first_close = _sustained(width[start:] < .070)
    return None if first_close is None else start + first_close - closed


def score(task, row, time_ns, truth, pred, qpos):
    """Score one [N,16,7] relative TCP replay in metres, radians and metres.

    Position and width errors are returned in mm, angles in degrees. Positive
    delays mean late commands. Neither stage labels nor expert actions enter
    inference. The results do not measure closed-loop grasp or release success.
    """
    n = len(time_ns)
    if (n < 16 or truth.shape != (n, 16, 7) or pred.shape != truth.shape
            or qpos.shape != (n, 7) or np.any(np.diff(time_ns) <= 0)
            or n != row["marked_training_frames"]):
        raise ValueError("Inconsistent trajectory length, timestamps or chunk dimensions")
    valid = np.arange(n)[:, None] + np.arange(16) < n
    if not all(np.isfinite(v).all() for v in (truth[valid], pred[valid], qpos)):
        raise ValueError("Non-finite trajectory values")
    first8 = valid[:, :8]
    targets, estimates = truth[:, :8][first8], pred[:, :8][first8]
    delta = estimates - targets
    xyz = np.abs(delta[:, :3]) * 1000
    distance = np.linalg.norm(xyz, axis=1)
    rotation = Rotation.from_rotvec(targets[:, 3:6]).inv() * Rotation.from_rotvec(estimates[:, 3:6])

    starts = np.linspace(0, n - 8, 32).astype(int)
    sparse = np.abs(pred[starts, :8] - truth[starts, :8])
    raw_width = pred[:, :, 6][valid]
    expert = truth[:, 0, 6]
    opened, closed = np.flatnonzero(np.diff(expert > .070)) + 1
    event, endpoint = _ticks(task, row, time_ns, closed)
    # A separate command-clock diagnostic avoids the legacy observation-clock
    # offset for placement. Each label is held at the *next* observation tick.
    command = opened if task == "place" else closed
    push_command = endpoint - 1 if task == "place" else endpoint
    signed = _ensemble(pred[:, :, [0, 1, 2, 6]] - truth[:, :, [0, 1, 2, 6]])
    delay = _jaw_delay(task, expert + signed[:, 3], opened, closed)
    dist = np.linalg.norm(signed[:, :3], axis=1) * 1000
    return dict(
        xyz8_mm=float(distance.mean()), xyz8_p95_mm=float(np.percentile(distance, 95)),
        xyz8_axis_mm=float(xyz.mean()), x8_mm=float(xyz[:, 0].mean()),
        y8_mm=float(xyz[:, 1].mean()), z8_mm=float(xyz[:, 2].mean()),
        so3_8_deg=float(np.rad2deg(rotation.magnitude()).mean()),
        gripper8_mm=float(np.abs(delta[:, 6]).mean() * 1000),
        act32_axis_mm=float(sparse[:, :, :3].mean() * 1000),
        act32_rotvec_axis_deg=float(np.rad2deg(sparse[:, :, 3:6].mean())),
        act32_gripper_mm=float(sparse[:, :, 6].mean() * 1000),
        ensemble_xyz_mm=float(dist.mean()), ensemble_gripper_mm=float(np.abs(signed[:, 3]).mean() * 1000),
        event_xyz_mm=float(dist[event]), event_x_mm=float(abs(signed[event, 0]) * 1000),
        command_xyz_mm=float(dist[command]), command_push_y_mm=float(abs(signed[push_command, 1]) * 1000),
        push_end_xyz_mm=float(dist[endpoint]), push_end_y_mm=float(abs(signed[endpoint, 1]) * 1000),
        jaw_delay_frames=None if delay is None else float(delay),
        jaw_abs_delay_frames=None if delay is None else float(abs(delay)),
        jaw_oob_rate=float(np.mean((raw_width < 0) | (raw_width > np.float32(.090)))),
    )
