"""Offline FSM and feedback replay for the fixed white-table station. No arm I/O."""
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from export_placements import at, stream
from relative_tcp import tcp_poses
from tube_box_transfer.policy.multistage import CONFIRM, TIMEOUT, PlacementFSM, table_center

PROJECT = Path(__file__).resolve().parents[1]
def fit_references(episodes, rows, train_ids):
    """Fit D455 center -> TCP X at release and TCP Y at full stroke, in mm."""
    samples, release, contact, exits = [], [], [], []
    for row in rows:
        if row["trial"] not in train_ids:
            continue
        with h5py.File(episodes / row["hdf5"]) as f:
            center = f.attrs["goal_bbox_xyxy_px"].reshape(2, 2).mean(0)
            ticks = row["phase_ticks"]
            q = f["observations/qpos"][[ticks[k] for k in ("open", "push", "clear")]]
            if "close_command" in ticks:
                state = f["observations/qpos"][ticks["close_command"]]
                exits.append(tcp_poses(state[None, :6])[0][0, 1]*1000)
        xyz, quat = tcp_poses(q[:, :6])
        samples.append([1., *center, 1000*xyz[0, 0], 1000*xyz[2, 1]])
        release.append([*xyz[0, 1:]*1000, *quat[0]])
        contact.append([*xyz[1, 1:]*1000, *quat[1]])
    if len(samples) != len(train_ids):
        raise ValueError("Incomplete FSM training split")
    design, target = np.split(np.array(samples), [3], axis=1)
    coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != 3 or not np.isfinite(coef).all():
        raise ValueError("Invalid goal geometry")
    def pose(data):
        a = np.asarray(data)
        return dict(yz_mm=np.median(a[:, :2], axis=0).tolist(),
                    quat=Rotation.from_quat(a[:, 2:]).mean().as_quat().tolist())
    result = dict(train_trials=train_ids, coef_mm=coef.tolist(), release=pose(release),
                  contact=pose(contact), fit_mae_mm=abs(design @ coef - target).mean(0).tolist())
    if exits:
        if len(exits) != len(train_ids):
            raise ValueError("Missing retreat end measurements")
        result["exit_y_mm"] = float(np.median(exits))
    return result


def feedback_replay(episodes, row, reference, qpos):
    """Replay real observations. Use stage annotations only afterwards to score timing."""
    folder = PROJECT / "datasets/place_on_table" / row["source"]
    roi = json.loads((PROJECT / "config/expert_table.json").read_text())["table_roi_normalized"]
    with h5py.File(episodes / row["hdf5"]) as f:
        goal = f.attrs["goal_bbox_xyxy_px"].reshape(2, 2).mean(0)
        times = f["time_ns"][:]
    indices = at(stream(folder / "global_d455.frames.csv", ("video_index",), True), times)[:, 0].astype(int)
    capture = cv2.VideoCapture(str(folder / "global_d455.mp4"))
    machine = PlacementFSM(reference, goal)
    xyz, quat = tcp_poses(qpos[:, :6])
    route = []
    previous = -1
    try:
        for t, frame_id in enumerate(indices):
            center = None
            if machine.stage == "push" and frame_id != previous:
                if previous == -1:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_id))
                else:
                    for _ in range(frame_id-previous-1):
                        if not capture.grab():
                            raise ValueError("Missing D455 frame")
                ok, frame = capture.read()
                if not ok or int(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame_id + 1:
                    raise ValueError("D455 time alignment error")
                center = table_center(frame, roi)
                previous = frame_id
            route.append(machine.step(t, 1000*xyz[t], quat[t], 1000*qpos[t, 6], center))
    finally:
        capture.release()
    ticks = row["phase_ticks"]
    labels = dict(open="open", reposition="retreat_open", push="push", clear="clear",
                  done="wait_for_box_to_settle")
    errors = {k: machine.entries[k]-ticks[v] for k, v in labels.items() if k in machine.entries}
    return np.array(route), dict(entries=machine.entries, final=machine.stage,
                                 reason=machine.reason, timing_error_ticks=errors)
