"""Grid02 moving wrist observations. No hardware access or actuator commands."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .policy_io import CELL_PITCH_M, PAIR, Registration, ga, require, wrap
from .spline import POLICY_HZ, RATE_HZ
from .replay import A, frames, table
from .calibration.close import rim_contours
from tube_sorting.common.calibration.camera.transforms import from_pose, inverse
from tube_sorting.common.workflow.loaded_alignment import RIM_INLIER_M

# obs_ppo_v1/wrist_update.py. All distances outside the actor are in metres.
ALPHA = .28
MAX_SAMPLES = 3
MAX_TRIES = 6
INTERVAL = 5
MIN_RIMS = 8
MAX_SKEW_S = .5 / POLICY_HZ  # same as V4 recording pairs
MAX_AGE_S = .25  # Rig.check
SCALE = 4000.  # pixels per metre in the rectified patch
FRAMES_SHA = "ccd1710206787901090481da08e86e3572bf91101f5c324bd58ded6d4ab7bf0e"


def interpolate(samples, stamp: float) -> np.ndarray | None:
    """Use the camera exposure in the same global time domain as CAN TCP feedback."""
    for (t0, a), (t1, b) in zip(samples, list(samples)[1:]):
        if t0 <= stamp <= t1 and t0 < t1:
            if max(stamp-t0, t1-stamp) > MAX_SKEW_S:
                return None
            u = (stamp-t0)/(t1-t0)
            return np.r_[a[:3]+u*(b[:3]-a[:3]), wrap(a[3:]+u*wrap(b[3:]-a[3:]))]
    return None


@dataclass(frozen=True)
class Reference:
    index: int
    pose: np.ndarray
    rims: np.ndarray


class Optics:
    """Compare independent rim measurements at similar views on one fixed base plane.

    A close view and OBS3 have different repeatable projection biases. Neither an
    absolute projected slot nor the closest individual rim can define a target.
    """
    def __init__(self, survey):
        self.hand = survey.hand.copy()
        self.matrix = np.asarray(survey.camera["matrix"])
        self.planes = [survey.poses[key[0]].copy() for key in PAIR]
        self.origins = [survey.slots[key[0]][:, :2].mean(0) for key in PAIR]

    def rims(self, bgr: np.ndarray, p: np.ndarray, j: int) -> np.ndarray:
        require(bgr.shape == (480, 640, 3) and bgr.dtype == np.uint8, "Bad D435 frame")
        plane, (x, y) = self.planes[j], self.origins[j]
        cam = inverse(from_pose(p) @ self.hand) @ plane
        # V4's local rack Z=0 is the lip plane, not the separator surface.
        homography = self.matrix @ cam[:3, [0, 1, 3]]
        rect = np.array([[0., SCALE, 319.5-y*SCALE],
                         [-SCALE, 0., 319.5+x*SCALE], [0., 0., 1.]])
        patch = cv2.warpPerspective(bgr, rect @ np.linalg.inv(homography), (640, 640))
        points = rim_contours(patch, CELL_PITCH_M*SCALE)
        rack = (points[:, ::-1] - 319.5) * [-1./SCALE, 1./SCALE] + [x, y]
        return rack @ plane[:2, :2].T + plane[:2, 3]


def live_views(survey) -> tuple:
    """Use occupied lip positions from this OBS3 inventory for moving updates."""
    optics = Optics(survey)
    predicted = []
    for rack, box, plane in zip("AB", ("1", "2"), optics.planes):
        lips = survey.slots[rack][survey.present[rack]].copy()
        lips[:, 2] += survey.geometry["racks"][box]["tube_mouth_height_m"]
        predicted.append(lips @ plane[:2, :3].T + plane[:2, 3])
    return optics, predicted


def reference_views(survey, *, pick_only: bool = False) -> tuple:
    """Extract once, during offline preflight only. Never decode a video mid-motion."""
    require(ga.digest(A / "wrist_d435.frames.csv") == FRAMES_SHA and
            ga.digest(A / "wrist_d435.mp4") == ga.archive_calibration()["hashes"]["A/wrist_d435.mp4"],
            "D435 approach recording changed")
    optics = Optics(survey)
    # V4 AG4 descent, then loaded horizontal approach to BE4. Use alternating
    # frames to leave independent, interleaved frames for offline replay.
    ids = [range(1078, 1119, 2)]
    if not pick_only:
        ids.append(range(2070, 2121, 2))
    raw = frames("wrist_d435", set().union(*ids))
    w, arm = table("wrist_d435.frames"), table("arm_state")
    t = np.array([int(row["xy_ns"])*1.e-9 for row in arm])
    fields = ("flange_x_m", "flange_y_m", "flange_z_m", "roll_rad", "pitch_rad", "yaw_rad")
    refs = [[] for _ in ids]
    for j, selection in enumerate(ids):
        for i in selection:
            frame = w[i]
            require(int(frame["video_index"]) == i and frame["is_fill"] == "0"
                    and frame["timestamp_domain"].endswith("global_time"), "Invalid approach frame")
            stamp = float(frame["device_stamp_ms"])*.001
            n = int(np.searchsorted(t, stamp))
            require(0 < n < len(t), "Missing approach feedback")
            pair = [(t[k], np.array([float(arm[k][f]) for f in fields])) for k in (n-1, n)]
            p = interpolate(pair, stamp)
            if p is None or any(arm[k]["err_code"] != "0" or arm[k]["arm_status"] != "0"
                                for k in (n-1, n)):
                continue
            rims = optics.rims(cv2.cvtColor(raw[i], cv2.COLOR_RGB2BGR), p, j)
            if len(rims) >= MIN_RIMS:
                refs[j].append(Reference(i, p, rims))
        require(len(refs[j]) >= MAX_SAMPLES, "Missing V4 rim references " + PAIR[j])
    return optics, refs


def displacement(ref: np.ndarray, seen: np.ndarray, expected: np.ndarray) -> tuple:
    """Reciprocal, spatially distributed correspondences around the live OBS3 shift."""
    if min(len(seen), len(ref)) < MIN_RIMS:
        return None, 0
    predicted = ref + expected
    distance, ix = cKDTree(seen).query(predicted)
    reverse = cKDTree(predicted).query(seen)[1]
    valid = (distance < CELL_PITCH_M/2) & (reverse[ix] == np.arange(len(ref)))
    delta = seen[ix] - ref
    if valid.sum() < MIN_RIMS:
        return None, int(valid.sum())
    median = np.median(delta[valid], axis=0)
    good = valid & (np.linalg.norm(delta-median, axis=1) <= RIM_INLIER_M)
    count = int(good.sum())
    if count < MIN_RIMS or 2*count <= valid.sum():
        return None, count
    pts = ref[good]
    if np.min(np.ptp(pts, axis=0)) < CELL_PITCH_M or not np.isfinite(pts).all():
        return None, count
    return np.median(delta[good], axis=0), count


def measure(optics: Optics, ref: Reference | np.ndarray, j: int, expected: np.ndarray, p: np.ndarray,
            image: np.ndarray, path: Path | None = None) -> dict:
    """Runs on the vision worker. Never mutate the policy or the control log here."""
    points = optics.rims(image, p, j)
    archived = isinstance(ref, Reference)
    shift, count = displacement(ref.rims if archived else ref, points, expected)
    if path is not None:
        require(cv2.imwrite(str(path), image), "Cannot save approach evidence")
    return dict(shift_m=shift, matches=count, reference_index=ref.index if archived else None, detected=len(points))


def consistent(samples: list) -> np.ndarray | None:
    if len(samples) < 2:
        return None
    values = np.stack(samples)
    median = np.median(values, axis=0)
    # Same 0.5 mm radius as the stationary V4 image pair.
    keep = np.linalg.norm(values-median, axis=1) <= .0005
    return np.median(values[keep], axis=0) if keep.sum() >= 2 else None


class Approach:
    """One outstanding calculation. Use only fresh observations on the control thread."""
    def __init__(self, references, output: Path, record):
        self.optics, self.refs = references
        self.output, self.record = output, record
        self.history = deque(maxlen=RATE_HZ//2)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wrist-rims")
        self.pending = None
        self.previous = -1
        self.previous_stamp = -np.inf
        self.last = [-INTERVAL, -INTERVAL]
        self.samples = [[], []]
        self.tries = [0, 0]

    def sample(self, stamp: float, pose: np.ndarray) -> None:
        if not self.history or self.history[-1][0] < stamp:
            self.history.append((stamp, pose.copy()))

    def poll(self, j: int, k: int, reg: Registration) -> np.ndarray | None:
        if self.pending is None or not self.pending[0].done():
            return None
        future, meta = self.pending
        self.pending = None
        result = future.result()
        delta = result["shift_m"]
        age = time.time()-meta["exposure_s"]
        fused = None
        accepted = False
        if (meta["slot"] == reg.pair[j] and 0. <= age <= MAX_AGE_S and delta is not None
                and np.isfinite(delta).all()):
            xy = (reg.centres[j] if reg.live else reg.taught[j]) + delta
            if reg.valid_slot(j, xy, moving=True):
                self.samples[j].append(xy)
                accepted = True
                fused = consistent(self.samples[j])
        self.record("approach", **meta, **result, received_k=k, age_s=age,
                    accepted=accepted, fused_xy_m=fused)
        return fused

    def update(self, j: int, k: int, pose: np.ndarray, frame, reg: Registration) -> np.ndarray | None:
        fused = self.poll(j, k, reg)
        if (self.pending or frame is None or len(self.samples[j]) >= MAX_SAMPLES
                or self.tries[j] >= MAX_TRIES or k-self.last[j] < INTERVAL):
            return fused
        tcp = reg.measured(pose, False)
        if not (912. < tcp[2] < 1050. and np.linalg.norm(tcp[:2]-reg.xy[j]) < 70.):
            return fused
        number, ms = frame.source_frame_number, frame.source_timestamp_ms
        if ms is None or number is None or number <= self.previous:
            return fused
        stamp = ms*.001
        if not (stamp > self.previous_stamp and 0. <= time.time()-stamp <= MAX_AGE_S):
            return fused
        p = interpolate(self.history, stamp)
        if p is None:
            return fused
        if reg.live:
            ref, expected = self.refs[j], np.zeros(2)
        else:
            # AG4 views vary primarily in height. BE4 is approached horizontally
            # with a carried tube, so match the lateral station coordinate instead.
            axis = 1 if j else 2
            refs = self.refs[j]
            positions = [r.pose[axis] for r in refs]
            if not min(positions) <= p[axis] <= max(positions):
                return fused
            ref = min(refs, key=lambda r: abs(r.pose[axis]-p[axis]))
            expected = reg.delta[j, :2].copy()
        self.previous, self.previous_stamp = number, stamp
        self.tries[j] += 1
        self.last[j] = k
        name = f"approach_{reg.pair[j]}_{number}.png"
        meta = dict(slot=reg.pair[j], k=k, frame=number, exposure_s=stamp, pose=p, image=name)
        future = self.worker.submit(measure, self.optics, ref, j, expected, p,
                                    frame.color, self.output/name)
        self.pending = (future, meta)
        return fused

    def barrier(self) -> None:
        # A late result cannot overwrite the calibrated stationary measurement.
        if self.pending is not None:
            future, meta = self.pending
            self.pending = None
            if not future.cancel():
                self.record("approach", **meta, **future.result(timeout=MAX_AGE_S),
                            accepted=False, reason="stationary_view")

    def close(self) -> None:
        self.worker.shutdown(wait=True, cancel_futures=True)
