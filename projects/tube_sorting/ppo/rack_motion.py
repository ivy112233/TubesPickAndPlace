"""Measure Grid02 rack motion from corresponding occupied mouths in both OBS3 views."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .policy_io import PAIR, ga, require
from .slots import locations
from .vision import detect_marker_corners, rack_marker
from tube_sorting.common.calibration.camera.transforms import inverse, rigid
from tube_sorting.common.vision.observation import rack_refinement as rf


@dataclass(frozen=True)
class _View:
    base_camera: np.ndarray
    camera_rack: np.ndarray
    corners: np.ndarray
    pixels: np.ndarray
    matched: np.ndarray
    pitch: np.ndarray


def _view(folder: Path, survey, mouths: np.ndarray) -> _View:
    frame = ga.read(folder / "frame.json")
    path = folder / "wrist_original.png"
    require(frame["quality"]["stationary"] and ga.digest(path) == frame["image"]["sha256"],
            "OBS3 图像或静止记录不一致")
    bgr = cv2.imread(str(path))
    marker, _ = rack_marker(survey.geometry["racks"]["1"])
    corners = detect_marker_corners(bgr, marker, roi=(280, 180, 120, 120))
    base_camera = rigid(frame["T_base_flange"]) @ survey.hand
    camera_rack = inverse(base_camera) @ survey.poses["A"]
    uv = rf._project(mouths, camera_rack, survey.camera)
    pitch = cKDTree(uv).query(uv, k=2)[0][:, 1]
    rims, _ = rf._features(bgr, np.median(pitch))
    require(len(rims) > 0, "OBS3 未检测到管口")
    distance, index = cKDTree(rims).query(uv)
    occupied = np.concatenate([survey.present[r] for r in "AB"])
    matched = occupied & (distance < pitch / 2)
    return _View(base_camera, camera_rack, corners, rims[index], matched, pitch)


def _fit(view: _View, camera: dict, tag: np.ndarray, mouths: np.ndarray,
         common: np.ndarray, limit_px: float) -> tuple[np.ndarray, float]:
    points = np.vstack((tag, mouths[common]))
    pixels = np.vstack((view.corners, view.pixels[common]))
    pose = rf._fit_at_marker_center(points, pixels, view.camera_rack, camera)
    require(rf._valid_pose(pose, mouths), "共同管口拟合姿态无效")
    errors = rf._project(points, pose, camera) - pixels
    rms = rf._rms(errors[:4])
    require(rms <= limit_px, f"共同管口拟合中央码误差 {rms:.3f} px 超限")
    require(np.all(np.linalg.norm(errors[4:], axis=1) < view.pitch[common] / 2),
            "共同管口拟合后孔位不一致")
    return view.base_camera @ pose, rms


def measure_motion(reference, survey, out: Path, limit_px: float, *, report_only: bool = False) -> dict:
    """Transfer relative motion, keeping the commissioned frame and taught offsets."""
    geometry = survey.geometry["racks"]
    mouths = np.vstack([survey.slots[r] + [0., 0., geometry[b]["tube_mouth_height_m"]]
                        for r, b in zip("AB", "12")])
    marker, _ = rack_marker(geometry["1"])
    tag = np.asarray(geometry["1"]["tags"][str(marker["id"])]["corners_m"])
    ref = _view(ga.A / "hover/destination/observation", reference, mouths)
    live = _view(out / "observation", survey, mouths)
    common = ref.matched & live.matched
    counts = {}
    for rack, mask in zip("AB", np.split(common, 2)):
        grid = survey.slots[rack][:, :2]
        counts[rack] = int(mask.sum())
        require(counts[rack] >= 4 and cv2.pointPolygonTest(
            cv2.convexHull(grid[mask].astype(np.float32)), tuple(grid.mean(axis=0)), False) > 0,
            f"{rack} 架共同管口未覆盖架中心，无法复核三维偏移")

    # The full fits may use very different proportions of rims and grid junctions.
    # Use identical physical features and the same centre constraint for both views.
    before, ref_rms = _fit(ref, reference.camera, tag, mouths, common, limit_px)
    after, live_rms = _fit(live, survey.camera, tag, mouths, common, limit_px)
    motion = after @ inverse(before)
    corrected = rigid(motion @ reference.poses["A"])
    camera_rack = inverse(live.base_camera) @ corrected
    rms = rf._rms(rf._project(tag, camera_rack, survey.camera) - live.corners)
    report = dict(common_rims=counts, reference_marker_rms_px=ref_rms, live_marker_rms_px=live_rms,
                  transferred_marker_rms_px=rms, T_base_rack=corrected,
                  full_fit_delta_mm=1000 * (ga.centers(survey) - ga.centers(reference)))
    ga.save(out / "common_rims.json", report)
    require(rms <= limit_px, f"位移复核后中央码误差 {rms:.3f} px 超限")
    # The inventory and the planned motion must still refer to the same cells.
    initial = rf._project(mouths, live.camera_rack, survey.camera)
    projected = rf._project(mouths, camera_rack, survey.camera)
    require(np.all(np.linalg.norm(projected - initial, axis=1) < live.pitch / 2)
            and np.all(np.linalg.norm(projected[common] - live.pixels[common], axis=1)
                       < live.pitch[common] / 2), "位移复核后孔位与本次库存不一致")
    # Keep the independent planar bounds on the original fit as well.
    checked_pairs = () if report_only else {PAIR, survey.pair}
    for pair in checked_pairs:
        xy = (locations(survey, pair) - locations(reference, pair))[:, :2]
        require(np.max(np.linalg.norm(xy, axis=1)) <= ga.RACK_DRIFT_LIMIT_M
                and np.linalg.norm(xy[0] - xy[1]) < ga.RELATIVE_RACK_DRIFT_LIMIT_M,
                f"原始双架平面偏移超限 {pair}")
    survey.poses = {rack: corrected.copy() for rack in "AB"}
    return report
