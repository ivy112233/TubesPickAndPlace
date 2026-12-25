"""Independent absolute XY check immediately before central pick descent."""

import numpy as np

from tube_sorting.common.calibration.camera.transforms import rigid, transform_points
from .central_heights import GRASP_VIEW_X_SHIFT_MM
from .types import finite_vector

# Median aligned flange minus projected mouth, 8 held runs on the fixed
# central station (see central_auto.md). This never changes a motion target.
FLANGE_BIAS_XY_M = (.00561, .00027)


def check_pick_slot(report: dict, slot: str, prior: dict, geometry: dict, measured_pose,
                    descent_target, tolerance_m: float, *, view_shift_mm: int) -> None:
    """Require both measured and planned XY inside the selected mouth's unambiguous region."""
    result = report["pick_slot_check"] = {"slot": slot, "passed": False}
    if prior["slot"] != slot or prior["box_id"] != 1 or prior["source_pose_method"] != "central_aruco":
        raise ValueError("抓取下降前源槽或定位方式不匹配")
    rack = geometry["racks"]["1"]
    labels = list(rack["slots_m"])
    index = labels.index(slot)
    mouths = np.array(list(rack["slots_m"].values()), dtype=float)
    mouths[:, 2] += rack["tube_mouth_height_m"]
    base = transform_points(rigid(prior["T_base_rack"]), mouths)
    if (not np.isfinite(base).all() or not np.isfinite(tolerance_m) or tolerance_m <= 0
            or not np.allclose(base[index], finite_vector(prior["tube_top_base_xyz_m"], 3, "source"),
                               rtol=0, atol=1e-8)):
        raise ValueError("抓取下降前源槽几何或坐标不一致")
    if view_shift_mm not in (0, GRASP_VIEW_X_SHIFT_MM):
        raise ValueError("抓取下降前观察位偏移未经验证")
    # The unshifted observation has a different projection and teaching.
    bias = FLANGE_BIAS_XY_M if view_shift_mm == GRASP_VIEW_X_SHIFT_MM else (0., 0.)
    centers = base[:, :2] + bias
    pitch = float(np.min(np.linalg.norm(np.delete(centers, index, axis=0) - centers[index], axis=1)))
    limit = pitch / 2 - tolerance_m
    result.update(expected_xy_m=centers[index].tolist(), flange_bias_xy_m=list(bias), view_shift_mm=view_shift_mm,
                  pitch_m=pitch, limit_m=limit, tolerance_m=tolerance_m)
    for key, pose in (("measured", measured_pose), ("planned", descent_target)):
        xy = finite_vector(pose, 6, key)[:2]
        distances = np.linalg.norm(centers - xy, axis=1)
        nearest = labels[int(np.argmin(distances))]
        error = float(distances[index])
        result[key] = dict(xy_m=xy.tolist(), nearest=nearest, error_m=error,
                           delta_xy_m=(xy - centers[index]).tolist())
        if nearest != slot or not error < limit:
            raise ValueError(f"下降前抓取坐标复核失败 {key}，目标 {slot}，最近 {nearest}，"
                             f"偏差 {error * 1000:.2f} mm，限值 {limit * 1000:.2f} mm，禁止下降")
    result["passed"] = True
