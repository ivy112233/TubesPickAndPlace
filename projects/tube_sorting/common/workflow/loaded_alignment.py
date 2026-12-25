"""Register loaded views against the final empty alignment from the same cycle."""

import json
from pathlib import Path

import cv2
import numpy as np

from tube_sorting.common.calibration.camera.records import camera_signature, checked_reference, file_reference
from tube_sorting.common.calibration.camera.transforms import rigid
from ..recording.storage import atomic_json
from .types import finite_vector


RIM_INLIER_M = .001
HOVER_SPREAD_M = .001  # Reuse the original XY agreement tolerance across images.
# Keep the original single-frame range. Larger shifts need two independent confirmations.
HOVER_SINGLE_M = .001


def hover_limit_m(options: dict) -> float:
    value = options.get("loaded_hover_max_correction_mm", 1.)
    if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
        raise ValueError("loaded_hover_max_correction_mm 必须是有限正数")
    return value / 1000.


class AlignmentLimitError(ValueError):
    """Only a valid geometric match outside the decision limit can be remeasured."""

    def __init__(self, result: dict, decision):
        self.result = result
        label = "残差" if result["verify"] else "修正量"
        super().__init__(f"持管视觉{label}超限 {decision * 1000} mm")


def _view(view: Path, prior: dict) -> tuple:
    frame_path = view / "current/frame.json"
    frame = json.loads(frame_path.read_text())
    camera = json.loads(checked_reference(frame["camera"], frame_path.parent).read_text())
    refined = view / "refined/refinement.json"
    result = json.loads(refined.read_text())
    projection_path = checked_reference(result["original_projection"], refined.parent)
    projection = json.loads(projection_path.read_text())
    if (checked_reference(projection["frame"], projection_path.parent) != frame_path.resolve()
            or not frame["quality"]["stationary"] or camera_signature(camera) != prior["camera_signature"]
            or result["status"] != "refined" or result["box_id"] != 2 or result["slot"] != prior["slot"]):
        raise ValueError("持管视觉参考帧、相机或目标槽不匹配")
    flange = rigid(frame["T_base_flange"])
    return result, flange, flange @ rigid(prior["T_flange_camera"]), np.asarray(camera["matrix"]), frame


def _rims(points, camera, matrix, plane):
    # The rack origin is on the mouth plane, 15 mm above the divider.
    rays = np.linalg.solve(matrix, np.c_[points, np.ones(len(points))].T).T @ camera[:3, :3].T
    normal = plane[:3, 2]
    with np.errstate(divide="raise", invalid="raise"):
        depth = ((plane[:3, 3] - camera[:3, 3]) @ normal) / (rays @ normal)
    if not np.isfinite(depth).all() or min(depth) <= 0:
        raise ValueError("管口射线交点无效")
    return (camera[:3, 3] + rays * depth[:, None])[:, :2]


def register_loaded(empty: Path, loaded: Path, prior: dict, offset, tolerance_m: float,
                    *, verify: bool = False) -> dict:
    """Measure a base XY shift; remove the measured tool displacement only for verification."""
    ref, f0, cam0, k0, frame0 = _view(empty, prior)
    cur, f1, cam1, k1, frame1 = _view(loaded, prior)
    if (frame1["image_host_monotonic_s"] <= frame0["image_host_monotonic_s"]
            or ref["occupancy"] != cur["occupancy"]):
        raise ValueError("持管图像时间或本次占用来源不一致")
    labels = sorted(ref["rim_pixels"].keys() & cur["rim_pixels"].keys())
    if len(labels) < 4:
        raise ValueError("共同管口不足，保持夹持")
    uv0, uv1 = (np.asarray([r["rim_pixels"][key] for key in labels], float) for r in (ref, cur))
    # Use one physical plane for both sets of rays. Independent estimates of
    # absolute survey height otherwise create parallax during the 22 mm drop.
    plane = cam0 @ rigid(ref["T_camera_rack"])
    delta = _rims(uv1, cam1, k1, plane) - _rims(uv0, cam0, k0, plane)
    median = np.median(delta, axis=0)
    good = np.linalg.norm(delta - median, axis=1) <= RIM_INLIER_M
    if good.sum() < 4 or good.sum() * 2 <= len(labels):
        raise ValueError("相邻管口位移不一致，停止视觉修正")
    for uv, r in ((uv0, ref), (uv1, cur)):
        hull = cv2.convexHull(uv[good].astype(np.float32))
        if cv2.contourArea(hull) <= 0 or cv2.pointPolygonTest(hull, tuple(r["pixel_uv"]), False) < 0:
            raise ValueError("共同管口未包围目标槽，停止视觉修正")
    shift = np.median(delta[good], axis=0)
    motion = ((f1 - f0) @ np.r_[finite_vector(offset, 3, "TCP"), 1.])[:2]
    residual = shift - motion
    decision = residual if verify else shift
    result = dict(slot=prior["slot"], common_rims=len(labels), inliers=int(good.sum()),
                  reference=file_reference(empty / "refined/refinement.json"),
                  measurement=file_reference(loaded / "refined/refinement.json"),
                  image_frame_number=frame1["image_frame_number"],
                  image_host_monotonic_s=frame1["image_host_monotonic_s"],
                  inlier_limit_m=RIM_INLIER_M, inlier_labels=np.asarray(labels)[good].tolist(),
                  rim_shifts_xy_m=dict(zip(labels, delta.tolist())),
                  flange_delta_xyz_m=(f1[:3, 3] - f0[:3, 3]).tolist(),
                  flange_delta_rotation=(f0[:3, :3].T @ f1[:3, :3]).tolist(),
                  shift_xy_m=shift.tolist(), measured_tcp_delta_m=motion.tolist(),
                  residual_xy_m=residual.tolist(), verify=verify, limit_m=tolerance_m,
                  passed=bool(np.linalg.norm(decision) <= tolerance_m))
    if not result["passed"]:
        raise AlignmentLimitError(result, decision)
    return result


def measure_loaded(root: Path, view: Path, prior: dict, offset, tolerance_m: float,
                   *, verify: bool = False) -> dict:
    pose = json.loads((root / "aligned_pose.json").read_text())
    if pose["slot"] != prior["slot"] or not pose["alignment_confirmation"]["passed"]:
        raise ValueError("空爪视觉参考未通过")
    empty = root / "servo" / f"step_{pose['aligned_step_index']:03d}"
    try:
        result = register_loaded(empty, view, prior, offset, tolerance_m, verify=verify)
    except AlignmentLimitError as error:
        atomic_json(view / "loaded_alignment.json", dict(error.result, error=str(error)))
        raise
    except (ValueError, KeyError, OSError, FloatingPointError, np.linalg.LinAlgError) as error:
        atomic_json(view / "loaded_alignment.json", dict(verify=verify, passed=False, error=str(error)))
        raise
    atomic_json(view / "loaded_alignment.json", result)
    return result


class _HoverOverLimit(ValueError):
    """Geometrically consistent frames, with at least one failed confirmation."""


def cross_check_hover(root, view, prior, offset, limit_m, frames):
    """Reproject the same three held views against the two earlier empty confirmations."""
    pose = json.loads((root / "aligned_pose.json").read_text())
    confirmation = pose["alignment_confirmation"]
    steps = confirmation["step_indices"]
    if (not confirmation["passed"] or confirmation["motion_commands_during_confirmation"] != 0
            or len(steps) != 3 or not steps[0] < steps[1] < steps[2] == pose["aligned_step_index"]
            or pose["slot"] != prior["slot"]):
        raise ValueError("空爪复核需要同轮无运动的三张确认图")
    refs = [root / "servo" / f"step_{i:03d}" for i in steps]
    if frames[0]["reference"] != file_reference(refs[-1] / "refined/refinement.json"):
        raise ValueError("持管高位主参考不匹配")
    stamps = [_view(ref, prior)[-1] for ref in refs]
    for prev, cur in zip(stamps, stamps[1:]):
        if not (prev["image_frame_number"] < cur["image_frame_number"]
                and prev["image_host_monotonic_s"] < cur["image_host_monotonic_s"]):
            raise ValueError("空爪复核参考帧重复或乱序")
    # Recompute all primary measurements when validating a recovered run before descent.
    if len(frames) == 5:
        for i, frame in enumerate(frames):
            current = view if not i else view.parent / f"hover_recheck_{i}"
            try:
                actual = register_loaded(refs[-1], current, prior, offset, limit_m)
            except AlignmentLimitError as error:
                actual = error.result
            if actual != frame:
                raise ValueError("追加复核主参考测量记录不一致")
    checks = []
    for ref in refs[:-1]:
        for i, frame in enumerate(frames[:3]):
            current = view if not i else view.parent / f"hover_recheck_{i}"
            try:
                check = register_loaded(ref, current, prior, offset, limit_m)
            except AlignmentLimitError as error:
                check = error.result
            if any(check[k] != frame[k] for k in ("measurement", "image_frame_number",
                                                 "image_host_monotonic_s", "slot")):
                raise ValueError("交叉复核持管帧不匹配")
            checks.append(check)
    return checks


def _consistent(shifts):
    spread = float(np.max(np.linalg.norm(shifts[:, None] - shifts, axis=2)))
    if spread > HOVER_SPREAD_M or (len(shifts) > 1 and np.any(shifts @ shifts.T <= 0)):
        raise ValueError(f"持管高位复测方向或位移不一致，最大差 {spread * 1000:.3f} mm")
    return spread


def _isolated(frames, checks, limit_m):
    if len(checks) != 6 or sum(not f["passed"] for f in frames[:3]) != 1 or not frames[0]["passed"]:
        return False
    if not all(f["passed"] and np.linalg.norm(f["shift_xy_m"]) <= limit_m for f in checks):
        return False
    _consistent(np.array([f["shift_xy_m"] for f in frames + checks]))
    return True


def hover_decision(frames: list[dict], limit_m: float, checks=None) -> dict:
    """Extra confirmations are allowed only for one isolated failed recheck."""
    if not frames or not np.isfinite(limit_m) or limit_m <= 0:
        raise ValueError("持管高位复测记录或限值无效")
    first = frames[0]
    shifts = np.array([finite_vector(f["shift_xy_m"], 2, "hover XY") for f in frames])
    norms = np.array([np.linalg.norm(shift) for shift in shifts])
    count = 3 if norms[0] > min(HOVER_SINGLE_M, limit_m) else 1
    if count == 3 and len(frames) == 5 and checks:
        count = 5
    if len(frames) != count:
        raise ValueError("持管高位复测帧数不足或异常")
    for f, norm in zip(frames, norms):
        if (f["verify"] or f["slot"] != first["slot"] or f["reference"] != first["reference"]
                or f["limit_m"] != limit_m or f["passed"] != bool(norm <= limit_m)):
            raise ValueError("持管高位复测参考或限值不一致")
    for prev, cur in zip(frames, frames[1:]):
        if not (cur["measurement"] != prev["measurement"]
                and cur["image_host_monotonic_s"] > prev["image_host_monotonic_s"]
                and cur["image_frame_number"] > prev["image_frame_number"]):
            raise ValueError("持管高位复测必须使用独立新帧")
    spread = _consistent(shifts)
    if count == 5:
        if not _isolated(frames, checks, limit_m) or np.any(norms[3:] > limit_m):
            raise ValueError("持管高位追加复核未通过，保持夹持")
        accepted = shifts[3:]
    elif np.any(norms[1:] > limit_m):
        raise _HoverOverLimit(f"持管高位复测修正量超限 {norms * 1000} mm")
    else:
        accepted = shifts[norms <= limit_m]
    shift = accepted.mean(axis=0)
    if not np.linalg.norm(shift) <= limit_m:
        raise ValueError("持管高位合成修正量超限")
    return dict(slot=first["slot"], verify=False, passed=True, limit_m=limit_m,
                reference=first["reference"], measurement=frames[-1]["measurement"],
                shift_xy_m=shift.tolist(), maximum_pairwise_distance_m=spread,
                frame_count=count, accepted_count=len(accepted), frames=frames,
                **({"cross_checks": checks} if count == 5 else {}))


def confirm_hover(root: Path, view: Path, prior: dict, offset, limit_m: float, recapture) -> dict:
    """Capture extra settled views only outside the original single-frame range."""
    frames = []
    report = view / "loaded_hover_review.json"
    review = {}

    def capture(index):
        current = view if index == 0 else view.parent / f"hover_recheck_{index}"
        if index:
            recapture(current)
        try:
            result = measure_loaded(root, current, prior, offset, limit_m)
        except AlignmentLimitError as error:
            result = error.result
        frames.append(result)

    try:
        capture(0)
        if np.linalg.norm(frames[0]["shift_xy_m"]) > min(HOVER_SINGLE_M, limit_m):
            capture(1)
            capture(2)
        try:
            decision = hover_decision(frames, limit_m)
        except _HoverOverLimit as failure:
            review["primary_norms_mm"] = [float(np.linalg.norm(f["shift_xy_m"]) * 1000) for f in frames]
            try:
                checks = cross_check_hover(root, view, prior, offset, limit_m, frames)
            except (KeyError, TypeError, ValueError, OSError, FloatingPointError, np.linalg.LinAlgError) as exc:
                review["cross_check_error"] = str(exc)
                raise ValueError(f"{failure}，独立参考不可用，保持夹持") from exc
            review["cross_checks"] = checks
            review["over_limit_count"] = sum(not f["passed"] for f in frames + checks)
            if not _isolated(frames, checks, limit_m):
                raise ValueError(f"{failure}，9 次配准中 {review['over_limit_count']} 次超限，保持夹持")
            capture(3)
            if not frames[-1]["passed"]:
                raise ValueError("持管高位追加首帧超限，保持夹持")
            capture(4)
            decision = hover_decision(frames, limit_m, checks)
    except (ValueError, RuntimeError, KeyError, OSError, FloatingPointError, np.linalg.LinAlgError) as error:
        atomic_json(report, dict(passed=False, limit_m=limit_m, frames=frames, error=str(error), **review))
        raise
    atomic_json(report, decision)
    return decision
