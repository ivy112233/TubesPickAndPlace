"""Differential shaft/slot alignment for the fixed 640x480 red-cap workstation."""

import json

import cv2
import numpy as np

from tube_sorting.common.calibration.camera.records import checked_reference, file_reference
from tube_sorting.common.calibration.camera.transforms import rigid
from tube_sorting.common.recording.storage import atomic_json, json_value
from tube_sorting.common.workflow.central_heights import ALIGN_Z_M, XY_ALIGN_Z_M
from tube_sorting.common.workflow.central_auto import check_vertical_z
from tube_sorting.common.workflow.loaded_alignment import _rims, _view
from tube_sorting.common.workflow.types import finite_vector

# Reflections move inside the shaft. Fit the two outer transitions together.
# Same mount on 20261215, stable E4 transfer 200956. The reference is an
# empirical image feature, NOT an absolute 3-D tip or angle calibration.
CAMERA = "405506dc824a56096a898c202cf1d723d9d48a2794aceca685d5201e65903dc9"
REFERENCE_U = 343.5
SAMPLE_V = 291
# Existing central near-target minimum command in slot_approach.yaml.
MIN_STEP_M = .00025
LOW_VIEWS = ("upright_view", "tube_slot_check_2", "tube_slot_check_3")


def _continuous_path(scores):
    """Maximise total evidence for both edges, permitting one pixel per row.

    A 3x3 neighbourhood in (left, right) forbids the 16 px single-row
    switches between shaft, dividers and caps seen on E4.
    """
    kernel = np.ones((3, 3), np.uint8)
    for row in range(1, len(scores)):
        scores[row] += cv2.dilate(scores[row-1], kernel, borderType=cv2.BORDER_REPLICATE)
    if not np.isfinite(scores[-1].max()):
        raise ValueError("找不到连续的左右管身轮廓")
    i, j = np.unravel_index(scores[-1].argmax(), scores[-1].shape)
    path = [(i, j)]
    for row in scores[-2::-1]:
        x, y = max(i-1, 0), max(j-1, 0)
        near = row[x:i+2, y:j+2]
        u, v = np.unravel_index(near.argmax(), near.shape)
        i, j = x+u, y+v
        path.append((i, j))
    return np.array(path[::-1]).T


def _line(rows, edge):
    """Theil-Sen line, intercept at the sample row and slope in px/px."""
    i, j = np.triu_indices(len(rows), 1)
    slope = np.median((edge[j] - edge[i]) / (rows[j] - rows[i]))
    return np.array([np.median(edge - slope * (rows - SAMPLE_V)), slope])


def _coverage(rows, mask):
    if mask.sum() <= len(rows) // 2 or min(rows[mask]) >= SAMPLE_V or max(rows[mask]) <= SAMPLE_V:
        raise ValueError("管身双侧有效轮廓不足，无法复核")


def detect_axis(image, reference=None):
    """Fit shaft centres in the visible strip between the adjacent caps and jaws."""
    if image is None or image.shape != (480, 640, 3):
        raise ValueError("管轴检测需要固定工位 640×480 彩色图像")
    # A red tube between two dark fingers must be present below the fit band.
    bands = [image[350:385, a:b].astype(float) for a, b in ((310, 323), (334, 365), (379, 390))]
    reds = [np.median(band[:, :, 2] - band[:, :, 1]) for band in bands]
    if not reds[1] > max(0., reds[0], reds[2]):
        raise ValueError("夹指之间未检出红色管帽")
    rows = np.arange(271, 312)
    strip = cv2.GaussianBlur(image[268:315].astype(float), (5, 5), 1)[3:-3]
    diff = strip[:, 4:] - strip[:, :-4]
    bg = diff[:, :, :2].mean(axis=2)
    red = diff[:, :, 2]
    # The left edge enters the reflected band. The right enters a red cap
    # or a grey divider. Do not use the dark core's reflection as an edge.
    left, right = np.arange(305, 327), np.arange(361, 385)
    # At 257 mm the grey grid can replace the red background. A fall
    # in red intensity is independent evidence of the left silhouette.
    a = (bg if reference is None else np.maximum(bg, -red))[:, left - 2]
    b = np.maximum(red - .5 * bg, bg)[:, right - 2]
    # Weak or one-sided edges cannot pull the path away from valid neighbouring rows.
    noise = np.median(np.abs(diff[:, 303:385]), axis=(1, 2))
    ix = np.arange(len(rows))
    centres = (left[:, None]+right[None,:])//2
    outside = (strip[:, left-4, 2][:, :, None] + strip[:, right+4, 2][:, None, :])/2
    valid = ((np.minimum(a[:, :, None], b[:, None, :]) > noise[:, None, None])
             & (strip[:, centres, 2] < outside))
    score = np.where(valid, a[:, :, None] + b[:, None, :], 0.)
    # Observed outer width on E4 and D5, perspective widening toward the fingers.
    width = right[None, :] - left[:, None]
    expected = 58 + (rows - 276) * .2
    if reference is not None:
        # Transport the observed width profile, not the absolute centre.
        # A displaced tube must still be free to move in the search strip.
        w, dw = np.subtract(reference["right_line"], reference["left_line"])
        expected = w + dw * (rows - SAMPLE_V)
    score[abs(width - expected[:, None, None]) > 5] = -np.inf
    i, j = _continuous_path(score)
    l, r = left[i], right[j]
    centre = (l + r) / 2
    ok = valid[ix, i, j]
    _coverage(rows, ok)
    # Same median/MAD rule as close_rack. Only use paired inliers.
    keep = ok.copy()
    for edge in (l, r):
        x, slope = _line(rows[ok], edge[ok])
        errors = abs(edge - x - slope * (rows - SAMPLE_V))
        keep &= errors <= max(1., 3 * 1.4826 * np.median(errors[ok]))
    _coverage(rows, keep)
    left_line, right_line = [_line(rows[keep], side[keep]) for side in (l, r)]
    u, slope = (left_line + right_line) / 2
    residual = abs(centre[keep] - u - slope * (rows[keep] - SAMPLE_V))
    return dict(u=float(u), v=SAMPLE_V, du_dv=float(slope), support=int(keep.sum()),
                left_line=left_line.tolist(), right_line=right_line.tolist(),
                rejected_rows=rows[~keep].tolist(), median_error_px=float(np.median(residual)),
                edges_uv=np.c_[l[keep], r[keep], rows[keep]].tolist())


def _cap_band(image):
    # The red/shaft transition is between the fingers. Exclude both jaws.
    return image[:, :, 2].astype(np.float32) - image[:, :, 1]


def _seam(band):
    red = band[290:373, 334:365].mean(axis=1)
    jump = red[6:] - red[:-6]
    if jump.max() <= 0:
        raise ValueError("未检出管帽交界")
    return int(293 + jump.argmax())


def track_cap(reference, current):
    """Compare template displacement with an independent vertical colour transition."""
    old, new = _cap_band(reference), _cap_band(current)
    template = old[307:345, 332:368]
    # Search beyond the 21 px axial movement seen in the D5 insert.
    scores = cv2.matchTemplate(new[279:373, 322:378], template, cv2.TM_CCOEFF_NORMED)
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    if (np.ptp(template) == 0 or not scores[y, x] > 0 or x in (0, scores.shape[1]-1)
            or y in (0, scores.shape[0]-1)):
        raise ValueError("管帽特征丢失或超出跟踪窗口")
    return dict(shift_uv=[int(x)-10, int(y)-28], seam_shift_px=_seam(new)-_seam(old))


def slot_offset(root, prior, reference):
    """Backproject the observed and taught edge midpoint on the divider plane."""
    pose = json.loads((root / "aligned_pose.json").read_text())
    empty = root / "servo" / f"step_{pose['aligned_step_index']:03d}"
    ref, _, camera, k, _ = _view(empty, prior)
    path = empty / "boundary/boundary.json"
    edge = json.loads(path.read_text())
    taught = json.loads(checked_reference(reference, root).read_text())
    if (edge["status"] != "candidate" or edge["slot"] != prior["slot"] or edge["box_id"] != 2
            or checked_reference(edge["sources"]["frame"], path.parent) != (empty / "current/frame.json").resolve()
            or taught["camera_signature"] != prior["camera_signature"]
            or taught["target_feature"] != "lower_boundary_midpoint"
            or taught["operator_confirmed_physically_aligned"] is not True):
        raise ValueError("本轮槽线与示教来源不一致")
    mid = finite_vector(edge["midpoint_uv"], 2, "slot midpoint")
    desired = finite_vector(taught["desired_uv"], 2, "taught midpoint")
    if not np.allclose(mid - desired, pose["final_error_uv"], atol=1e-6):
        raise ValueError("空爪末帧与槽线误差不一致")
    grid = camera @ rigid(ref["T_camera_rack"])
    grid[:3, 3] += grid[:3, 2] * prior["rack_xyz_m"][2]
    observed, target = _rims(np.array([mid, desired]), camera, k, grid)
    return observed - target, file_reference(path)


def measure(root, view, dest, profile, review, *, high, save=True, reference=None):
    prior = dest["prior"]
    _, flange, cam, k, frame = _view(view, prior)
    check_vertical_z(flange[:3, 3], [0, 0, XY_ALIGN_Z_M if high else ALIGN_Z_M])
    if (prior["camera_signature"] != CAMERA or not review["passed"] or not review["verify"]
            or review["slot"] != dest["slot"] or review["reference"] != dest["loaded_alignment"]["reference"]
            or review["image_host_monotonic_s"] != frame["image_host_monotonic_s"]
            or review["measurement"] != file_reference(view / "refined/refinement.json")):
        raise ValueError("持管相机、参考帧或配准结果不匹配")
    edge_xy, boundary = slot_offset(root, prior, profile["tube_slot"])
    image = cv2.imread(str(checked_reference(frame["image"], view / "current")))
    if (high and reference is not None) or (not high and reference is None):
        raise ValueError("低位必须使用本轮高位参考")
    axis = detect_axis(image, None if high else reference["axis"])
    cap = None
    if not high:
        if not reference["high"] or reference["slot"] != dest["slot"]:
            raise ValueError("本轮管帽参考与目标槽不一致")
        original = cv2.imread(str(checked_reference(reference["image"], root)))
        if original is None or original.shape != image.shape:
            raise ValueError("管帽参考图像无效")
        cap = track_cap(original, image)
    # Intersect the reference ray with the nominal tool centre plane (flange Y=0).
    # Only the transverse component is observable from a shaft line. Keep the
    # longitudinal estimate from the taught edge and same-cycle registration.
    fc = rigid(prior["T_flange_camera"])
    ray = np.linalg.solve(k, [REFERENCE_U, SAMPLE_V, 1.])
    depth = -fc[1, 3] / (fc[1, :3] @ ray)
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError("持管投影深度无效")
    per_px = cam[:2, 0] * depth / k[0, 0]
    tube = (axis["u"] - REFERENCE_U) * per_px
    rack = finite_vector(review["residual_xy_m"], 2, "rack residual")
    correction = rack + edge_xy - tube
    value = json_value(dict(slot=dest["slot"], high=high, image=frame["image"], boundary=boundary,
                            frame_number=frame["image_frame_number"], timestamp=frame["image_host_monotonic_s"],
                            axis=axis, cap=cap, high_image=None if high else reference["image"],
                            reference_u=REFERENCE_U, flange=flange, per_px_m=per_px,
                            tube_xy_m=tube, edge_xy_m=edge_xy, rack_xy_m=rack, correction_xy_m=correction,
                            measured_tcp_delta_m=review["measured_tcp_delta_m"]))
    if save:
        atomic_json(view / "tube_slot.json", value)
    return value


def validate(m, limit, previous=None):
    """Reject ambiguous fits, stale frames and large shaft changes before moving."""
    axis = m["axis"]
    scale = np.linalg.norm(finite_vector(m["per_px_m"], 2, "image scale"))
    if not 0 < scale < limit:
        raise ValueError("持管像素比例无效")
    # Slope and fit residual are diagnostics. A fixed historical centre
    # alone cannot establish a slip. Compare against this grasp instead.
    if not np.isfinite([axis["u"], m["timestamp"], m["frame_number"]]).all():
        raise ValueError("管轴中心无效")
    if previous is not None:
        if (m["timestamp"] <= previous["timestamp"] or m["frame_number"] <= previous["frame_number"]
                or m["slot"] != previous["slot"]):
            raise ValueError("管槽复核帧重复或目标不一致")
        if scale * abs(axis["u"] - previous["axis"]["u"]) > limit:
            raise ValueError("持管轴线变化超限")
    return finite_vector(m["correction_xy_m"], 2, "tube-slot correction")


def bounded_step(m, initial, budget, limit):
    delta = validate(m, limit)
    if not np.isfinite(budget) or not 0 < budget <= .002:
        raise ValueError("管槽累计修正上限无效")
    if not m["high"]:
        raise ValueError("仅允许在高位修正")
    if np.linalg.norm(delta) <= MIN_STEP_M:
        return np.zeros(2)
    if (np.linalg.norm(delta) > limit
            or np.linalg.norm(initial) + np.linalg.norm(delta) > budget
            or np.linalg.norm(np.asarray(m["measured_tcp_delta_m"]) + delta) > budget):
        raise ValueError("管槽单步或累计修正量超限，保持夹持")
    return delta


def verify(m, prev, limit, *, report=None):
    delta = validate(m, limit, prev)
    if np.linalg.norm(delta) > limit:
        raise ValueError("管槽联合对准残差超限，保持夹持")
    if m["high"]:
        moved = (finite_vector(m["measured_tcp_delta_m"], 2, "new TCP")
                 - finite_vector(prev["measured_tcp_delta_m"], 2, "old TCP"))
        goal = finite_vector(prev["correction_xy_m"], 2, "command")
        step = np.linalg.norm(goal)
        tracking_error = np.linalg.norm(moved - goal)
        residual = np.linalg.norm(delta)
        motion_ok = bool(moved @ goal > 0 and tracking_error < step)
        vision_ok = bool(residual < step)
        if report is not None:
            report.update(measured_step_xy_mm=(moved * 1000).tolist(), tracking_error_mm=tracking_error * 1000,
                          residual_before_mm=step * 1000, residual_after_mm=residual * 1000,
                          motion_converged=motion_ok, vision_converged=vision_ok)
        if not motion_ok or not vision_ok:
            raise ValueError(f"274 mm 管槽复核失败，TCP 位移 {np.round(moved * 1000, 4)} mm，"
                             f"跟踪误差 {tracking_error * 1000:.3f} mm，机械收敛={motion_ok}，"
                             f"视觉残差 {step * 1000:.3f} → {residual * 1000:.3f} mm，"
                             f"视觉收敛={vision_ok}，不下降")


def verify_low(frames, reference, limit):
    """All low views must agree with the same final 274 mm grasp and with one another."""
    if len(frames) != len(LOW_VIEWS) or not reference["high"]:
        raise ValueError("缺少完整的管槽复核帧")
    for i, m in enumerate(frames):
        if m["high"] or m["high_image"] != reference["image"]:
            raise ValueError("管槽动态参考来源错误")
        verify(m, reference, limit)
        # Reuse the existing visual displacement budget in pixels. This
        # checks image consistency, not a calibrated 3-D length of slip.
        pixels = limit / np.linalg.norm(m["per_px_m"])
        shift = finite_vector(m["cap"]["shift_uv"], 2, "cap displacement")
        seam = m["cap"]["seam_shift_px"]
        if (not np.isfinite(seam) or np.linalg.norm(shift) > pixels
                or abs(seam) > pixels or abs(seam - shift[1]) > pixels):
            raise ValueError("管帽相对本轮高位参考发生位移或交界跟踪不一致")
        for other in frames[:i]:
            validate(m, limit, other)
            if (np.linalg.norm(shift - other["cap"]["shift_uv"]) > pixels
                    or abs(seam - other["cap"]["seam_shift_px"]) > pixels
                    or np.linalg.norm(np.subtract(m["correction_xy_m"], other["correction_xy_m"])) > limit):
                raise ValueError("低位多帧管帽或管槽位置不一致")


def restore_target(record, root, dest, profile, limit):
    """Bind the insert axis to the validated views from this exact hold."""
    origin = checked_reference(dest["aligned_pose"], root).parent
    initial = np.array(dest["loaded_alignment"]["shift_xy_m"])
    target = np.array(dest["physical_tcp_xyz_m"][:2])
    budget = profile["loaded_hover_limit_m"]

    def read(name, high, reference=None):
        view = root / name
        path = checked_reference(record["tube_slot"][name], root)
        if path != view / "tube_slot.json":
            raise ValueError("管槽复核来源错误")
        saved = json.loads(path.read_text())
        review = json.loads(checked_reference(record["tube_slot"][name + "_registration"], root).read_text())
        if name == "upright_view" and review != record["loaded_verification"]:
            raise ValueError("插管前配准记录不匹配")
        if saved != measure(origin, view, dest, profile, review, high=high, save=False, reference=reference):
            raise ValueError("管槽复核记录与图像不一致")
        return saved

    first = read("tube_slot_before", True)
    delta = bounded_step(first, initial, budget, limit)
    prev = first
    if np.linalg.norm(delta):
        prev = read("tube_slot_after", True)
        verify(prev, first, limit)
        target += np.array(first["measured_tcp_delta_m"]) + delta - initial
    verify_low([read(name, False, prev) for name in LOW_VIEWS], prev, limit)
    if not np.allclose(target, record["tube_slot"]["target_tcp_xy_m"], rtol=0, atol=1e-8):
        raise ValueError("插管目标与管槽修正记录不一致")
    return target
