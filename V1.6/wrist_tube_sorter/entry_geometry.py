"""Physical entry edges in an unchanged D415 view, independent of red caps."""

from __future__ import annotations

from hashlib import sha256
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from .adaptive_learning import model_path


def line_x(points):
    """Fit x(y) for a measured wall, rejecting horizontal/degenerate edges."""
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all() or np.ptp(p[:, 1]) < 3:
        raise RuntimeError("entry wall has insufficient measured vertical extent")
    slope, intercept = np.polyfit(p[:, 1], p[:, 0], 1)
    return float(slope), float(intercept)


def gate_line(points):
    """Return a normalized image line a*x+b*y+c=0."""
    p = np.asarray(points, float)
    v = np.cross([*p[0], 1.0], [*p[1], 1.0])
    length = np.linalg.norm(v[:2])
    if not np.isfinite(v).all() or length < 3:
        raise RuntimeError("entry gate is degenerate")
    return (v / length).tolist()


def validate_polygon(polygon, size):
    """Require four actual inner corners, far-left clockwise in the image."""
    p = np.asarray(polygon, float)
    w, h = size
    if (p.shape != (4, 2) or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p[:, 0] >= w) or np.any(p[:, 1] >= h)
            or not cv2.isContourConvex(p.astype(np.float32))
            or cv2.contourArea(p.astype(np.float32)) < 30
            or p[[0, 3], 0].mean() >= p[[1, 2], 0].mean()
            or p[:2, 1].mean() >= p[2:, 1].mean()):
        raise ValueError("inner corners must be far-left, far-right, near-right, near-left")
    line_x(p[[0, 3]])
    line_x(p[[1, 2]])
    return p


def geometry_context(config, box_id, slot):
    """Bind geometry to a physical serial/profile and a semantic slot."""
    side = config["side_camera"]
    corners = np.asarray(side["grid_centers_px"][str(box_id)], np.float32)
    transform = cv2.getPerspectiveTransform(
        np.asarray([[0, 0], [9, 0], [9, 9], [0, 9]], np.float32), corners)
    column = int(slot[1:]) - 1
    # These two crossbars are only search priors. Current white wall pixels
    # must validate their positions before they can replace the configured Y.
    bars = []
    for c in (column - 0.5, column + 0.5):
        points = cv2.perspectiveTransform(np.asarray([[[c, 0]], [[c, 9]]], np.float32),
                                         transform).reshape(2, 2)
        bars.append(gate_line(points))
    rack_polygon = cv2.perspectiveTransform(np.asarray([
        [[[-.6, -.6], [-.6, 9.6], [9.6, 9.6], [9.6, -.6]]]], np.float32).reshape(1, 4, 2),
        transform)[0].tolist()
    return {"serial": str(side["serial"]), "size": [side["width"], side["height"]],
            "box": int(box_id), "slot": str(slot), "crossbar_priors": bars,
            "rack_polygon_px": rack_polygon}


def _visible_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red = (((hsv[..., 0] < 18) | (hsv[..., 0] > 162)) & (hsv[..., 1] > 80))
    blocked = cv2.dilate((red | (hsv[..., 2] < 70)).astype(np.uint8),
                         np.ones((5, 5), np.uint8)) > 0
    white = (hsv[..., 1] < 85) & (hsv[..., 2] > 100) & ~blocked
    yellow = ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 40)
              & (hsv[..., 1] > 90) & (hsv[..., 2] > 65))
    return white, yellow, blocked


def _robust_line(points, vertical=True, residual_limit=1.2):
    p = np.asarray(points, float)
    independent, dependent = (p[:, 1], p[:, 0]) if vertical else (p[:, 0], p[:, 1])
    # Specular floor patches and wall intersections are outliers. Starting
    # with ordinary least squares can erase the real narrow wall consensus.
    candidates = []
    for i, j in combinations(range(len(p)), 2):
        span = independent[j]-independent[i]
        if abs(span) < 32:
            continue
        slope = (dependent[j]-dependent[i])/span
        if abs(slope) > .4:
            continue
        intercept = dependent[i]-slope*independent[i]
        selected = np.abs(slope*independent+intercept-dependent) <= residual_limit
        if selected.sum() >= 6:
            candidates.append((int(selected.sum()), float(np.ptp(independent[selected])), selected))
    if not candidates:
        raise RuntimeError("entry edge lacks distributed direct support")
    keep = max(candidates, key=lambda item: item[:2])[2]
    for _ in range(4):
        if keep.sum() < 6 or np.ptp(independent[keep]) < 32:
            raise RuntimeError("entry edge lacks distributed direct support")
        coef = np.polyfit(independent[keep], dependent[keep], 1)
        residual = np.abs(np.polyval(coef, independent) - dependent)
        keep = residual <= residual_limit
    if keep.sum() < 6 or np.ptp(independent[keep]) < 32:
        raise RuntimeError("entry edge consensus is insufficient")
    return tuple(map(float, coef)), max(0.5, float(residual[keep].max())), p[keep].tolist()


def measure_shaft_geometry(labels, index, tip_x, tip_y):
    """Estimate the lower body's axis/width, excluding the gripper and round tip."""
    points, widths = [], []
    for y in range(max(0, int(tip_y)-42), max(0, int(tip_y)-6), 2):
        xs = np.flatnonzero(labels[y] == index)
        groups = [v for v in np.split(xs, np.flatnonzero(np.diff(xs)>1)+1)
                  if 18 <= len(v) <= 36 and abs(v.mean()-tip_x) < 12]
        if len(groups) != 1:
            continue
        group = groups[0]
        points.append([.5*(group[0]+group[-1]), y])
        widths.append(float(group[-1]-group[0]))
    if len(points) < 8 or np.ptp(np.asarray(points)[:, 1]) < 24:
        return None
    p = np.asarray(points)
    slope, intercept = np.polyfit(p[:, 1], p[:, 0], 1)
    residual = float(np.max(np.abs(p[:, 0]-(slope*p[:, 1]+intercept))))
    if residual > 1.0 or np.ptp(widths) > 4:
        return None
    return {"dx_dy": float(slope), "width_px": float(np.max(widths)),
            "residual_px": max(.5, residual), "support": points}


def _wall_inner(image, line, plane_y, side, white, yellow, blocked):
    """Measure a thin white wall's inner edge, excluding tool/cap pixels."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float)
    h, w = gray.shape
    points = []
    for y in range(max(8, int(plane_y) - 56), min(h - 8, int(plane_y) + 136), 4):
        x = int(round(line[0] * y + line[1]))
        lo, hi = max(2, x - 8), min(w - 2, x + 9)
        if hi - lo < 12:
            continue
        profile = np.median(gray[y - 1:y + 2, lo:hi], axis=0)
        mask = np.mean(white[y - 1:y + 2, lo:hi], axis=0) >= 2/3
        # Require a local ridge, not a broad horizontal crossbar or red highlight.
        baseline = float(np.median(profile))
        bright = mask & (profile >= baseline + 8)
        indexes = np.flatnonzero(bright)
        runs = [v for v in np.split(indexes, np.flatnonzero(np.diff(indexes) > 1) + 1)
                if 1 <= len(v) <= 9]
        if not runs:
            continue
        runs.sort(key=lambda v: abs(float(v.mean()) + lo - x))
        if len(runs) > 1 and abs(runs[0].mean() - runs[1].mean()) < 3:
            continue
        run = runs[0]
        edge = int(run[-1] + lo) if side == "left" else int(run[0] + lo)
        outside = edge + (1 if side == "left" else -1)
        if blocked[y, outside] or abs(profile[edge-lo] - gray[y, outside]) < 5:
            continue
        points.append([edge + (0.5 if side == "left" else -0.5), y])
    if len(points) < 6:
        raise RuntimeError("entry inner wall is occluded")
    return _robust_line(points)


def _crossbar(image, prior, white, blocked):
    """Validate a slot's front/back crossbar from visible white edge pixels."""
    a, b, c = prior
    if abs(b) < 0.2:
        raise RuntimeError("entry crossbar prior is degenerate")
    h, w = white.shape
    points = []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float)
    for x in range(int(w * .2), int(w * .85), 5):
        expected = -(a*x+c)/b
        lo, hi = max(3, int(expected)-7), min(h-3, int(expected)+8)
        if hi-lo < 10:
            continue
        profile = np.median(gray[lo:hi, x-1:x+2], axis=1)
        valid = np.mean(white[lo:hi, x-1:x+2], axis=1) >= 2/3
        peaks = [i for i in range(1, len(profile)-1) if valid[i]
                 and profile[i] > np.median(profile)+8
                 and profile[i] >= profile[i-1] and profile[i] > profile[i+1]
                 and not blocked[lo+i, x]]
        if peaks:
            points.append([x, min(peaks, key=lambda i: abs(lo+i-expected))+lo])
    if len(points) < 8:
        raise RuntimeError("entry crossbar lacks visible support")
    line, uncertainty, support = _robust_line(points, vertical=False)
    return gate_line([[0, line[1]], [w-1, line[0]*(w-1)+line[1]]]), uncertainty, support


class EntryReference:
    """Track annotated inner corners using distributed fixed rack features."""

    def __init__(self, path, context):
        path = model_path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data.get("version") != 1 or str(data.get("serial")) != context["serial"]
                or data.get("size") != context["size"] or data.get("box") != context["box"]):
            raise ValueError("D415 entry reference camera/profile/box contract changed")
        image_path = Path(data["image"])
        self.image = cv2.imread(str(image_path if image_path.is_absolute() else path.parent/image_path))
        if self.image is None or list(self.image.shape[1::-1]) != context["size"]:
            raise ValueError("D415 entry reference image is unavailable or changed")
        if data.get("image_sha256") and sha256(self.image.tobytes()).hexdigest() != data["image_sha256"]:
            raise ValueError("D415 entry reference image content changed")
        self.slots = {slot: validate_polygon(value, context["size"])
                      for slot, value in data["slots"].items()}
        self.uncertainty = float(data.get("annotation_uncertainty_px", 1.0))
        if not 0.5 <= self.uncertainty <= 3:
            raise ValueError("entry reference annotation uncertainty must be 0.5..3 px")
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        white, yellow, _ = _visible_mask(self.image)
        visible = cv2.dilate((white | yellow).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        mask = (visible & (np.indices(white.shape)[0] > self.image.shape[0]*.48))
        if context.get("rack_polygon_px") is not None:
            rack_mask = np.zeros_like(white, np.uint8)
            cv2.fillConvexPoly(rack_mask, np.rint(context["rack_polygon_px"]).astype(np.int32), 1)
            mask &= rack_mask > 0
        self.points = cv2.goodFeaturesToTrack(self.gray, 160, .02, 8,
                                             mask=mask.astype(np.uint8)*255)

    def measure(self, image, slot):
        if slot not in self.slots or self.points is None:
            raise RuntimeError("entry reference lacks this slot or distributed rack features")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None,
                                                   winSize=(21, 21), maxLevel=2)
        if tracked is None or status is None:
            raise RuntimeError("entry reference optical flow failed")
        returned, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, tracked, None,
                                                        winSize=(21, 21), maxLevel=2)
        if returned is None or back_status is None:
            raise RuntimeError("entry reference reverse optical flow failed")
        white, yellow, _ = _visible_mask(image)
        p, q = self.points.reshape(-1, 2), tracked.reshape(-1, 2)
        inside = ((q[:, 0] >= 0) & (q[:, 0] < image.shape[1])
                  & (q[:, 1] >= 0) & (q[:, 1] < image.shape[0]))
        indexes = np.rint(q).astype(int)
        indexes[:, 0] = np.clip(indexes[:, 0], 0, image.shape[1]-1)
        indexes[:, 1] = np.clip(indexes[:, 1], 0, image.shape[0]-1)
        visible = cv2.dilate((white | yellow).astype(np.uint8), np.ones((3, 3), np.uint8))[
            indexes[:, 1], indexes[:, 0]] > 0
        keep = (status.ravel().astype(bool) & back_status.ravel().astype(bool) & inside & visible
                & (np.linalg.norm(returned.reshape(-1, 2)-p, axis=1) <= .7)
                & (np.linalg.norm(q-p, axis=1) <= 10))
        if keep.sum() < 10:
            raise RuntimeError("entry reference registration lacks visible rack features")
        transform, inliers = cv2.findHomography(p[keep], q[keep], cv2.RANSAC, 1.0)
        if transform is None or inliers is None:
            raise RuntimeError("entry reference registration failed")
        p, q = p[keep][inliers.ravel() > 0], q[keep][inliers.ravel() > 0]
        if len(p) < 10 or np.ptp(p[:, 0]) < 100 or np.ptp(p[:, 1]) < 60:
            raise RuntimeError("entry reference registration is not spatially distributed")
        projected = cv2.perspectiveTransform(p.astype(np.float32)[None], transform)[0]
        residual = float(np.linalg.norm(projected-q, axis=1).max())
        polygon = cv2.perspectiveTransform(self.slots[slot].astype(np.float32)[None], transform)[0]
        polygon = validate_polygon(polygon, list(image.shape[1::-1]))
        if residual > 1.2 or np.max(np.linalg.norm(polygon-self.slots[slot], axis=1)) > 10:
            raise RuntimeError("entry rack moved beyond its fixed-view reference")
        return polygon, self.uncertainty + residual, {"registration_points": len(p),
                                                      "registration_residual_px": residual}


def prepare_entry_reference(config, box_id, slot):
    """Bind an optional measured reference even without the height module."""
    servo = config["side_camera"].get("servo") or {}
    servo.pop("_entry_reference", None)
    servo.pop("_entry_geometry_context", None)
    settings = servo.get("entry_geometry", {})
    if not settings.get("enabled", False):
        return
    context = geometry_context(config, box_id, slot)
    servo["_entry_geometry_context"] = context
    reference_path = settings.get("reference_path")
    if reference_path and model_path(reference_path).exists():
        servo["_entry_reference"] = EntryReference(reference_path, context)


def _validate_inner_spacing(result, plane_y):
    for y in (plane_y-20, plane_y, plane_y+20):
        gap = result["inner_lines"][1][0]*y+result["inner_lines"][1][1] - (
            result["inner_lines"][0][0]*y+result["inner_lines"][0][1])
        if not 10 <= gap <= 60:
            raise RuntimeError("measured entry inner walls have implausible spacing")


def measure_registered_inner_geometry(image, plane_y, servo):
    """Measure annotated walls before any uncertain lattice selection."""
    if not servo.get("entry_geometry", {}).get("enabled", False):
        return None
    reference = servo.get("_entry_reference")
    if reference is None:
        return None
    context = servo.get("_entry_geometry_context")
    if context is None:
        raise RuntimeError("D415 entry reference lacks its camera/slot context")
    if context["slot"] not in reference.slots:
        return None
    polygon, uncertainty, evidence = reference.measure(image, context["slot"])
    left, right = line_x(polygon[[0, 3]]), line_x(polygon[[1, 2]])
    gate = gate_line([polygon[[0, 3]].mean(axis=0), polygon[[1, 2]].mean(axis=0)])
    result = {"inner_lines": [left, right], "gate_line": gate,
              "uncertainty_px": uncertainty, "gate_uncertainty_px": uncertainty,
              "source": "registered_inner_corners", "polygon": polygon.tolist(), **evidence}
    _validate_inner_spacing(result, plane_y)
    return result


def measure_inner_geometry(image, lines, plane_y, servo, diagnostics):
    """Prefer actual inner edges; preserve conservative uncertainty on fallback."""
    settings = servo.get("entry_geometry", {})
    if not settings.get("enabled", False):
        return None
    context = servo.get("_entry_geometry_context")
    plane_uncertainty = float(settings.get("unmeasured_plane_uncertainty_px", 3.0))
    if not np.isfinite(plane_uncertainty) or not 2 <= plane_uncertainty <= 10:
        raise ValueError("unmeasured entry plane uncertainty must be 2..10 px")
    result = measure_registered_inner_geometry(image, plane_y, servo)
    if result is None:
        white, yellow, blocked = _visible_mask(image)
        try:
            left, ul, lp = _wall_inner(image, lines[0], plane_y, "left", white, yellow, blocked)
            right, ur, rp = _wall_inner(image, lines[1], plane_y, "right", white, yellow, blocked)
        except RuntimeError as error:
            diagnostics["inner_geometry_unavailable"] = str(error)
            return None
        result = {"inner_lines": [left, right], "uncertainty_px": max(ul, ur)+.5,
                  "source": "direct_inner_edges", "wall_support": [lp, rp],
                  "gate_line": [0, 1, -float(plane_y)],
                  "gate_uncertainty_px": plane_uncertainty}
        if context is not None:
            try:
                bars = [_crossbar(image, v, white, blocked) for v in context["crossbar_priors"]]
                # Average current front/back wall center positions locally;
                # the extra 0.5 px covers within-cell perspective interpolation.
                gates = np.asarray([v[0] for v in bars])
                gates *= np.sign(gates[:, 1:2])
                gate = gates.mean(axis=0)
                gate /= np.linalg.norm(gate[:2])
                if abs(gate[1]) < .2 or abs(-(gate[0]*image.shape[1]/2+gate[2])/gate[1]-plane_y) > 12:
                    raise RuntimeError("entry crossbars disagree with the semantic column")
                result.update(gate_line=gate.tolist(), gate_uncertainty_px=max(v[1] for v in bars)+.5,
                              crossbar_support=[v[2] for v in bars])
            except RuntimeError as error:
                result["gate_fallback_reason"] = str(error)
    _validate_inner_spacing(result, plane_y)
    diagnostics["inner_geometry"] = result
    return result
