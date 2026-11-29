"""Measure an empty D415 rack once and reuse its indexed divider rays."""

from hashlib import sha256
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from .adaptive_learning import model_path
from .entry_geometry import _crossbar, _visible_mask, gate_line
from .v1_placement_geometry import _frame_samples, _side_lattice_dividers


def _refine_divider(image, prior, y_range, servo):
    """Fit one wall from local white ridges without an equal-pitch constraint."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    contrast = gray - cv2.GaussianBlur(gray, (31, 1), 0)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    valid = (hsv[..., 1] < 90) & (hsv[..., 2] > 75)
    radius = int(servo.get("slot_line_tracking_radius_px", 15))
    minimum = float(servo.get("slot_line_min_contrast", 3.0))
    points = []
    for y in range(int(y_range[0]), int(y_range[1]) + 1, 4):
        expected = float(np.polyval(prior, y))
        lo = max(2, int(expected - radius))
        hi = min(image.shape[1] - 2, int(expected + radius) + 1)
        local_valid = valid[y - 4:y + 5]
        support = local_valid.sum(axis=0)
        profile = np.sum(np.where(local_valid, contrast[y - 4:y + 5], 0), axis=0)
        profile /= np.maximum(support, 1)
        peaks = [x for x in range(lo, hi) if support[x] >= 5
                 and profile[x] > minimum and profile[x] > profile[x - 1]
                 and profile[x] >= profile[x + 1]]
        if peaks:
            points.append([float(y), float(max(peaks, key=lambda x: profile[x]))])
    measured = np.asarray(points)
    if len(measured) < 5 or np.ptp(measured[:, 0]) < 40:
        raise RuntimeError("D415 independent divider lacks direct support")
    keep = np.ones(len(measured), dtype=bool)
    for _ in range(4):
        if keep.sum() < 5 or np.ptp(measured[keep, 0]) < 40:
            raise RuntimeError("D415 independent divider lacks geometric consensus")
        coef = np.polyfit(measured[keep, 0], measured[keep, 1], 1)
        residual = np.abs(np.polyval(coef, measured[:, 0]) - measured[:, 1])
        keep = residual <= 3.5
    if keep.sum() < 5 or np.ptp(measured[keep, 0]) < 40:
        raise RuntimeError("D415 independent divider lacks geometric consensus")
    return coef.tolist(), {
        "points_yx": measured[keep].tolist(),
        "max_residual_px": float(np.max(residual[keep])),
        "candidate_points_yx": measured.tolist(),
        "sampling": "independent_local_white_ridge",
        "seed_line": list(prior),
    }


def _fit_crossbar_intersection_boundary(crossbars, frames, inner_boundary,
                                        side, residual_limit=15.0):
    """Fit the slot boundary through crossbar/box intersections.

    The coloured outer frame is an aperture edge, not the 0/10 slot divider.
    Each visible white crossbar ends at the box wall; those endpoints are the
    direct observations for the first/last slot divider.  Some crossbars are
    partially occluded, so a small RANSAC-style pair search rejects endpoints
    that stop in the middle of the rack.
    """
    frame_lo = np.polyfit([item[0] for item in frames],
                          [item[1] for item in frames], 1)
    frame_hi = np.polyfit([item[0] for item in frames],
                          [item[2] for item in frames], 1)
    candidates = []
    for crossbar in crossbars:
        points = np.asarray(crossbar.get("points_xy", []), dtype=float)
        if len(points) < 2:
            continue
        x = float(np.min(points[:, 0]) if side == "left"
                  else np.max(points[:, 0]))
        y = float(np.mean(points[:, 1]))
        lo = float(np.polyval(frame_lo, y))
        hi = float(np.polyval(frame_hi, y))
        inner = float(np.polyval(inner_boundary, y))
        # Keep only endpoints in the strip between the aperture edge and the
        # adjacent directly measured white divider.
        # Endpoint support can stop a few pixels before the actual wall when
        # the white crossbar is clipped by a divider.  Keep a narrow band
        # around the measured strip, then let consensus reject outer-frame
        # endpoints and other partial runs.
        margin = 20.0
        if side == "left":
            valid = lo - margin <= x <= inner + margin
        else:
            valid = inner - margin <= x <= hi + margin
        if valid:
            candidates.append((y, x))
    if len(candidates) < 4:
        raise RuntimeError(
            f"D415 {side} slot boundary lacks crossbar intersection evidence"
        )
    samples = np.asarray(candidates, dtype=float)
    best = None
    for first in range(len(samples)):
        for second in range(first + 1, len(samples)):
            if abs(samples[second, 0] - samples[first, 0]) < 40.0:
                continue
            coef = np.polyfit(samples[[first, second], 0],
                              samples[[first, second], 1], 1)
            residual = np.abs(samples[:, 1] - np.polyval(coef, samples[:, 0]))
            keep = residual <= residual_limit
            score = (int(keep.sum()), -float(np.max(residual[keep])))
            if best is None or score > best[0]:
                best = (score, coef, keep, residual)
    if best is None or best[0][0] < 4:
        raise RuntimeError(
            f"D415 {side} slot boundary lacks crossbar consensus"
        )
    _, coef, keep, residual = best
    if np.ptp(samples[keep, 0]) < 40.0:
        raise RuntimeError(
            f"D415 {side} slot boundary lacks crossbar span"
        )
    # Refit all accepted intersections for the saved ray.
    coef = np.polyfit(samples[keep, 0], samples[keep, 1], 1)
    residual = np.abs(samples[:, 1] - np.polyval(coef, samples[:, 0]))
    return coef.tolist(), {
        "index_semantics": "crossbar_box_intersection",
        "points_yx": samples[keep].tolist(),
        "candidate_points_yx": samples.tolist(),
        "max_residual_px": float(np.max(residual[keep])),
        "source": "white_crossbar_endpoints",
    }


def calibrate_grid(image, side, box_id=2):
    """Measure every A-K wall from direct white-ridge evidence in one frame."""
    height, width = image.shape[:2]
    if [width, height] != [side["width"], side["height"]]:
        raise ValueError("D415 fixed grid image profile does not match configuration")
    regions = side["servo"].get("frame_edge_regions_px")
    # Existing dynamic ridge sampling supplies indexed, directly observed
    # pixels. Calibration fits all nine internal walls, including the outer
    # walls whose perspective slope exceeds the dynamic target-pair limit.
    evidence = {}
    _side_lattice_dividers(
        image, 314.0 * height / 480.0, 5, evidence,
        search_pitch_fraction=.28, require_direct=True,
        frame_edge_regions=regions,
    )
    points = np.asarray(evidence["points"])
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    yellow = ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 40)
              & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 65))
    frames = _frame_samples(
        yellow, 314.0 * height / 480.0, width, height,
        edge_regions=regions,
    )
    boundaries, supports = [], []
    for index in range(11):
        if index in (0, 10):
            measured = np.asarray([
                [y, lo if index == 0 else hi] for y, lo, hi in frames
            ])
        else:
            measured = points[points[:, 0] == index, 1:]
        # Reuse the existing direct-wall sample/span/residual checks.
        if len(measured) < 5 or np.ptp(measured[:, 0]) < 40:
            raise RuntimeError(f"D415 fixed divider {index} lacks direct support")
        coef = np.polyfit(measured[:, 0], measured[:, 1], 1)
        residual = float(np.max(np.abs(np.polyval(coef, measured[:, 0])
                                       - measured[:, 1])))
        if residual > (4.0 if index in (0, 10) else 3.5):
            raise RuntimeError(f"D415 fixed divider {index} is inconsistent")
        boundaries.append(coef.tolist())
        supports.append({"index": index, "points_yx": measured.tolist(),
                         "max_residual_px": residual})

    # The A/B wall is near the outer frame. The global equal-pitch consensus
    # discarded most of its real middle-section ridges in the empty capture.
    # Refine this fixed boundary independently; the other saved rays retain
    # their direct fits. Reuse existing local search and wall residual limits.
    boundaries[9], refined_support = _refine_divider(
        image, boundaries[9], (points[:, 1].min(), points[:, 1].max()), side["servo"],
    )
    supports[9] = {"index": 9, **refined_support}

    # Crossbars are recorded for review; D415 A-K control uses the rays above.
    white, _, blocked = _visible_mask(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    contrast = gray - cv2.GaussianBlur(gray, (1, 31), 0)
    first_y, last_y = int(points[:, 1].min()), int(points[:, 1].max())
    lo = int(np.polyval(boundaries[3], first_y))
    hi = int(np.polyval(boundaries[7], first_y))
    profile = np.mean(np.where(white[:, lo:hi], contrast[:, lo:hi], 0), axis=1)
    minimum = float(side["servo"].get("slot_line_min_contrast", 3.0))
    separation = float(side["servo"].get("slot_line_peak_merge_radius_px", 14))
    peaks = [y for y in range(first_y, last_y)
             if profile[y] > minimum and profile[y] > profile[y - 1]
             and profile[y] >= profile[y + 1]]
    selected = []
    for y in sorted(peaks, key=lambda y: profile[y], reverse=True):
        if all(abs(y - old) > separation for old in selected):
            selected.append(y)
    crossbars = []
    for y in sorted(selected):
        line, uncertainty, support = _crossbar(
            image, gate_line([[lo, y], [hi, y]]), white, blocked,
        )
        crossbars.append({"line_abc": line, "points_xy": support,
                          "uncertainty_px": uncertainty})

    # Indices 0 and 10 are the first/last slot walls.  They are offset from
    # the yellow aperture edges and must be fitted from the white crossbar
    # endpoints where each divider meets the box wall.
    boundaries[0], intersection_support = _fit_crossbar_intersection_boundary(
        crossbars, frames, boundaries[1], "left"
    )
    supports[0] = {"index": 0, **intersection_support}
    boundaries[10], intersection_support = _fit_crossbar_intersection_boundary(
        crossbars, frames, boundaries[9], "right"
    )
    supports[10] = {"index": 10, **intersection_support}
    outer_crossbars = []
    for side_name in ("far", "near"):
        samples = []
        for x in range(lo, hi, 8):
            column = np.mean(yellow[:, x - 3:x + 4], axis=1) > .6
            if side_name == "far":
                ys = np.flatnonzero(column[:first_y])
                if len(ys):
                    samples.append([x, int(ys[-1]) + 1])
            else:
                ys = np.flatnonzero(column[last_y:])
                if len(ys):
                    samples.append([x, int(ys[0]) + last_y - 1])
        measured = np.asarray(samples, dtype=float)
        if len(measured) < 5 or np.ptp(measured[:, 0]) < 40:
            raise RuntimeError(f"D415 {side_name} frame lacks direct support")
        coef = np.polyfit(measured[:, 0], measured[:, 1], 1)
        residual = float(np.max(np.abs(np.polyval(coef, measured[:, 0])
                                       - measured[:, 1])))
        if residual > 4.0:
            raise RuntimeError(f"D415 {side_name} frame is inconsistent")
        outer_crossbars.append({
            "side": side_name,
            "line_abc": gate_line([[0, coef[1]], [width - 1, np.polyval(coef, width - 1)]]),
            "points_xy": measured.tolist(), "max_residual_px": residual,
        })
    return {
        "version": 1, "serial": str(side["serial"]),
        "size": [width, height], "box": int(box_id),
        "boundary_order": "K_to_A", "line_equation": "x=slope*y+intercept",
        "boundaries": boundaries, "direct_support": supports,
        "visible_crossbars": crossbars,
        "outer_crossbars": outer_crossbars,
        "measured_y_range_px": [first_y, last_y],
        "calibrated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def save_grid(image_path, reference_path, side, box_id=2):
    """Save measured lines, the exact source image and an annotated overlay."""
    image_path, reference_path = Path(image_path), model_path(reference_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("D415 fixed grid source image cannot be read")
    data = calibrate_grid(image, side, box_id)
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    raw = reference_path.with_name(reference_path.stem + "_raw.png")
    overlay = reference_path.with_name(reference_path.stem + "_overlay.png")
    raw.write_bytes(image_path.read_bytes())
    data.update(image=raw.name, image_sha256=sha256(raw.read_bytes()).hexdigest())
    canvas = image.copy()
    top, bottom = data["measured_y_range_px"]
    for index, coef in enumerate(data["boundaries"]):
        color = (0, 220, 255) if index in (0, 10) else (0, 255, 0)
        a, b = (int(round(np.polyval(coef, y))) for y in (top, bottom))
        cv2.line(canvas, (a, top), (b, bottom), color, 1, cv2.LINE_AA)
        cv2.putText(canvas, str(index), (a - 5, top - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1, cv2.LINE_AA)
    for crossbar in data["visible_crossbars"] + data["outer_crossbars"]:
        a, b, c = crossbar["line_abc"]
        # Clip crossbars to the measured outer frame, rather than draw across
        # the background or use the old equal-pitch teaching projection.
        endpoints = []
        for slope, intercept in (data["boundaries"][0], data["boundaries"][10]):
            y = -(a * intercept + c) / (a * slope + b)
            endpoints.append((int(round(slope * y + intercept)), int(round(y))))
        color = (0, 220, 255) if "side" in crossbar else (255, 220, 0)
        cv2.line(canvas, *endpoints, color, 1, cv2.LINE_AA)
    if not cv2.imwrite(str(overlay), canvas):
        raise OSError("cannot save D415 fixed grid overlay")
    data["overlay"] = overlay.name
    temporary = reference_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(reference_path)
    return data, overlay


def load_grid(path, side=None, box_id=None):
    """Validate the saved camera contract and ordered divider identities."""
    path = model_path(path)
    data = json.loads(path.read_text())
    boundaries = np.asarray(data.get("boundaries"), dtype=float)
    if (data.get("version") != 1 or data.get("boundary_order") != "K_to_A"
            or data.get("line_equation") != "x=slope*y+intercept"
            or boundaries.shape != (11, 2) or not np.isfinite(boundaries).all()):
        raise ValueError("invalid D415 fixed divider reference")
    if side is not None and (
        data["serial"] != str(side["serial"])
        or data["size"] != [side["width"], side["height"]]
    ):
        raise ValueError("D415 fixed grid camera serial/profile changed")
    if box_id is not None and data["box"] != int(box_id):
        raise ValueError("D415 fixed grid belongs to a different rack")
    for y in data["measured_y_range_px"]:
        if np.any(np.diff(boundaries[:, 0] * y + boundaries[:, 1]) <= 0):
            raise ValueError("D415 fixed dividers cross or change their index order")
    raw = path.parent / data["image"]
    if sha256(raw.read_bytes()).hexdigest() != data["image_sha256"]:
        raise ValueError("D415 fixed grid reference image changed")
    data["reference_path"] = str(path.resolve())
    return data


def prepare_fixed_grid(config, box_id=None):
    """Load the fixed reference before motion and retain it for this run."""
    side = config["side_camera"]
    servo = side["servo"]
    mode = servo.get("grid_line_mode", "dynamic")
    if mode not in ("fixed", "dynamic"):
        raise ValueError("D415 grid line mode must be fixed or dynamic")
    if mode == "dynamic":
        servo.pop("_fixed_grid_reference", None)
    elif "_fixed_grid_reference" not in servo:
        servo["_fixed_grid_reference"] = load_grid(
            servo["fixed_grid_reference_path"], side, box_id,
        )
    else:
        data = servo["_fixed_grid_reference"]
        if (data["serial"] != str(side["serial"])
                or data["size"] != [side["width"], side["height"]]
                or box_id is not None and data["box"] != int(box_id)):
            raise ValueError("D415 cached fixed grid camera/rack contract changed")


def fixed_slot_lines(image, row_index, servo, diagnostics):
    """Use the saved pair without any current-frame divider detector."""
    if not 0 <= row_index < 10:
        raise ValueError("D415 fixed grid row index is invalid")
    data = servo.get("_fixed_grid_reference")
    if data is None:
        data = load_grid(servo["fixed_grid_reference_path"])
    if data["size"] != list(image.shape[1::-1]):
        raise ValueError("D415 fixed grid frame dimensions changed")
    index = 9 - row_index
    pair = tuple(tuple(line) for line in data["boundaries"][index:index + 2])
    diagnostics.update(
        model="fixed_empty_rack_grid", slot_lines_source="fixed_empty_rack_grid",
        fixed_grid_reference_path=data["reference_path"],
        fixed_grid_image_sha256=data["image_sha256"],
        selected_boundary_indices=[index, index + 1],
        selected_lines=pair,
        max_residual_px=max(item["max_residual_px"]
                            for item in data["direct_support"][index:index + 2]),
    )
    return pair
