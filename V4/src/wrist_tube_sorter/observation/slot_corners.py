"""Offline lower-line-constrained local corner pairs, independent of long sides."""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .slot_boundary import _detect_lower, _map, _prepare_patch


@dataclass(frozen=True)
class CornerOptions:
    """Limits in rectified pixels/pitches for local evidence and pair geometry."""

    window_half_pitch: float = .24
    line_distance_pitch: float = .065
    minimum_arm_coverage: float = .45
    maximum_refinement_shift_px: float = 3.
    pair_ambiguity_ratio: float = .90
    minimum_local_gradient: float = .8
    maximum_width_error_pitch: float = .12

    def validate(self):
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError("Corner options must be finite")
        if (not 0 < self.window_half_pitch < .4
                or not 0 < self.line_distance_pitch < .15
                or not 0 < self.minimum_arm_coverage <= 1
                or not 0 < self.maximum_refinement_shift_px <= 5
                or not 0 < self.pair_ambiguity_ratio <= 1
                or not .5 <= self.minimum_local_gradient <= 5
                or not 0 < self.maximum_width_error_pitch < .25):
            raise ValueError("Invalid corner options")


def _arm(gx, gy, valid, point, name, pitch, minimum):
    """Require short directed horizontal/vertical branches at an actual corner."""
    x, y = point
    distance = np.arange(4, max(9, round(pitch * .20)))
    vertical_ok, horizontal_ok = [], []
    direction = 1 if name == "left" else -1
    for delta in distance:
        # Small normal tolerance permits local blur/curvature, not a long line.
        u, v = round(x), round(y - delta)
        if 2 <= u < valid.shape[1] - 2 and 2 <= v < valid.shape[0] - 2:
            # Local side polarity changes with white-plastic highlights/shadows.
            # Directional structure, masks and pair ambiguity gate its identity.
            values = abs(gx[v, u - 2:u + 3])
            mask = valid[v, u - 2:u + 3]
            vertical_ok.append(bool(np.any(mask & (values >= minimum)
                                           & (abs(gy[v, u - 2:u + 3]) < abs(gx[v, u - 2:u + 3]) * .9))))
        else:
            vertical_ok.append(False)
        u, v = round(x + direction * delta), round(y)
        if 2 <= u < valid.shape[1] - 2 and 2 <= v < valid.shape[0] - 2:
            values = -gy[v - 2:v + 3, u]
            mask = valid[v - 2:v + 3, u]
            horizontal_ok.append(bool(np.any(mask & (values >= minimum)
                                             & (abs(gx[v - 2:v + 3, u]) < abs(gy[v - 2:v + 3, u]) * .9))))
        else:
            horizontal_ok.append(False)
    return float(np.mean(horizontal_ok)), float(np.mean(vertical_ok))


def _local_corners(gray, gx, gy, valid, bottom, x_hint, name, options, corner_options,
                   *, content_mask=False):
    pitch = options.pitch_px
    y_hint = bottom["intercept"] + bottom["slope"] * (x_hint - bottom["origin"])
    half = pitch * corner_options.window_half_pitch
    distance = pitch * corner_options.line_distance_pitch
    yy, xx = np.indices(gray.shape)
    line_y = bottom["intercept"] + bottom["slope"] * (xx - bottom["origin"])
    if content_mask:
        mask = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        mask &= (abs(xx - x_hint) <= half) & (abs(yy - line_y) <= distance)
        mask &= (xx >= 4) & (xx < gray.shape[1] - 4) & (yy >= 4) & (yy < gray.shape[0] - 4)
        points = cv2.goodFeaturesToTrack(gray, maxCorners=20, qualityLevel=.02,
                                        minDistance=3., mask=mask.astype(np.uint8) * 255,
                                        blockSize=5, useHarrisDetector=False)
    else:
        # Crop a spatial window only. Red, black and low-contrast image pixels
        # all participate; no content mask or morphology is computed.
        x0, x1 = max(4, int(np.floor(x_hint - half))), min(gray.shape[1] - 4, int(np.ceil(x_hint + half)) + 1)
        y0 = max(4, int(np.floor(y_hint - distance - abs(bottom["slope"]) * half)))
        y1 = min(gray.shape[0] - 4, int(np.ceil(y_hint + distance + abs(bottom["slope"]) * half)) + 1)
        points = None
        if x1 - x0 >= 5 and y1 - y0 >= 5:
            points = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], maxCorners=20,
                                            qualityLevel=.02, minDistance=3.,
                                            blockSize=5, useHarrisDetector=False)
            if points is not None:
                points += np.array([x0, y0], np.float32)
    response = cv2.cornerMinEigenVal(gray, 5)
    candidates = []
    if points is not None:
        for initial in points.reshape(-1, 2):
            refined = initial.astype(np.float32).reshape(1, 1, 2)
            cv2.cornerSubPix(gray, refined, (3, 3), (-1, -1),
                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
            point = refined.reshape(2).astype(float)
            reasons = []
            if np.linalg.norm(point - initial) > corner_options.maximum_refinement_shift_px:
                reasons.append("refinement_drift")
            x, y = point
            u, v = np.rint(point).astype(int)
            if (not 3 <= u < gray.shape[1] - 3 or not 3 <= v < gray.shape[0] - 3
                    or not valid[v - 2:v + 3, u - 2:u + 3].all()):
                reasons.append("corner_masked_or_outside")
            expected_y = bottom["intercept"] + bottom["slope"] * (x - bottom["origin"])
            line_error = abs(y - expected_y)
            if line_error > distance or abs(x - x_hint) > half:
                reasons.append("corner_outside_search_band")
            horizontal, vertical = _arm(gx, gy, valid, point, name, pitch,
                                         corner_options.minimum_local_gradient)
            if horizontal < corner_options.minimum_arm_coverage:
                reasons.append("horizontal_branch_missing")
            if vertical < corner_options.minimum_arm_coverage:
                reasons.append("upward_side_branch_missing")
            strength = float(response[np.clip(v, 0, gray.shape[0] - 1),
                                      np.clip(u, 0, gray.shape[1] - 1)])
            score = (horizontal + vertical - .10 * line_error
                     - .006 * abs(x - x_hint))
            candidates.append({"point_rectified": point.tolist(), "initial_rectified": initial.tolist(),
                               "line_error_px": float(line_error), "horizontal_coverage": horizontal,
                               "vertical_coverage": vertical, "corner_response": strength,
                               "score": float(score), "rejection_reasons": reasons})
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return {"search_hint_rectified": [float(x_hint), float(y_hint)],
            "candidates": candidates,
            "accepted_count": sum(not item["rejection_reasons"] for item in candidates)}


def extract_lower_corners(image, image_to_rectified, *, lower_anchor_rectified,
                          clear_width_pitch, options=None, corner_options=None,
                          content_mask=False, signal_transform=None):
    """Detect both lower corners locally, pair them, and clip the shared lower line."""
    corner_options = corner_options or CornerOptions()
    corner_options.validate()
    options, patch, valid, gray, gx, gy, anchor = _prepare_patch(
        image, image_to_rectified, lower_anchor_rectified, clear_width_pitch, options,
        content_mask=content_mask, signal_transform=signal_transform)
    bottom = _detect_lower(gx, gy, valid, anchor, clear_width_pitch, options)
    reasons, local, pairs, rejected_pairs = [], {}, [], []
    endpoints = midpoint = None
    chosen = None
    if bottom is None:
        reasons.append("lower_edge_missing")
    else:
        if bottom["coverage"] < options.minimum_bottom_coverage:
            reasons.append("lower_edge_insufficient_support")
        if bottom["longest_gap_fraction"] > options.maximum_gap_fraction:
            reasons.append("lower_edge_support_gap")
        if bottom["ambiguous"]:
            reasons.append("multiple_lower_edges")
        if bottom["rms_rectified_px"] > options.maximum_fit_rms_px or abs(bottom["slope"]) > .18:
            reasons.append("lower_edge_bad_fit")
        half = options.pitch_px * clear_width_pitch / 2
        for name, location in (("left", anchor[0] - half), ("right", anchor[0] + half)):
            local[name] = _local_corners(gray, gx, gy, valid, bottom, location,
                                          name, options, corner_options, content_mask=content_mask)
            if not local[name]["accepted_count"]:
                reasons.append(f"{name}_local_corner_missing")
        for left in local["left"]["candidates"]:
            for right in local["right"]["candidates"]:
                if left["rejection_reasons"] or right["rejection_reasons"]:
                    continue
                points = np.array([left["point_rectified"], right["point_rectified"]])
                width = points[1, 0] - points[0, 0]
                pair_reasons = []
                if not .70 * options.pitch_px <= width <= 1.12 * options.pitch_px:
                    pair_reasons.append("implausible_width_or_reversed_pair")
                if abs(width - 2 * half) > options.pitch_px * corner_options.maximum_width_error_pitch:
                    pair_reasons.append("width_differs_from_clear_opening")
                if abs(points[:, 0].mean() - anchor[0]) > options.pitch_px * .20:
                    pair_reasons.append("pair_centre_outside_neighbourhood")
                if pair_reasons:
                    rejected_pairs.append({"corners_rectified": points.tolist(),
                                           "width_pitch": float(width / options.pitch_px),
                                           "rejection_reasons": pair_reasons})
                    continue
                score = left["score"] + right["score"] - .01 * abs(width - 2 * half)
                pairs.append({"corners_rectified": points.tolist(), "width_pitch": float(width / options.pitch_px),
                              "score": float(score)})
        pairs.sort(key=lambda item: item["score"], reverse=True)
        if pairs:
            chosen = pairs[0]
            for other in pairs[1:]:
                # Candidate y is constrained to the same lower line in the
                # output. Vertical response duplicates alone are not distinct
                # endpoint hypotheses; compare their resulting x positions.
                separation = np.max(abs(np.array(other["corners_rectified"])[:, 0]
                                        - np.array(chosen["corners_rectified"])[:, 0]))
                if separation >= 4 and other["score"] >= chosen["score"] * corner_options.pair_ambiguity_ratio:
                    reasons.append("ambiguous_corner_pair")
                    break
            points = np.array(chosen["corners_rectified"])
            # Retain measured corners separately. Endpoints use their x positions
            # constrained to the detected lower line, not fitted long side lines.
            points[:, 1] = bottom["intercept"] + bottom["slope"] * (points[:, 0] - bottom["origin"])
            inverse = np.linalg.inv(np.asarray(image_to_rectified))
            endpoints = _map(points, inverse).tolist()
            midpoint = _map(points.mean(axis=0)[None], inverse)[0].tolist()
            raw = np.array(endpoints)
            if (not np.isfinite(raw).all() or not np.isfinite(midpoint).all()
                    or not np.all((raw[:, 0] >= 0) & (raw[:, 0] < image.shape[1])
                                  & (raw[:, 1] >= 0) & (raw[:, 1] < image.shape[0]))):
                reasons.append("corner_pair_outside_image")
        elif not any("local_corner_missing" in reason for reason in reasons):
            reasons.append("no_geometrically_valid_corner_pair")
    result = {
        "kind": "offline_lower_corner_candidate", "schema_version": 1,
        "content_mask": bool(content_mask),
        "method": "lower_line_and_local_corners", "status": "candidate" if not reasons and midpoint is not None else "rejected",
        "rejection_reasons": reasons, "review_required": True, "slot_identity_verified": False,
        "plane_verified": False, "servo_ready": False, "pixel_coordinates": "raw_color_pixels",
        "edge_convention": "lower bright-to-dark divider and local grid-junction responses; side polarity may vary",
        "midpoint_definition": "rectified midpoint of corner-x-constrained lower-line endpoints, mapped to raw pixels",
        "lower_anchor_rectified": anchor.tolist(), "image_to_rectified": np.asarray(image_to_rectified).tolist(),
        "clear_width_pitch": float(clear_width_pitch), "options": asdict(options),
        "corner_options": asdict(corner_options), "lines_rectified": {"lower": bottom},
        "local_corners": local, "corner_pairs": pairs, "selected_pair": chosen,
        "pair_geometry_rejections": rejected_pairs,
        "diagnostic_endpoints_uv": endpoints, "diagnostic_midpoint_uv": midpoint,
        "endpoints_uv": endpoints if not reasons else None, "midpoint_uv": midpoint if not reasons else None,
    }
    return result, patch, valid


def draw_corners(image, result, *, label=""):
    """Display local search windows and measured responses alongside the clipped edge."""
    from .slot_boundary import draw_boundary

    overlay = draw_boundary(image, result, label=label)
    inverse = np.linalg.inv(np.asarray(result["image_to_rectified"]))
    pitch = result["options"]["pitch_px"]
    half = result["corner_options"]["window_half_pitch"] * pitch
    distance = result["corner_options"]["line_distance_pitch"] * pitch
    bottom = result["lines_rectified"]["lower"]
    if bottom is None:
        return overlay
    for local in result["local_corners"].values():
        x, _ = local["search_hint_rectified"]
        corners = []
        for dx, dy in ((-half, -distance), (half, -distance), (half, distance), (-half, distance)):
            xx = x + dx
            yy = bottom["intercept"] + bottom["slope"] * (xx - bottom["origin"]) + dy
            corners.append([xx, yy])
        polygon = np.rint(_map(corners, inverse)).astype(np.int32)
        cv2.polylines(overlay, [polygon], True, (180, 130, 80), 1, cv2.LINE_AA)
        for item in local["candidates"]:
            if not item["rejection_reasons"]:
                point = tuple(np.rint(_map([item["point_rectified"]], inverse)[0]).astype(int))
                cv2.circle(overlay, point, 2, (255, 0, 255), 1, cv2.LINE_AA)
    return overlay
