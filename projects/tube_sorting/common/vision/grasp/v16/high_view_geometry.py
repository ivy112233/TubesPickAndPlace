"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

from typing import Mapping

import cv2

import numpy as np

from .perception import ROW_LABELS, _refine_circular_lattice, semantic_slot_pitch_px

def relocalize_high_view_lattice(
    image: np.ndarray,
    centers: Mapping[str, np.ndarray],
    quadrilateral: np.ndarray,
    slot: str,
    perception_config: Mapping,
    settings: Mapping,
) -> tuple[dict, np.ndarray, float, dict]:
    """Fit real current rims, keeping the requested cell's original identity.

    A tracker supplies labels and a bounded geometric prior, never the final
    mouth measurement. Distributed neighbouring rims must support one smooth
    projective correction. A separate precise detector must measure the target
    rim; no predicted or Hough center counts as a target mouth measurement.
    The caller commits this geometry only after fresh-frame consensus.
    """
    if slot not in centers:
        raise RuntimeError("high-view local lattice has no requested slot")
    normalized = {name: tuple(np.asarray(point, dtype=float))
                  for name, point in centers.items()}
    required_slots = {f"{row}{column}" for row in ROW_LABELS
                      for column in range(1, 11)}
    if not required_slots.issubset(normalized):
        raise RuntimeError("high-view local lattice lacks the indexed rack grid")
    if not all(np.asarray(point).shape == (2,) and np.isfinite(point).all()
               for point in normalized.values()):
        raise RuntimeError("high-view local lattice contains invalid slot centers")
    minimum_candidates = int(settings.get("local_lattice_min_candidates", 8))
    minimum_neighbours = int(settings.get("local_lattice_min_inliers", 6))
    if not 6 <= minimum_neighbours < minimum_candidates <= 100:
        raise RuntimeError("invalid high-view local lattice evidence thresholds")
    old_pitch = semantic_slot_pitch_px(normalized, slot)
    quad = np.asarray(quadrilateral, dtype=np.float32)
    if quad.shape != (4, 2) or not np.isfinite(quad).all():
        raise RuntimeError("high-view local lattice lacks a finite rack boundary")
    diagnostics = {}
    reasons = []
    result = _refine_circular_lattice(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), normalized, quad,
        perception_config, visible_shape=image.shape[:2],
        minimum_candidates=minimum_candidates,
        minimum_inliers=minimum_neighbours,
        maximum_shift_fraction=0.75, failure_reasons=reasons,
        diagnostics=diagnostics,
    )
    if result is None:
        raise RuntimeError(
            "high-view current rim lattice failed: " + "; ".join(reasons)
        )
    measured, confidence = result
    neighbours = [name for name in diagnostics["inlier_slots"] if name != slot]
    if (len(neighbours) < minimum_neighbours
            or len({name[0] for name in neighbours}) < 3
            or len({name[1:] for name in neighbours}) < 3):
        raise RuntimeError("high-view rim lattice lacks distributed neighbours")
    model = diagnostics["model_centers"]
    pitch = semantic_slot_pitch_px(model, slot)
    scale = pitch / old_pitch
    if not 0.80 <= scale <= 1.20:
        raise RuntimeError("high-view current rim lattice scale is implausible")
    model_target = np.asarray(model[slot], dtype=float)
    model_shift = float(np.linalg.norm(model_target - normalized[slot]))
    if model_shift > 0.43 * old_pitch:
        raise RuntimeError("high-view rim lattice correction leaves the original cell")
    original_margin = min(
        float(np.linalg.norm(model_target - point))
        for name, point in normalized.items() if name != slot
    ) - model_shift
    if original_margin <= 0.0:
        raise RuntimeError("high-view rim lattice crosses the original slot identity")
    target = np.asarray(measured[slot], dtype=float)
    displacement = float(np.linalg.norm(target - model_target))
    other_distance = min(
        float(np.linalg.norm(target - point))
        for name, point in model.items() if name != slot
    )
    # Keep the coherent neighbour model instead of mixing it with isolated
    # Hough circles. Precise pale-rim fitting still independently measures the
    # requested opening within the newly rebuilt cell.
    fitted = {name: np.asarray(point, dtype=float) for name, point in model.items()}
    transform = np.asarray(diagnostics["homography"], dtype=np.float64)
    fitted_quad = cv2.perspectiveTransform(quad.reshape(1, 4, 2), transform)[0]
    if (not np.isfinite(fitted_quad).all()
            or not cv2.isContourConvex(fitted_quad)
            or cv2.contourArea(quad, oriented=True)
            * cv2.contourArea(fitted_quad, oriented=True) <= 0.0):
        raise RuntimeError("high-view rim lattice reverses rack perspective")
    diagnostics.update(
        requested_slot=slot, model_shift_px=model_shift,
        measured_pitch_px=pitch, old_pitch_px=old_pitch,
        target_rim_center_px=target.tolist(),
        target_rim_model_error_px=displacement,
        target_identity_margin_px=other_distance - displacement,
        target_hough_direct=confidence[slot] == 1.0,
        model_original_identity_margin_px=original_margin,
    )
    return fitted, fitted_quad, pitch, diagnostics


