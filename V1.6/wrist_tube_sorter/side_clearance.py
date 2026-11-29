"""D415 stationary alignment decisions with measured clearance diagnostics."""

import numpy as np

from .pixel_placement import ROW_TOLERANCE_PX


def clearance_settings(servo):
    """Validate the existing stationary policy and clearance diagnostic settings."""
    settings = dict(servo.get("clearance_acceptance") or {})
    settings.setdefault("enabled", False)
    settings.setdefault("stable_samples", 3)
    settings.setdefault("maximum_error_spread_px", .5)
    settings.setdefault("maximum_edge_spread_px", 1.)
    settings.setdefault("minimum_clearance_px", 1.)
    values = np.asarray([settings[key] for key in (
        "maximum_error_spread_px", "maximum_edge_spread_px", "minimum_clearance_px",
    )], dtype=float)
    if (not np.isfinite(values).all() or np.any(values <= 0)
            or not 3 <= int(settings["stable_samples"]) <= 4):
        raise ValueError("D415 stable clearance limits are invalid")
    return settings


def measure_clearance(observation):
    """Deduct measurement uncertainty from both visible tube-to-wall gaps.

    Outer divider centre lines cannot substitute for measured inner walls.
    This is clearance in the current image, not a calibrated descent model.
    """
    edges = getattr(observation, "tip_edges_x", None)
    lines = getattr(observation, "inner_slot_lines", None)
    if edges is None or lines is None:
        return {"verified": False, "reason": "measured inner walls or tube edges unavailable"}
    y = float(observation.tube_center[1])
    walls = np.sort([float(slope) * y + float(intercept) for slope, intercept in lines])
    left, right = map(float, edges)
    shaft_width = getattr(observation, "shaft_width_px", None)
    shaft_width = 0. if shaft_width is None else float(shaft_width)
    wall_uncertainty = float(getattr(observation, "inner_boundary_uncertainty_px", .5))
    tube_uncertainty = float(getattr(observation, "tube_measurement_uncertainty_px", .5))
    if (not np.isfinite([shaft_width, wall_uncertainty, tube_uncertainty]).all()
            or min(shaft_width, wall_uncertainty, tube_uncertainty) < 0):
        return {"verified": False, "reason": "invalid tube width or boundary uncertainty"}
    width = max(right - left, shaft_width)
    uncertainty = (
        max(.5, wall_uncertainty) + max(.5, tube_uncertainty)
    )
    if (not np.isfinite([*walls, y, left, right, width, uncertainty]).all()
            or right <= left or walls[1] <= walls[0]):
        return {"verified": False, "reason": "invalid inner-wall clearance geometry"}
    center = (left + right) / 2.
    left_gap = center - width / 2. - walls[0] - uncertainty
    right_gap = walls[1] - center - width / 2. - uncertainty
    return dict(verified=True, left_clearance_px=float(left_gap),
                right_clearance_px=float(right_gap),
                clearance_px=float(min(left_gap, right_gap)),
                best_centered_clearance_px=float((walls[1] - walls[0] - width) / 2. - uncertainty),
                inner_walls_px=walls.tolist(), tube_edges_px=[left, right],
                effective_width_px=float(width), uncertainty_px=uncertainty,
                inner_boundary_uncertainty_px=max(.5, wall_uncertainty),
                boundary_model=getattr(observation, "boundary_model", "measured-inner-walls"))


def evaluate_clearance(observations, settings):
    """Require stationary pixel alignment and record clearance without vetoing."""
    required = int(settings["stable_samples"])
    samples = list(observations[-required:])
    evidence = [measure_clearance(value) for value in samples]
    errors = np.asarray([value.row_error_px for value in samples], dtype=float)
    result = dict(action="hold", stable=False, samples=len(samples), evidence=evidence,
                  error_spread_px=float(np.ptp(errors)),
                  pixel_pass=bool(np.isfinite(errors).all()
                                  and np.max(np.abs(errors)) <= ROW_TOLERANCE_PX),
                  minimum_clearance_px=float(settings["minimum_clearance_px"]),
                  clearance_required_for_acceptance=False,
                  inner_wall_stability_checked=False,
                  inner_wall_stability_required_for_acceptance=False,
                  clearance_verified=all(value["verified"] for value in evidence),
                  clearance_verified_samples=sum(value["verified"] for value in evidence))
    if len(samples) < required:
        result["reason"] = f"waiting for {required} fresh stationary measurements"
        return result
    # Tube edges still supply the existing stationary identity check even
    # when occlusion prevents optional inner-wall/clearance diagnostics.
    measured_edges = [getattr(value, "tip_edges_x", None) for value in samples]
    if any(value is None for value in measured_edges):
        result.update(action="stop", reason="cannot verify stationary tube edges")
        return result
    tube_edges = np.asarray(measured_edges, dtype=float)
    if (tube_edges.shape != (required, 2) or not np.isfinite(tube_edges).all()
            or np.any(tube_edges[:, 1] <= tube_edges[:, 0])):
        result.update(action="stop", reason="cannot verify stationary tube edges")
        return result
    wall_disagreement = None
    wall_spread = None
    if result["clearance_verified"]:
        walls = np.asarray([value["inner_walls_px"] for value in evidence])
        wall_uncertainty = np.asarray([value["inner_boundary_uncertainty_px"]
                                      for value in evidence])[:, None]
        # Retain wall movement for diagnostics only; never invent inner
        # walls from divider centre lines.
        wall_disagreement = float(max(0., np.max(
            np.max(walls - wall_uncertainty, axis=0)
            - np.min(walls + wall_uncertainty, axis=0))))
        wall_spread = float(np.max(np.ptp(walls, axis=0)))
    tube_spread = float(np.max(np.ptp(tube_edges, axis=0)))
    edge_spread = tube_spread
    stable = (np.isfinite(errors).all()
              and result["error_spread_px"] <= float(settings["maximum_error_spread_px"])
              and edge_spread <= float(settings["maximum_edge_spread_px"]))
    result.update(stable=bool(stable), edge_spread_px=edge_spread,
                  tube_edge_spread_px=tube_spread,
                  inner_wall_spread_px=wall_spread,
                  inner_wall_disagreement_px=wall_disagreement,
                  clearance_px=(min(value["clearance_px"] for value in evidence)
                                if result["clearance_verified"] else None),
                  best_centered_clearance_px=(min(
                      value["best_centered_clearance_px"] for value in evidence)
                      if result["clearance_verified"] else None))
    # Keep the former clearance threshold as a diagnostic reference. Neither
    # an oversized effective width nor insufficient clearance vetoes alignment.
    result["clearance_pass"] = None if not result["clearance_verified"] else (
        result["clearance_px"] >= result["minimum_clearance_px"]
    )
    if not stable:
        result["reason"] = "stationary tube measurements are unstable"
        return result
    if result["pixel_pass"]:
        result.update(action="accept",
                      reason="stable pixel error passes; inner-wall clearance is diagnostic only")
    elif abs(float(errors[-1])) > ROW_TOLERANCE_PX:
        result.update(action="correct",
                      reason="stable error still exceeds 1.5px; resume bounded correction")
    else:
        result["reason"] = "waiting for all stationary samples to pass the 1.5px threshold"
    return result
