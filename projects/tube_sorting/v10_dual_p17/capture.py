"""Two independent wrist views in the same jaw frame. File calibration, no I/O.

The point servo owns all moves. P5 uses the two low views around its retreat.
P6 checks a separate pair at the final stop. P9 can take that pair at the
first stopped K2 when the point test fails but the calibrated line fits.
P11 uses the same entry test if the mandatory P1 correction fails its recheck.
P14 compares a stationary pair with verified V10 carries on the current plane.
These image matches never stand in for force or lift confirmation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from v5_dual.servo import confirm_close

from .policy import resize

CAL = json.loads(Path(__file__).with_name("pick_capture.json").read_bytes())
HELD = json.loads(Path(__file__).with_name("held_capture.json").read_bytes())["references"]


def profile(red, box, axis, sign):
    x0, y0, x1, y1 = box
    return (x0, y0)[axis], sign * red[y0:y1, x0:x1].mean(axis=axis)


def transition(red, box, axis, sign):
    """Validate one silhouette crossing and retain the original P5 measurement."""
    start, p = profile(red, box, axis, sign)
    if p[0] >= p[-1]:
        return None
    half = (p[0] + p[-1]) / 2
    edges = np.flatnonzero((p[:-1] < half) & (p[1:] >= half))
    if len(edges) != 1:
        return None
    i = edges.item()
    return float(start + i + (half - p[i]) / (p[i + 1] - p[i]))


def stationary_edge(red, box, axis, sign):
    """Position of the step with the same first three intensity moments."""
    start, p = profile(red, box, axis, sign)
    # The unique silhouette crossing already guarantees nonzero variance.
    # For a two-level edge the standardized third moment is
    # (2*f-1)/sqrt(f*(1-f)) where f is the low-intensity fraction.
    d = p - p.mean()
    m2, m3 = np.mean(d * d), np.mean(d * d * d)
    low_fraction = (1 + m3 / np.sqrt(4 * m2**3 + m3**2)) / 2
    return float(start + p.size * low_fraction - 0.5)


def offsets(uv, edges):
    u, v = uv
    height = v - (edges[2] + edges[3]) / 2
    return np.array([[u - edges[0], height], [u - edges[1], height]])


def witness(rgb, rim, eye, z_mm, *, at_rest=False):
    """Preserve the identity-checked rim and keep both fingers independent."""
    red = rgb[:, :, 0]
    left, right = CAL["vertical_edges"]
    a, b = CAL["shoulders"]
    boxes = ((left, 0, 1), (right, 0, -1), (a, 1, -1), (b, 1, -1))
    edges = [transition(red, *box) for box in boxes]
    if None in edges:
        return None
    uv = np.asarray(rim["rim_uv"])
    original = offsets(uv, edges)
    mouth = eye.intersect(uv, z_mm)
    bank = {}
    extra = {}
    if at_rest:
        fixed = [stationary_edge(red, *box) for box in boxes]
        stopped = offsets(uv, fixed)
        extra = dict(
            estimator=CAL["stationary_method"], stationary_edges_px=fixed,
            stationary_offsets_px=stopped, registered_mm={}, same_plane_mm={},
        )
        # As in P5, anchor the reference offsets on the current fingers. Both
        # rays must meet the SAME plane. A stored flange height on the second
        # ray would add parallax even for identical finger-to-rim images.
        for ref in HELD:
            targets = uv - stopped + np.asarray(ref["stationary_offsets_uv"])
            extra["same_plane_mm"][ref["id"]] = [
                mouth - eye.intersect(point, z_mm) for point in targets
            ]
    for ref in CAL["references"]:
        # This original same-height measurement is only for the two K2 views.
        targets = uv - original + np.asarray(ref["offsets_uv"])
        bank[ref["id"]] = [mouth - eye.intersect(point, z_mm) for point in targets]
        if at_rest:
            # One stationary estimator, calibrated on the SAME seven originals.
            # No best-of-two choice, averaging between sides or aperture scaling.
            targets = uv - stopped + np.asarray(ref["stationary_offsets_uv"])
            extra["registered_mm"][ref["id"]] = [
                mouth - eye.intersect(point, ref["z_mm"]) for point in targets
            ]
    return dict(
        edges_px=edges, offsets_px=original, errors_mm=bank,
        image_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(), **extra,
    )


def paired_capture(rows):
    """Shared by archive replay and the terminal branch after the original K1 retry."""
    if len(rows) != 2 or any(r["pick_capture"] is None for r in rows):
        return None
    a, b = rows
    if (
        a["label"] == b["label"]
        or a["pick_capture"]["image_sha256"] == b["pick_capture"]["image_sha256"]
    ):
        return None
    if any(confirm_close(r["control_mm"], r["confirmation_height_mm"]) for r in rows):
        return None
    return match_sides(rows, "errors_mm", CAL["references"])


def match_sides(rows, field, references):
    matches = []
    for ref in references:
        key = ref["id"]
        if all(
            confirm_close(np.r_[side, r["raw_mm"][2]], r["confirmation_height_mm"])
            for r in rows
            for side in r["pick_capture"][field][key]
        ):
            matches.append(
                dict(
                    reference=key,
                    left_right_mm=[
                        np.linalg.norm(r["pick_capture"][field][key], axis=1).tolist() for r in rows
                    ],
                )
            )
    return dict(labels=[r["label"] for r in rows], matches=matches, confirmed=bool(matches))


# Use the existing K2 Z conditions for entry. The same original confirm_close
# is evaluated in full on each side of both new frames before any jaw request.
STILL_LABELS = ("pick_still_01", "pick_still_02")


def height_and_z(row):
    return bool(abs(row["confirmation_height_mm"]) <= 0.32 and abs(row["raw_mm"][2]) <= 0.30)


def calibrated_review(row):
    """Select a first or post-correction stop for imaging. Never authorize a grip."""
    rim = row["pick_rim"]
    height = row["confirmation_height_mm"]
    if rim is None or confirm_close(row["control_mm"], height):
        return None
    xy = rim["height_xy_mm"]
    if not confirm_close(np.r_[xy, row["raw_mm"][2]], height):
        return None
    return dict(
        parent=row["label"],
        fixed_mm=float(np.linalg.norm(row["control_mm"][:2])),
        calibrated_mm=float(np.linalg.norm(xy)),
        height_mm=float(height),
        model_z_mm=float(row["raw_mm"][2]),
    )


def needs_still_review(views, paired):
    return (
        len(views) == 2
        and views[-1]["pick_rim"] is not None
        and not (paired and paired["confirmed"])
        and not any(confirm_close(v["control_mm"], v["confirmation_height_mm"]) for v in views)
        and height_and_z(views[-1])
    )


def frame_hashes(wrist, side):
    # The PNG stores native side RGB. Hash the same pixels as the live pair.
    if side.shape == (480, 640, 3):
        side = resize(side, 160, 120)
    return [hashlib.sha256(rgb.tobytes()).hexdigest() for rgb in (wrist, side)]


def still_result(views, fresh, stopped_height_mm):
    """Two post-settle pairs, separate from all original low views. No pooling."""
    labels = [r["label"] for r in fresh]

    def rejected(reason):
        return dict(labels=labels, matches=[], confirmed=False, reason=reason)

    if tuple(labels) != STILL_LABELS:
        return rejected("missing_pair")
    for channel in (0, 1):
        past = {r["rgb_sha256"][channel] for r in views}
        current = {r["rgb_sha256"][channel] for r in fresh}
        if len(current) != 2 or current & past:
            return rejected("reused_exposure")
    if stopped_height_mm is None:
        return rejected("missing_stop")
    if not abs(stopped_height_mm) <= 0.32 or not all(height_and_z(v) for v in fresh):
        return rejected("height_or_z")
    if any(v["pick_capture"] is None for v in fresh):
        return rejected("finger_edges")
    out = match_sides(fresh, "registered_mm", CAL["references"])
    if out["confirmed"]:
        return dict(out, reason="matched")

    def closest(field, references):
        # Diagnostic only. Rank by the larger side on the worse of the two frames.
        errors = {
            ref["id"]: np.linalg.norm(
                [r["pick_capture"][field][ref["id"]] for r in fresh], axis=2
            )
            for ref in references
        }
        key = min(errors, key=lambda k: errors[k].max())
        frame, side = np.unravel_index(errors[key].argmax(), (2, 2))
        return dict(
            reference=key, left_right_mm=errors[key].tolist(),
            frame=labels[frame], side=("left", "right")[side], worst_mm=float(errors[key].max()),
        )

    out.update(reason="no_shared_reference", closest=closest("registered_mm", CAL["references"]))
    # Keep an existing per-frame identification. A disagreement between
    # exposures cannot be resolved by switching that exposure to another bank.
    if any(match_sides([r], "registered_mm", CAL["references"])["confirmed"] for r in fresh):
        return dict(out, reference_disagreement=True)
    # A legacy archive with only the old measurements supplies no new evidence.
    if all("same_plane_mm" in r["pick_capture"] for r in fresh):
        local = match_sides(fresh, "same_plane_mm", HELD)
        if local["confirmed"]:
            return dict(local, reason="matched", method="same_plane_d415", prior_closest=out["closest"])
        out["same_plane_closest"] = closest("same_plane_mm", HELD)
    return out
