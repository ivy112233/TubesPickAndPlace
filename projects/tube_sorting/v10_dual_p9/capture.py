"""Two independent wrist views in the same jaw frame. File calibration, no I/O.

The point servo owns all moves. P5 uses the two low views around its retreat.
P6 checks a separate pair at the final stop. P9 can take that pair at the
first stopped K2 when the point test fails but the calibrated line fits.
These image matches never stand in for force or lift confirmation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from v5_dual.servo import confirm_close

CAL = json.loads(Path(__file__).with_name("pick_capture.json").read_bytes())


def transition(red, box, axis, sign):
    """The unique half-contrast crossing from the finger silhouette to its background."""
    x0, y0, x1, y1 = box
    p = sign * red[y0:y1, x0:x1].mean(axis=axis)
    if p[0] >= p[-1]:
        return None
    half = (p[0] + p[-1]) / 2
    edges = np.flatnonzero((p[:-1] < half) & (p[1:] >= half))
    if len(edges) != 1:
        return None
    i = edges.item()
    return float((x0, y0)[axis] + i + (half - p[i]) / (p[i + 1] - p[i]))


def witness(rgb, rim, eye, z_mm, *, at_rest=False):
    """Keep the target assigned by the original, identity-checked rim detector."""
    red = rgb[:, :, 0]
    left, right = CAL["vertical_edges"]
    a, b = CAL["shoulders"]
    edges = [
        transition(red, left, 0, 1),
        transition(red, right, 0, -1),
        transition(red, a, 1, -1),
        transition(red, b, 1, -1),
    ]
    if None in edges:
        return None
    u, v = uv = np.asarray(rim["rim_uv"])
    height = v - (edges[2] + edges[3]) / 2
    offsets = np.array([[u - edges[0], height], [u - edges[1], height]])
    mouth = eye.intersect(uv, z_mm)
    bank = {}
    registered = {}
    for ref in CAL["references"]:
        # Project each side separately. One good edge cannot mask a displaced opposite edge.
        targets = uv - offsets + np.asarray(ref["offsets_uv"])
        bank[ref["id"]] = [mouth - eye.intersect(point, z_mm) for point in targets]
        if at_rest:
            # A fixed tube projects at a different row as the tilted wrist moves in Z.
            # Register each reference to the two current fingers in pixels, then
            # intersect the two rays at their respective recorded flange heights.
            registered[ref["id"]] = [mouth - eye.intersect(point, ref["z_mm"]) for point in targets]
    return dict(
        edges_px=edges,
        offsets_px=offsets,
        errors_mm=bank,
        **({"registered_mm": registered} if at_rest else {}),
        image_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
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
    return match_sides(rows, "errors_mm")


def match_sides(rows, field):
    matches = []
    for ref in CAL["references"]:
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


def first_review(row):
    """Select a stationary measurement, never grant a grip or compute a move."""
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
    out = match_sides(fresh, "registered_mm")
    out["reason"] = "matched" if out["confirmed"] else "no_shared_reference"
    return out
