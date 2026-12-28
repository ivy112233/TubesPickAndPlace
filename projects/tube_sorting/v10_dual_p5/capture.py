"""Two independent wrist views in the same jaw frame. File calibration, no I/O.

The point servo still owns all movements. Only the two unconfirmed K2 views
separated by the existing retreat can support a demonstrated two-sided grip.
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


def witness(rgb, rim, eye, z_mm):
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
    for ref in CAL["references"]:
        # Project each side separately. One good edge cannot mask a displaced opposite edge.
        targets = uv - offsets + np.asarray(ref["offsets_uv"])
        bank[ref["id"]] = [mouth - eye.intersect(point, z_mm) for point in targets]
    return dict(
        edges_px=edges,
        offsets_px=offsets,
        errors_mm=bank,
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
    matches = []
    for ref in CAL["references"]:
        key = ref["id"]
        if all(
            confirm_close(np.r_[side, r["raw_mm"][2]], r["confirmation_height_mm"])
            for r in rows
            for side in r["pick_capture"]["errors_mm"][key]
        ):
            matches.append(
                dict(
                    reference=key,
                    left_right_mm=[
                        np.linalg.norm(r["pick_capture"]["errors_mm"][key], axis=1).tolist()
                        for r in rows
                    ],
                )
            )
    return dict(labels=[r["label"] for r in rows], matches=matches, confirmed=bool(matches))
