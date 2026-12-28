"""Camera projection and rigid rack coordinates. Use only deployed calibration and RGB."""

from __future__ import annotations

import json

import numpy as np

from .policy import ROOT, Scene

P0 = np.asarray(json.loads((ROOT / "frozen/p0_calib.json").read_bytes())["wrist"])
# The field and cap depths belong to the trained survey camera projection only.
Z_OPTICAL_MM = (890.018, 875.0)


def wrist_pixels(xy_mm: np.ndarray, part: int) -> np.ndarray:
    xy = np.asarray(xy_mm, dtype=float).reshape(-1, 2)
    uvw = np.c_[xy, np.full(len(xy), Z_OPTICAL_MM[part]), np.ones(len(xy))] @ P0.T
    return uvw[:, :2] / uvw[:, 2:]


def intersect(
    uv: np.ndarray, k: np.ndarray, camera_m: np.ndarray, normal: np.ndarray, level_m: float
) -> np.ndarray:
    origin = camera_m[:3, 3]
    rays = np.linalg.solve(k, np.c_[uv, np.ones(len(uv))].T).T @ camera_m[:3, :3].T
    distance = (level_m - origin @ normal) / (rays @ normal)
    if not np.isfinite(distance).all() or (distance <= 0).any():
        raise ValueError("Invalid forward projection")
    return origin + distance[:, None] * rays


def field_pose(
    scene: Scene,
    part: int,
    local_slots_m: np.ndarray,
    mouth_m: float,
    k: np.ndarray,
    camera_m: np.ndarray,
    plane: dict,
) -> np.ndarray:
    """Recover each rack's origin and heading from its decoded lattice, keeping station pitch."""
    n = np.asarray(plane["normal"])
    local = local_slots_m.mean(axis=0)
    if part == 0:
        local[2] += mouth_m
    grid = scene.xy_mm[part].astype(float).reshape(10, 10, 2)
    # Full column span sets the physical column direction. Neither order ID nor stock is fitted.
    anchors = np.stack([grid.mean(axis=(0, 1)), grid[:, 0].mean(0), grid[:, -1].mean(0)])
    origin, left, right = intersect(
        wrist_pixels(anchors, part), k, camera_m, n, plane["datum_m"] + local[2]
    )
    col = right - left
    col /= np.linalg.norm(col)
    row = np.cross(col, n)
    axes = np.column_stack([row, col, n])
    t = np.eye(4)
    t[:3, :3] = axes
    t[:3, 3] = origin - axes @ local
    return t


def compensate(pose: np.ndarray, local_center: np.ndarray, offset: dict) -> np.ndarray:
    """Apply a fixed commissioning residual at the rack centre, not a per-image alignment."""
    out = pose.copy()
    axes = pose[:3, :3]
    out[:3, :3] = axes @ np.asarray(offset["basis"])
    out[:3, 3] += (axes - out[:3, :3]) @ local_center + np.asarray(offset["delta_m"])
    return out
