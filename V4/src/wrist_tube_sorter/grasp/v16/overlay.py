"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

import cv2

import numpy as np

from .models import SceneObservation

def _point(value) -> tuple[int, int]:
    return tuple(int(round(component)) for component in value)


def draw_tube_centers_overlay(
    image: np.ndarray,
    scene: SceneObservation,
    box_id: int,
) -> np.ndarray:
    """Draw only the final physical tube-mouth centres for one 10x10 rack."""
    canvas = np.asarray(image).copy()
    grid = scene.grids[box_id]
    for slot in grid.slots.values():
        if not slot.occupied:
            continue
        center = _point(slot.tube_center)
        # A ring hides the very boundary used to judge centring. A fine cross
        # leaves all four sides of the physical opening visible.
        cv2.drawMarker(
            canvas,
            center,
            (0, 255, 0),
            cv2.MARKER_CROSS,
            5,
            1,
            cv2.LINE_AA,
        )
    return canvas


def draw_scene_occupancy_overlay(
    image: np.ndarray,
    scene: SceneObservation,
) -> np.ndarray:
    """Draw both current rack grids and every accepted tube opening."""
    canvas = np.asarray(image).copy()
    colors = {1: (0, 180, 255), 2: (255, 180, 0)}
    for box_id, grid in sorted(scene.grids.items()):
        color = colors.get(int(box_id), (255, 255, 0))
        display_quad = (
            grid.display_quadrilateral
            if grid.display_quadrilateral is not None
            else grid.quadrilateral
        )
        quad = np.round(display_quad).astype(np.int32)
        cv2.polylines(canvas, [quad], True, color, 2, cv2.LINE_AA)
        count = 0
        for slot in grid.slots.values():
            if slot.occupied:
                count += 1
                cv2.drawMarker(
                    canvas,
                    _point(slot.tube_center),
                    (0, 255, 0),
                    cv2.MARKER_CROSS,
                    7,
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    f"{box_id}:{slot.slot}",
                    (_point(slot.tube_center)[0] + 3, _point(slot.tube_center)[1] - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.28,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
        anchor = _point(quad[0])
        cv2.putText(
            canvas,
            f"BOX {box_id}: {count}/100",
            (anchor[0], max(16, anchor[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


