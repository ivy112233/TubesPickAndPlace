"""Step-A visualization and machine-readable detection output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .models import SceneObservation, ToolObservation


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


def draw_detection_overlay(
    image: np.ndarray,
    scene: SceneObservation,
    tool: ToolObservation,
    selected_box: int,
    selected_slot: str,
) -> np.ndarray:
    """Draw all slot/tube centers, landmarks, tool center, and target error."""
    canvas = np.asarray(image).copy()
    for box_id, grid in sorted(scene.grids.items()):
        cv2.polylines(
            canvas,
            [grid.quadrilateral.astype(np.int32)],
            True,
            (255, 180, 0),
            2,
        )
        for slot in grid.slots.values():
            cv2.circle(canvas, _point(slot.grid_center), 1, (120, 120, 120), -1)
            if slot.occupied:
                cv2.drawMarker(
                    canvas,
                    _point(slot.tube_center),
                    (0, 0, 255),
                    cv2.MARKER_CROSS,
                    5,
                    1,
                )
        for landmark in ("A1", "A2", "B1", "K10"):
            observation = grid.slots[landmark]
            cv2.putText(
                canvas,
                f"{box_id}:{landmark}",
                _point(observation.grid_center),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )
        count = sum(int(slot.occupied) for slot in grid.slots.values())
        anchor = _point(grid.quadrilateral[0])
        cv2.putText(
            canvas,
            f"BOX {box_id} tubes={count}",
            (anchor[0], max(15, anchor[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    selected = scene.grids[selected_box].slots[selected_slot]
    selected_center = selected.tube_center if selected.occupied else selected.grid_center
    cv2.circle(canvas, _point(selected_center), 9, (255, 0, 255), 2)
    cv2.putText(
        canvas,
        f"TARGET {selected_box}:{selected_slot}",
        (_point(selected_center)[0] + 9, _point(selected_center)[1] - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 0, 255),
        2,
        cv2.LINE_AA,
    )
    left = _point(tool.left_inner_tip)
    right = _point(tool.right_inner_tip)
    center = _point(tool.center)
    cv2.circle(canvas, left, 5, (255, 0, 255), 2)
    cv2.circle(canvas, right, 5, (255, 0, 255), 2)
    cv2.line(canvas, left, right, (255, 0, 255), 1)
    cv2.drawMarker(
        canvas,
        center,
        (0, 255, 255),
        cv2.MARKER_CROSS,
        22,
        2,
    )
    cv2.arrowedLine(canvas, center, _point(selected_center), (0, 255, 255), 2)
    cv2.putText(
        canvas,
        f"GRIPPER ({tool.center[0]:.1f}, {tool.center[1]:.1f})",
        (max(4, center[0] - 90), min(canvas.shape[0] - 8, center[1] + 26)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def save_detection_json(
    path: str | Path,
    scene: SceneObservation,
    tool: ToolObservation,
    metadata: dict[str, Any],
) -> None:
    """Save every projected/refined center and the extracted tool center."""
    payload = dict(metadata)
    payload["gripper"] = {
        "left_inner_tip_px": list(tool.left_inner_tip),
        "right_inner_tip_px": list(tool.right_inner_tip),
        "center_px": list(tool.center),
        "confidence": tool.confidence,
    }
    payload["boxes"] = {}
    for box_id, grid in sorted(scene.grids.items()):
        payload["boxes"][str(box_id)] = {
            "quadrilateral_px": grid.quadrilateral.tolist(),
            "confidence": grid.confidence,
            "slots": {
                name: {
                    "grid_center_px": list(slot.grid_center),
                    "tube_center_px": list(slot.tube_center),
                    "occupied": slot.occupied,
                    "depth_m": slot.depth_m,
                    "local_score": slot.local_score,
                    "tube_color_fraction": slot.tube_color_fraction,
                }
                for name, slot in grid.slots.items()
            },
        }
    destination = Path(path)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
