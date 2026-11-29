"""Typed observations shared by the wrist-only pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


Point = tuple[float, float]


@dataclass(frozen=True)
class WristFrame:
    """One aligned D435 color/depth observation."""

    color: np.ndarray
    depth_m: np.ndarray
    timestamp: float
    source_frame_number: int | None = None
    source_timestamp_ms: float | None = None


@dataclass(frozen=True)
class ToolObservation:
    """Markerless inner fingertip observation."""

    left_inner_tip: Point
    right_inner_tip: Point
    center: Point
    confidence: float


@dataclass(frozen=True)
class SlotObservation:
    """One projected and locally refined rack slot."""

    box_id: int
    slot: str
    grid_center: Point
    tube_center: Point
    occupied: bool
    depth_m: float | None
    local_score: float
    tube_color_fraction: float


@dataclass(frozen=True)
class GridObservation:
    """One detected 10 by 10 rack."""

    box_id: int
    quadrilateral: np.ndarray
    slots: Mapping[str, SlotObservation]
    confidence: float
    # Optional colored rack-frame outline used only for visualization. The
    # semantic quadrilateral above remains the calibrated cell lattice used
    # for slot projection and occupancy decisions.
    display_quadrilateral: np.ndarray | None = None


@dataclass(frozen=True)
class SceneObservation:
    """Both racks and all current tube centers."""

    grids: Mapping[int, GridObservation]

    @property
    def occupied_count(self) -> int:
        return sum(
            int(slot.occupied)
            for grid in self.grids.values()
            for slot in grid.slots.values()
        )


@dataclass(frozen=True)
class LocalTubeObservation:
    """One tube opening reacquired close to the taught pregrasp center."""

    center: Point
    confidence: float
    candidate_count: int
    radius_px: float | None = None
    ellipse_axes_px: Point | None = None
    ellipse_angle_deg: float | None = None
    inlier_fraction: float | None = None
    arc_coverage_deg: float | None = None
    raw_center: Point | None = None
    measured_frames: int = 0
    consensus_frames: int = 0


@dataclass(frozen=True)
class DestinationSlotObservation:
    """One empty-rack square localized at the all-rack observation pose."""

    center: Point
    cell_quadrilateral: np.ndarray
    rack_quadrilateral: np.ndarray
    occupied: bool
    tube_color_fraction: float
    pitch_px: float
    confidence: float
    corner_count: int
    inlier_count: int


@dataclass(frozen=True)
class PlacementServoObservation:
    """One close-view partially occluded destination-cell observation."""

    slot_center: Point
    tube_axis_center: Point
    left_boundary_x: float
    right_boundary_x: float
    top_boundary_y: float
    inferred_bottom_y: float
    horizontal_pitch_px: float
    vertical_pitch_px: float
    confidence: float
    line_count: int
    left_boundary_inferred: bool = False
    right_boundary_inferred: bool = False
    temporal_recovered: bool = False
