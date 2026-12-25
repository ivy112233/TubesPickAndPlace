"""Contracts for the four independently callable skills."""

from dataclasses import dataclass
from typing import Literal, Protocol

Pose = tuple[
    float, float, float, float, float, float
]  # base-frame XYZ m, xyz Euler rad


@dataclass(frozen=True)
class ArmState:
    tcp: Pose
    joints_rad: tuple[float, ...]
    gripper_width_m: float
    holding: Literal["empty", "held", "unknown"]
    stamp_s: float


@dataclass(frozen=True)
class TableTarget:
    image_id: str
    center_uv_px: tuple[float, float]
    yaw_rad: float | None = None  # optional orientation in table frame


class TransferSkills(Protocol):
    """Return settled, measured feedback. Raise on failure; never start a successor."""

    def pick_from_fixture(self, start: ArmState, fixture_id: str) -> ArmState: ...
    def place_on_table(self, start: ArmState, target: TableTarget) -> ArmState: ...
    def pick_from_table(self, start: ArmState, box_id: str) -> ArmState: ...
    def place_in_fixture(self, start: ArmState, fixture_id: str) -> ArmState: ...
