"""Dependency-free Quest trigger to gripper position mapping."""

import math
from typing import Any


def gripper_position_from_trigger(
    trigger_value: Any, gripper_max_range: float
) -> float:
    """Map a released trigger to an open gripper and a pressed trigger to closed."""
    try:
        normalized_trigger = float(trigger_value)
    except (TypeError, ValueError):
        normalized_trigger = 0.0

    if not math.isfinite(normalized_trigger):
        normalized_trigger = 0.0
    normalized_trigger = max(0.0, min(normalized_trigger, 1.0))
    return (1.0 - normalized_trigger) * gripper_max_range


class GripperTakeover:
    """Hold measured width until the operator picks up the matching trigger position."""

    def __init__(self, width_m: float, max_width_m: float) -> None:
        if not 0.0 <= width_m <= max_width_m:
            raise ValueError("Measured gripper width outside configured travel")
        self.width = width_m
        self.maximum = max_width_m
        self.previous = None
        self.tracking = False

    def update(self, axis) -> float:
        if isinstance(axis, (tuple, list)):
            axis = axis[0] if axis else None
        if not isinstance(axis, (float, int)) or not math.isfinite(axis) or not 0 <= axis <= 1:
            return self.width
        target = gripper_position_from_trigger(axis, self.maximum)
        if self.tracking:
            self.width = target
        elif self.previous is not None:
            self.tracking = (self.previous - self.width) * (target - self.width) <= 0
        self.previous = target
        return self.width
