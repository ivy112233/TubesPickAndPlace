"""Compatibility entry points for the shared Piper X EAIK solver."""

from common.kinematics import (
    EaikIK, EaikServoIK, nearest_equivalent, piper_x_model,
    preflight as shared_preflight,
)

from ..terminal_logging import get_logger

logger = get_logger(__name__)


def preflight(*, vertical_motion="MoveL"):
    result = shared_preflight()
    logger.debug("[motion] EAIK+MoveJ; model=%s; vertical descent=%s",
                 result["family"], vertical_motion)
    return result
