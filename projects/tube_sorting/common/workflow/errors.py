"""Typed errors preserve the original cause without guessing object state."""

from common.diagnostics import CATEGORIES, TaskError

from ..terminal_logging import get_logger

logger = get_logger(__name__)


class GripPause(RuntimeError):
    """Ask the MoveL owner for a joint hold before testing recoverable grip loss."""


class ExecutionCancelled(TaskError):
    """Cancellation ends the task without an automatic recovery move."""

    def __init__(self, message="Operator cancelled the task"):
        super().__init__("operator", "cancelled", message)


def failure_dict(error, phase):
    """Serialize a full exception chain without discarding the first failure."""
    logger.error("%s: %s: %s", phase, type(error).__name__, error, stacklevel=2)
    causes, current, visited = [], error, set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        causes.append({"type": type(current).__name__, "message": str(current)})
        current = current.__cause__ or current.__context__
    return {
        "category": getattr(error, "category", "unknown"),
        "code": getattr(error, "code", type(error).__name__),
        "phase": phase, "message": str(error),
        "details": getattr(error, "details", {}), "causes": causes,
    }
