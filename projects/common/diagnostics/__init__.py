"""Structured task errors and console logging."""

from .errors import CATEGORIES, TaskError
from .terminal_logging import (
    LOG_FORMAT,
    ColorFormatter,
    ConsoleHandler,
    configure_logging,
    plain_text,
)

__all__ = [
    "CATEGORIES",
    "TaskError",
    "LOG_FORMAT",
    "ColorFormatter",
    "ConsoleHandler",
    "configure_logging",
    "plain_text",
]
